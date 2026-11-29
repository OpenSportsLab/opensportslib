"""Schedule localization training/publication after the existing dataset jobs.

The source is frozen before submission. Each method/dataset group keeps the
existing acquisition and preflight gates, so blocked recipes remain explicit.
"""

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.slurm.experiment_io import digest, locked, now, read_json, write_json
from tools.slurm.queue_experiments import active_jobs, launch, load_campaign, select_jobs

REPOSITORIES = {
    "tdeed": "OpenSportsLab/OSL-loc-TDEED",
    "e2espot": "OpenSportsLab/OSL-loc-E2ESpot",
    "netvlad": "OpenSportsLab/OSL-loc-NetVLAD",
    "netvladpp": "OpenSportsLab/OSL-loc-NetVLADpp",
}


def expanded_campaign(campaign):
    """Include registered ablations, selecting one seed and retaining blockers."""
    campaign = copy.deepcopy(campaign)
    if campaign.get("expanded"):
        return campaign, campaign.get("inventory", [])
    inventory = []
    campaign["datasets"]["soccernet448"] = {
        "adapter": "tools.slurm.experiment_data:SoccerDataset", "requires": ["references"],
        "annotation_repo": "SoccerNet/SoccerNet_raw_HQ",
        "annotation_revisions": ["280e9828acb8f99250eefdeb4c0eae9a1f784739"],
        "media_branch": "videos-720p", "frame_rate_policy": "source",
        "path": "data/spotting-cleanup/SoccerNet448", "frame_count_policy": "available",
        "min_width": 796, "min_height": 448,
    }
    for method, spec in campaign["algorithms"].items():
        matrix_path = spec.pop("matrix", None)
        matrix = read_json(ROOT / matrix_path) if matrix_path else {"experiments": spec["experiments"]}
        entries = {entry["id"]: entry for entry in matrix["experiments"]}
        for entry in matrix.get("additional_paper_experiments", []):
            entries.setdefault(entry["id"], entry)
        selector = {key: values for key, values in spec.get("select", {}).items() if key not in {"phase", "group"}}
        spec["select"] = selector
        spec.pop("exclude", None)
        selected = []
        for original in entries.values():
            if any(original.get(key) not in values for key, values in selector.items()):
                continue
            entry = copy.deepcopy(original)
            seeds = entry.get("registered_seeds", entry.get("seeds", [1]))
            seed = 1 if 1 in seeds else (seeds[0] if seeds else 1)
            entry["registered_seeds"] = list(seeds)
            entry["seeds"] = [seed]
            config = entry.get(spec.get("config_field", "config"))
            record = {"method": method, "experiment": entry["id"], "seed": seed,
                      "dataset": entry.get("dataset"), "config": config,
                      "registered_seeds": list(seeds),
                      "recipe_scope": entry.get("recipe_scope"), "paper_table": entry.get("paper_table")}
            if not config or not (ROOT / config).is_file():
                record.update(status="blocked", reason=entry.get("reason") or "No audited executable configuration is registered")
            elif entry["dataset"] not in spec["datasets"]:
                record.update(status="blocked", reason="No dataset adapter is registered for this recipe")
            else:
                dependencies = list(spec["datasets"][entry["dataset"]])
                if "data/spotting-cleanup/SoccerNet448" in (ROOT / config).read_text():
                    dependencies.append("soccernet448")
                entry["datasets"] = list(dict.fromkeys(dependencies))
                selected.append(entry)
                record.update(status="awaiting_data_and_preflight", datasets=entry["datasets"])
            inventory.append(record)
        spec["experiments"] = selected
        if matrix_path:
            spec["registered_matrix"] = matrix_path
    campaign.update(expanded=True, inventory=inventory)
    return campaign, inventory


def freeze_source(destination):
    """Copy the working implementation, including new files, away from edits."""
    destination = Path(destination)
    # A shared checkout resolves the existing source commit without creating a
    # new commit or including repository history in the exported source archive.
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(ROOT), str(destination)], check=True)
    subprocess.run(["git", "read-tree", "HEAD"], cwd=destination, check=True)
    ignored = shutil.ignore_patterns("__pycache__", "training-runs", "*.local.yaml", "*.pyc", "*.pt", "*.pth", "*.tar", "*.zip")
    for name in ("opensportslib", "tools", "reproduction", "docs"):
        shutil.copytree(ROOT / name, destination / name, ignore=ignored)
    for name in ("pyproject.toml", "README.md", "mkdocs.yml", "LICENSE", "LICENSE-COMMERCIAL"):
        if (ROOT / name).is_file():
            shutil.copyfile(ROOT / name, destination / name)
    (destination / ".gitignore").write_text("__pycache__/\n*.pyc\n")
    original = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    frozen = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=destination, text=True).strip()
    archive = destination.parent / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for name in destination.iterdir():
            if name.name != ".git":
                handle.add(name, arcname=name.name)
    record = {"original_git_head": original, "snapshot_git_head": frozen,
              "archive": str(archive), "archive_sha256": digest(archive)}
    write_json(destination.parent / "source.json", record)
    return record


def queue_campaign(campaign, jobs, *, dry_run=False):
    """The public one-command entrypoint; independent groups retain strict data gates."""
    from tools.slurm.queue_experiments import dataset_order
    if dry_run:
        print(json.dumps({"runs": len(jobs), "single_seed": sorted({j['seed'] for j in jobs}),
                          "groups": dict(Counter(f"{j['algorithm']}/{j['entry']['dataset']}" for j in jobs)),
                          "datasets": dataset_order(campaign, jobs),
                          "blocked_studies": [row for row in campaign.get('inventory', []) if row['status'] == 'blocked'],
                          "publication": campaign.get('publication', {}),
                          "note": "Preparation is deduplicated by asset locks. Each method/dataset group passes its complete data gate before GPU arrays."}, indent=2))
        return None
    directory = Path(campaign["output_root"]) / "workflows" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True)
    source = directory / "source"
    identity = freeze_source(source)
    campaign = copy.deepcopy(campaign)
    campaign.setdefault("publication", {})["source"] = identity
    selected = {job['key'] for job in jobs}
    for method, spec in campaign['algorithms'].items():
        spec['experiments'] = [entry for entry in spec['experiments']
                               if any(f"{method}/{entry['id']}/seed-{seed}" in selected for seed in entry['seeds'])]
    campaign['algorithms'] = {method: spec for method, spec in campaign['algorithms'].items() if spec['experiments']}
    inventory = [row for row in campaign.get('inventory', []) if row.get('status') == 'blocked'
                 or f"{row['method']}/{row['experiment']}/seed-{row['seed']}" in selected]
    state_path = directory / 'state.json'
    state = {'created_utc': now(), 'status': 'queued', 'campaign': campaign,
             'source_directory': str(source), 'dataset_jobs': {}, 'runs': len(jobs)}
    write_json(state_path, state)
    write_json(directory / 'catalog.json', {'experiments': inventory, 'single_seed': True})
    state['job_id'] = submit_control(state, state_path, '--run-state', [])
    write_json(state_path, state)
    write_json(Path(campaign['output_root']) / 'active-workflow.json', {'state': str(state_path), 'job_id': state['job_id']})
    print(f"Queued campaign; private operational state: {state_path}")
    return state_path


def dataset_jobs(submission):
    submission = Path(submission)
    document = read_json(submission / "submission.json")
    result = {name: {"job_id": job, "session": str(submission)}
              for name, job in document["preparation"].items()}
    result.update(document.get("existing_downloads", {}))
    return result


def submit_control(state, state_path, phase, dependencies):
    source = Path(state.get("control_source_directory", state["source_directory"]))
    environment = state["campaign"]["environment"]
    command = ["bash", str(source / "tools/slurm/experiment_job.sh"),
               environment["conda_sh"], environment["conda_env"],
               str(source / "tools/slurm/reproduce_localization.py"), phase, str(state_path)]
    args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1",
            "--job-name=osl-report-localization", f"--chdir={source}",
            f"--output={state_path.parent}/report-%j.out", f"--error={state_path.parent}/report-%j.err"]
    args += [f"--{k.replace('_', '-')}={v}" for k, v in state["campaign"]["resources"]["control"].items()]
    if dependencies:
        args.append("--dependency=afterany:" + ":".join(sorted(set(dependencies))))
    args += ["--wrap", shlex.join(command)]
    return subprocess.check_output(args, text=True).strip().split(";")[0]


def collect(state_path, final=False):
    """Wait for dynamically submitted GPU reporters, then index every entry."""
    state_path = Path(state_path)
    state = read_json(state_path)
    sessions = {name: Path(path) for name, path in state.get("campaigns", {}).items()}
    from tools.slurm.experiment_retries import related_sessions
    seen = {str(path) for path in sessions.values()}
    pending = list(sessions.items())
    while pending:
        name, path = pending.pop(0)
        for child in related_sessions(path):
            if child not in seen:
                seen.add(child)
                entry = f"{name}/retry-{Path(child).name}"
                sessions[entry] = Path(child)
                pending.append((entry, Path(child)))
    reporters = {}
    for name, path in sessions.items():
        submission = read_json(path / "gpu_submission.json", {})
        identifiers = [submission["reporter"]] if submission.get("reporter") else submission.get("arrays", [])
        for identifier in identifiers:
            reporters[f"{name}/{identifier}"] = {"job_id": identifier}
    live = active_jobs(reporters)
    if live:
        state["final_reporter"] = submit_control(state, state_path, "--final-state", live)
        write_json(state_path, state)
        return 0
    evidence = Path(state["campaign"]["output_root"]) / "evidence" / state_path.parent.name
    rows = read_json(state_path.parent / "catalog.json")["experiments"]
    by_key = {(r["method"], r["experiment"], r["seed"]): r for r in rows}
    archives = {}
    for name, path in sessions.items():
        publication = read_json(path / "publication.json", {})
        archives[name] = publication.get("archive", str(path))
        for row in publication.get("runs", []):
            key = row["method"], row["experiment"], row["seed"]
            if key not in by_key:
                continue
            attempts = by_key[key].setdefault("attempts", [])
            attempts.append({"session": str(path), "archive": publication["archive"], "status": row["status"]})
            by_key[key].update(row, archive=publication["archive"], attempts=attempts)
    for row in rows:
        if row["status"] == "awaiting_data_and_preflight":
            row.update(status="blocked" if state.get("failures") else "incomplete",
                       reason=state.get("failures", {}).get(row["method"] + "/" + str(row["dataset"]),
                                                          state.get("failures") or "No final run evidence was produced"))
    result = {"workflow": state_path.parent.name, "updated_utc": now(), "runs": rows,
              "counts": dict(Counter(r["status"] for r in rows)), "archives": archives,
              "github_status": "pending_chat_publication", "paper_reproduced": False}
    write_json(evidence / "index.json", result)
    lines = ["# Localization reproduction workflow", "", f"Counts: {result['counts']}", "",
             "| Method | Experiment | Seed | Status |", "|---|---|---|---|"]
    lines += [f"| {r['method']} | {r['experiment']} | {r['seed']} | {r['status']} |" for r in rows]
    (evidence / "README.md").write_text("\n".join(lines) + "\n")
    write_json(state_path.parent / "report.json", result)
    state.update(status="finished_with_report", evidence=str(evidence), counts=result["counts"])
    write_json(state_path, state)
    return 0


def start(state_path):
    state_path = Path(state_path)
    state = read_json(state_path)
    failures = {}
    for name, item in state["dataset_jobs"].items():
        report = read_json(Path(item["session"]) / "data" / f"{name}.json", {})
        if report.get("status") not in {"ready", "downloaded"}:
            failures[name] = report.get("error", "Dataset job did not leave a successful report")
        if name == "finegym" and report.get("status") == "downloaded" and not report.get("coverage", {}).get("complete"):
            failures[name] = "FineGym source release still reports incomplete coverage"
    if failures:
        state.update(status="blocked_on_downloads", failures=failures, checked_utc=now())
        write_json(state_path, state)
        collect(state_path, final=True)
        print(json.dumps(state, indent=2))
        return 2
    campaign = state["campaign"]
    groups = defaultdict(list)
    for job in select_jobs(campaign):
        groups[(job["algorithm"], job["entry"]["dataset"])].append(job)
    state["campaigns"] = {}
    dispatchers = {}
    known = read_json(Path(campaign["output_root"]) / "active.json", {})
    running = active_jobs(known)
    for (method, dataset), jobs in groups.items():
        name = f"{method}/{dataset}"
        try:
            # Include existing partial submissions in the combined report too.
            for job in jobs:
                record = known.get(job["key"], {})
                if record.get("job_id") in running:
                    previous = Path(record["session"])
                    state["campaigns"][f"{name}/existing-{previous.name}"] = str(previous)
                    submission = read_json(previous / "submission.json", {})
                    if submission.get("dispatcher"):
                        dispatchers[str(previous)] = {"job_id": submission["dispatcher"]}
            session = launch(copy.deepcopy(campaign), jobs)
            if session is None:
                continue
            state["campaigns"][name] = str(session)
            submission = read_json(session / "submission.json", {})
            if submission.get("dispatcher"):
                dispatchers[name] = {"job_id": submission["dispatcher"]}
        except Exception as error:
            state.setdefault("failures", {})[name] = f"{type(error).__name__}: {error}"
        write_json(state_path, state)
    state["collector"] = submit_control(state, state_path, "--collect-state", active_jobs(dispatchers))
    state.update(status="training_campaigns_submitted", submitted_utc=now())
    write_json(state_path, state)
    return 0


def schedule(campaign_path, data_submission, github_mode="archive", dry_run=False):
    campaign = load_campaign(Path(campaign_path))
    campaign, inventory = expanded_campaign(campaign)
    jobs = select_jobs(campaign)
    source_jobs = dataset_jobs(data_submission)
    campaign["publication"] = {
        "enabled": True, "repositories": REPOSITORIES,
        "github": {"repository": "OpenSportsLab/opensportslib", "mode": github_mode},
    }
    # The new upload contains full source videos. Prepare strict benchmark clips
    # locally instead of retrying the retired partial Hub conversion/YouTube.
    finegym = campaign["datasets"]["finegym"]
    fg_job = source_jobs.get("finegym")
    if fg_job:
        downloaded = read_json(Path(fg_job["session"]) / "manifest.json")
        finegym["source"] = downloaded["campaign"]["datasets"]["finegym"]["source"]
    finegym.update(adapter="tools.slurm.experiment_data:FineGymSources",
                   source_path="data/spotting-cleanup/FineGym/source-clean")
    finegym.pop("repair_commands", None)
    campaign["baseline_roots"] = [p.replace("{repo}", str(ROOT)) for p in campaign.get("baseline_roots", [])]
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = Path(campaign["output_root"]) / "workflows" / identifier
    if dry_run:
        print(json.dumps({"registered_experiments": len(inventory), "runnable_configurations": len(jobs),
                          "blocked_configurations": [row for row in inventory if row["status"] == "blocked"],
                          "methods": sorted({j['algorithm'] for j in jobs}),
                          "wait_for": source_jobs, "publication": campaign["publication"]}, indent=2))
        return None
    with locked(Path(campaign["output_root"]) / ".workflow.lock"):
        active_file = Path(campaign["output_root"]) / "active-workflow.json"
        previous = read_json(active_file, {})
        if previous.get("job_id"):
            live = subprocess.check_output(["squeue", "-h", "-j", previous["job_id"], "-o", "%i"], text=True).strip()
            if live:
                print(f"Existing workflow controller: {previous['job_id']}")
                return Path(previous["state"])
        directory.mkdir(parents=True)
        source = directory / "source"
        record = freeze_source(source)
        campaign["publication"]["source"] = record
        campaign["publication"]["github"]["branch"] = f"reproduction/localization-{identifier}"
        live = active_jobs(source_jobs)
        state_path = directory / "state.json"
        state = {"created_utc": now(), "status": "waiting_for_datasets", "campaign": campaign,
                 "dataset_jobs": source_jobs, "runs": len(jobs), "dependencies": sorted(live),
                 "source_directory": str(source)}
        write_json(state_path, state)
        write_json(directory / "catalog.json", {"experiments": inventory, "single_seed": True})
        evidence = Path(campaign["output_root"]) / "evidence" / identifier
        write_json(evidence / "catalog.json", {"experiments": inventory, "single_seed": True})
        env = campaign["environment"]
        command = ["bash", str(source / "tools/slurm/experiment_job.sh"), env["conda_sh"], env["conda_env"],
                   str(source / "tools/slurm/reproduce_localization.py"), "--run-state", str(state_path)]
        args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--job-name=osl-start-localization",
                f"--chdir={source}", f"--output={directory}/controller-%j.out", f"--error={directory}/controller-%j.err"]
        args += [f"--{k.replace('_', '-')}={v}" for k, v in campaign["resources"]["control"].items()]
        if live:
            args.append("--dependency=afterany:" + ":".join(sorted(live)))
        args += ["--wrap", shlex.join(command)]
        job = subprocess.check_output(args, text=True).strip().split(";")[0]
        state["job_id"] = job
        write_json(state_path, state)
        write_json(active_file, {"job_id": job, "state": str(state_path)})
        print(json.dumps({"controller": job, "runs": len(jobs), "state": str(state_path)}, indent=2))
    return state_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "reproduction/localization.yaml")
    parser.add_argument("--after-data-submission", type=Path)
    parser.add_argument("--github-mode", choices=["git", "archive"], default="archive")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-state", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--collect-state", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--final-state", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_state:
        return start(args.run_state)
    if args.collect_state or args.final_state:
        return collect(args.collect_state or args.final_state, final=bool(args.final_state))
    if args.after_data_submission is None:
        parser.error("--after-data-submission is required")
    schedule(args.campaign, args.after_data_submission, args.github_mode, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
