"""Synchronize localization dataset result tables from recorded campaign evidence."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.slurm.experiment_io import ROOT, digest, locked, now, read_json, write_json
from tools.slurm.model_cards import E2E_STUDIES, TDEED_STUDIES, workflow_sessions

START = "<!-- osl-dataset-results:start -->"
END = "<!-- osl-dataset-results:end -->"
NAMES = {"tdeed": "T-DEED", "e2espot": "E2E-Spot", "netvlad": "NetVLAD", "netvladpp": "NetVLAD++"}


def collect_runs(state_path, scheduler=None):
    """Keep published full runs as results; verification attempts cannot replace them."""
    from tools.slurm.queue_experiments import attempt_directory
    state_path = Path(state_path)
    state = read_json(state_path)
    records = {}
    for original in read_json(state_path.parent / "catalog.json")["experiments"]:
        row = copy.deepcopy(original)
        row.setdefault("key", f"{row['method']}/{row['experiment']}/seed-{row['seed']}")
        records[row["key"]] = row
    full, latest = {}, {}
    for session in workflow_sessions(state):
        manifest = read_json(session / "manifest.json", {})
        publication = read_json(session / "publication.json", {})
        for index, job in enumerate(manifest.get("jobs", [])):
            key = job["key"]
            if key not in records or not job.get("attempt"):
                continue
            output = attempt_directory(manifest["campaign"], job)
            outcome = read_json(session / "outcomes" / f"{index}.json", {})
            stamp = manifest.get("created_utc", job["attempt"])
            if key not in latest or stamp > latest[key][0]:
                latest[key] = stamp, outcome, job, str(session)
            receipt = read_json(output / "publication.json", {})
            if job.get("mode") != "train" or outcome.get("status") != "completed" or receipt.get("status") != "published":
                continue
            result = read_json(output / "results.json", {})
            if result.get("status") != "completed":
                continue
            if key in full and stamp <= full[key][0]:
                continue
            record = {**records[key], "status": "completed", "results": result,
                      "huggingface": receipt, "session": str(session), "output": str(output),
                      "entry": job["entry"], "identity": job.get("identity"),
                      "recipe": read_json(output / "recipe.json", {}),
                      "history_epochs": len(read_json(output / "history.json", [])),
                      "results_sha256": digest(output / "results.json"),
                      "logs": publication.get("github", {"status": "pending_chat_publication"}),
                      "log_archive": str(Path(publication.get("archive", "")) / job["algorithm"] / job["experiment"] / f"seed-{job['seed']}")}
            full[key] = stamp, record
    registry = read_json(Path(state["campaign"]["output_root"]) / "active.json", {})
    for key, record in records.items():
        if key in full:
            records[key] = full[key][1]
            if key in latest and latest[key][2].get("mode") == "verify":
                records[key]["verification_status"] = latest[key][1].get("status", "incomplete")
        elif key in latest:
            _, outcome, job, session = latest[key]
            identifier = registry.get(key, {}).get("job_id", outcome.get("slurm_job_id"))
            live = (scheduler or {}).get(identifier)
            record.update(status=("queued" if live == "PENDING" else "running" if live == "RUNNING" else outcome.get("status", "submitted")),
                          slurm_job_id=identifier, session=session, entry=job["entry"])
    return {"workflow": str(state_path), "updated_utc": now(), "runs": list(records.values()),
            "counts": dict(Counter(r["status"] for r in records.values())),
            "paper_reproduced": False, "first_epoch_equality_proves_full_run": False}


def values(record, kind, subset=None):
    metrics = record.get("results", {}).get("metrics") or {}
    experiment = record["experiment"]
    postprocessor = "nms" if experiment.endswith("_nms") and not experiment.endswith("_soft_nms") else "soft_nms"
    if record.get("method") == "e2espot":
        window = record.get("recipe", {}).get("DATA", {}).get("common", {}).get("splits", {}).get("test", {}).get("nms_window", 0)
        postprocessor = "nms" if window else "none"
    selected = metrics.get(postprocessor, metrics)
    if subset:
        selected = selected.get(subset, {})
    if kind == "pes":
        if record.get("method") == "e2espot" and experiment.endswith("_small_rgb"):
            targets = read_json(ROOT / "reproduction/e2espot/targets.json")
            choices = targets["Table2e_default_postprocessing"][record["dataset"]]
            return [metrics.get(choices[str(n)].split("_")[0], {}).get("tolerances", {}).get(str(n), {}).get("mAP") for n in (1, 2)]
        return [selected.get("tolerances", {}).get(str(n), {}).get("mAP") for n in (1, 2)]
    if kind == "soccer":
        return [selected.get(k, {}).get("a_mAP") for k in ("tight", "loose")]
    return [selected.get("ball", selected).get("a_mAP")]


def paper_values(record, kind, subset=None):
    method, experiment, dataset = record["method"], record["experiment"], subset or record["dataset"]
    if method in {"netvlad", "netvladpp"}:
        target = read_json(ROOT / "reproduction/feature-pooling/targets.json")["targets"].get(experiment)
        return [None, target]
    small = "small" in experiment
    if method == "tdeed":
        target = read_json(ROOT / "reproduction/tdeed/targets.json")
        if experiment in target["ablation_delta1_percent"] or record.get("recipe_scope") == "controlled-ablation":
            return [target["ablation_delta1_percent"].get(experiment), None]
        if kind == "bas":
            return [target["targets"]["soccernetball"]["BAS_only" if "bas_only" in experiment else "BAS_AS"]]
        if record["dataset"] in {"fs_comp", "fs_perf"} and small and not experiment.endswith("_paper"):
            return [None, None]
        return target["targets"].get(dataset, {}).get("small" if small else "big", [None, None])
    if method == "e2espot":
        target = read_json(ROOT / "reproduction/e2espot/targets.json")
        suffix = experiment[len(record["dataset"]) + 1:]
        if suffix in target["Table3_delta1"]:
            return [target["Table3_delta1"][suffix].get(record["dataset"]), None]
        if kind == "soccer":
            t = target["Table4"]["200MF" if small else "800MF"]["test"]
            return [t["tight"], t["loose"]]
        if kind == "bas":
            return [None]
        if small:
            return target["Table2e"].get(dataset, {}).get("default", [None, None])
        return [target["Table3_delta1"]["big_rgb"].get(dataset), None]
    return [None] * (1 if kind == "bas" else 2)


def label(record):
    experiment = record["experiment"]
    if record["method"] in {"netvlad", "netvladpp"}:
        pooling = record.get("entry", {}).get("pooling") or experiment.split("_")[1]
        return {"netvlad": "NetVLAD", "netrvlad": "NetRVLAD", "netvladpp": "NetVLAD++", "netrvladpp": "NetRVLAD++"}.get(pooling.lower(), pooling)
    variant = "200MF" if "small" in experiment else "800MF" if "big" in experiment else experiment
    if record["dataset"] in {"fs_comp", "fs_perf"} and record["method"] == "tdeed" and "small" in experiment:
        variant += ", paper architecture" if experiment.endswith("_paper") else ", released architecture"
    return NAMES.get(record["method"], record["method"]) + " — " + variant


def number_list(numbers, *, fractional=False):
    return " / ".join("—" if n is None else f"{n * (100 if fractional else 1):.2f}" for n in numbers)


def table(rows, kind, subset=None, ablation=False):
    metric = "±1 / ±2" if kind == "pes" else "tight / loose" if kind == "soccer" else "mAP"
    lines = [f"| Method / recipe | Paper {metric} (%) | OSL {metric} (%) | Model / config | Predictions (OSL JSON) |",
             "|---|---:|---:|---|---|"]
    for record in sorted(rows, key=lambda r: (r["method"], r["experiment"], r["seed"])):
        hf = record.get("huggingface", {})
        name = record["experiment"] if ablation else label(record)
        if hf:
            name = f"[{name}]({hf['version_url']})"
            artifacts = f"[weights]({hf['model_url']}) · [config]({hf['config_url']})"
            prefix = hf["model_url"].rsplit("/", 1)[0]
            predictions = hf.get("predictions", {})
            download = f"[OSL JSON]({predictions['url']})" if predictions.get("url") else "—"
        else:
            artifacts = "—"
            download = "—"
        name += f", seed {record['seed']}"
        if not hf and record.get("status") in {"queued", "running", "blocked"}:
            name += f" ({record['status']})"
        measured = number_list(values(record, kind, subset), fractional=True)
        if hf and not record.get("historical"):
            measured = f"[{measured}]({prefix}/results.json)"
        lines.append(f"| {name} | {number_list(paper_values(record, kind, subset))} | "
                     f"{measured} | {artifacts} | {download} |")
    return lines


def render(spec, snapshot):
    rows = snapshot["runs"]
    lines = [START, "## Leaderboard", "",
             "Current campaign measurements use one independently chosen seed per experiment. "
             "Paper references and OpenSportsLib measurements are reported separately; a dash means unavailable or unreported. "
             "Completed training and first-epoch equality do not establish exact paper reproduction.", "",
             "OSL scores link to full-precision test metrics. Prediction links download OSL JSON v2 manifests "
             "containing input references and per-sample events with labels, timestamps and confidence values. "
             "Filenames identify the algorithm, dataset, experiment/ablation, seed, split and postprocessor. "
             "The JSON bytes, sampling clocks and interval metadata are preserved as produced by inference. "
             "Older PCA512 feature manifests retain the legacy point-event task label `action_spotting`. "
             "Model cards retain training evidence and first-epoch baselines.", ""]
    if any(r["method"] == "e2espot" and r.get("status") == "blocked" for r in rows) and not any(
        r["method"] == "e2espot" and r.get("status") == "completed" for r in rows
    ):
        lines += ["E2E-Spot remains blocked on model/metric parity and repeatability verification. "
                  "T-DEED model links currently require an authorized account because that model repository is private.", ""]
    if spec.get("note"):
        lines += [spec["note"], ""]
    for benchmark in spec["benchmarks"]:
        chosen = [r for r in rows if r["dataset"] == benchmark["dataset"] and (
            r["method"] in {"netvlad", "netvladpp"} or
            (r["method"] == "tdeed" and not r["experiment"].startswith(("finediving_", "fs_comp_"))) or
            (r["method"] == "e2espot" and re.fullmatch(r".+_(small|big)_rgb", r["experiment"])) or
            (r["method"] not in NAMES and r.get("status") == "completed"))]
        lines += [f"### {benchmark['title']}", "", *table(chosen, benchmark["metrics"], benchmark.get("subset")), ""]
        if benchmark["metrics"] == "pes":
            lines += ["OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their "
                      "original NMS/dilation settings. Released FigureSkating 200MF architectures differ from "
                      "the paper architecture and have no matched paper target in those rows.", ""]
        if benchmark["metrics"] == "soccer":
            lines += ["Scores are official SoccerNet tight/loose average-mAP in percent. "
                      "Pooling paper targets cover loose average-mAP only. Input representations and "
                      "seed aggregation must match before calculating a paper gap.", ""]
    for dataset in spec.get("ablations", []):
        available = [r for r in rows if r["method"] == "tdeed" and r["dataset"] == dataset
                     and r["experiment"].startswith(dataset + "_")]
        lines += ["### T-DEED controlled ablations", "",
                  "Study order follows T-DEED Revisited Tables 5 and 6. Paper values identify the study reference; "
                  "the original per-ablation hyperparameter searches are unavailable. These controlled variants "
                  "are not exact replications of those selected recipes. NMS ablation rows use NMS scores; "
                  "the other rows use Soft-NMS.", ""]
        for title, variants in TDEED_STUDIES:
            experiments = {dataset + "_" + suffix for suffix, _ in variants}
            selected = [r for r in available if r["experiment"] in experiments]
            if selected:
                lines += [f"#### {title}", "", *table(selected, "pes", ablation=True), ""]
    for benchmark in spec["benchmarks"]:
        dataset = benchmark["dataset"]
        available = [r for r in rows if r["method"] == "e2espot" and r["dataset"] == dataset and r.get("status") == "completed"]
        for title, variants in E2E_STUDIES:
            selected = [r for r in available if r["experiment"] in {dataset + "_" + suffix for suffix, _ in variants}]
            if selected:
                lines += [f"### E2E-Spot {title}", "", "Paper targets and OSL scores use ±1 frame with the paper's variant-specific NMS setting. "
                          "Configs and raw prediction manifests remain linked per experiment.", "",
                          *table(selected, "pes", ablation=True), ""]
    if spec["title"] == "SoccerNet ball action spotting":
        target = read_json(ROOT / "reproduction/tdeed/targets.json")["targets"]["soccernetball"]["private_challenge_ensemble"]
        lines += ["### Private 2024 challenge", "", "| Submission | Paper mAP (%) | OSL |", "|---|---:|---|",
                  f"| T-DEED ensemble, all public training splits | {target:.2f} | Not reproduced |", "",
                  "This private challenge result is not a standard held-out test score.", ""]
    if spec.get("historical_ledger"):
        historical = snapshot.get("historical_runs", [])
        lines += ["### Historical FineDiving releases", "",
                  "These earlier runs predate the clean dataset restart and have incomplete launch provenance. "
                  "Their seeds and scores are separate from the current campaign; their prediction files are not released. "
                  "[Historical structured ledger](https://github.com/OpenSportsLab/opensportslib/blob/"
                  "dev/reproduction/releases/historical.json).", "",
                  *table(historical, "pes"), ""]
    lines += ["### Paper references", "",
              "- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. "
              "[T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). "
              "Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).", "",
              "- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. "
              "[Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). "
              "ECCV 2022, Tables 2e, 3e and 4."]
    if any(b["metrics"] == "soccer" for b in spec["benchmarks"]):
        lines += ["", "- Silvio Giancola and Bernard Ghanem. "
                  "[Temporally-Aware Feature Pooling for Action Spotting in Soccer Broadcasts](https://arxiv.org/abs/2104.06779). "
                  "CVPR Workshops 2021, Table 2. PCA512 paper targets are five-seed means; "
                  "Baidu and residual-free variants have no matched registered paper target."]
    return "\n".join([*lines, "", END]) + "\n"


def replace_block(text, block):
    if START in text and END in text:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block.rstrip(), text, flags=re.S)
    return text.rstrip() + "\n\n" + block


def update_docs(path, block):
    text = Path(path).read_text()
    if START not in text:
        text = re.sub(r"## Leaderboard\n.*?(?=\n## |\Z)", "", text, count=1, flags=re.S)
        text = re.sub(r"## Artifact availability\n.*?(?=\n## |\n\[More localization|\Z)", "", text, count=1, flags=re.S)
        text = re.sub(r"## Feature-based approaches\n.*?(?=\n## Feature datasets)", "", text, count=1, flags=re.S)
        text = re.sub(r"## Released artifacts\n.*?(?=\n## |\n\[More localization|\Z)", "", text, count=1, flags=re.S)
        marker = "## Related classification view" if "## Related classification view" in text else "[More localization datasets]"
        index = text.find(marker)
        text = text[:index] + block + "\n" + text[index:] if index >= 0 else replace_block(text, block)
    else:
        text = replace_block(text, block)
    Path(path).write_text(text)


def prepare(state_path, config, output, write_docs=False, docs_root=None):
    import yaml
    output = Path(output)
    private = collect_runs(state_path, scheduler_states())
    from tools.reproduction.public_evidence import public_run, write_public_training
    from tools.reproduction.release_catalog import CATALOG, load_catalog, merge_releases, render_docs
    target_root = Path(docs_root or ROOT)
    records = []
    for record in private["runs"]:
        if record.get("status") != "completed":
            continue
        row = dict(record)
        if write_docs and record.get("output"):
            relative = Path(record["method"]) / record["experiment"] / f"seed-{record['seed']}"
            written = write_public_training(record["output"], target_root / CATALOG.parent / "evidence" / relative)
            row["evidence"] = {name.removesuffix(".json"): str(CATALOG.parent / "evidence" / relative / name) for name in written}
        records.append(public_run(row))
    document = merge_releases(load_catalog(target_root / CATALOG), records)
    snapshot = {"runs": document["runs"], "historical_runs": document.get("historical_runs", []),
                "counts": {"completed": len(document["runs"])}}
    specs = yaml.safe_load(Path(config).read_text())["datasets"]
    write_json(output / "private-state.json", private)
    write_json(output / "results.json", snapshot)
    for key, spec in specs.items():
        block = render(spec, snapshot)
        (output / f"{key}.md").write_text(block)
        if write_docs:
            update_docs(Path(docs_root or ROOT) / spec["documentation"], block)
    if write_docs:
        write_json(target_root / CATALOG, document)
        render_docs(document, target_root)
    return snapshot, specs


def scheduler_states():
    import getpass
    try:
        result = subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%T"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {re.sub(r"_\[(\d+)\]$", r"_\1", line.split("|")[0]): line.split("|")[1]
            for line in result.splitlines() if "|" in line}


def publish(specs, output):
    """Optimistic README-only commits preserve all data, metadata, access and refs."""
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
    api, receipts = HfApi(), []
    for key, spec in specs.items():
        for repo in spec["repositories"]:
            if not repo.startswith("OpenSportsLab/"):
                raise ValueError("Dataset cards may only update the configured OpenSportsLab repositories")
            before = api.dataset_info(repo, revision="main", files_metadata=True)
            old = Path(hf_hub_download(repo, "README.md", repo_type="dataset", revision=before.sha)).read_text()
            text = replace_block(old, (Path(output) / f"{key}.md").read_text())
            folder = Path(output) / "hub" / repo.split("/")[-1]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "README.md").write_text(text)
            if text != old:
                commit = api.create_commit(repo_id=repo, repo_type="dataset", revision="main", parent_commit=before.sha,
                    operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(folder / "README.md"))],
                    commit_message="docs: record localization benchmark results and trained model links")
                after = api.dataset_info(repo, revision=commit.oid, files_metadata=True)
            else:
                after = before
            untouched = lambda info: {f.rfilename: (f.blob_id, f.lfs.sha256 if f.lfs else None)
                                      for f in info.siblings if f.rfilename != "README.md"}
            if untouched(before) != untouched(after) or (before.private, before.gated) != (after.private, after.gated):
                raise RuntimeError(f"Non-documentation content or access changed for {repo}")
            remote = Path(hf_hub_download(repo, "README.md", repo_type="dataset", revision=after.sha)).read_text()
            if remote != text:
                raise RuntimeError(f"Published README verification failed for {repo}")
            receipts.append({"repo": repo, "previous_commit": before.sha, "commit": after.sha,
                             "readme_url": f"https://huggingface.co/datasets/{repo}/blob/{after.sha}/README.md",
                             "readme_sha256": digest(folder / "README.md"), "data_and_access_unchanged": True})
            write_json(Path(output) / "publication.json", {"datasets": receipts})
    return receipts


def follow_workflow(state_path, config, output, *, docs_root=ROOT, write_docs=False, publish_cards=False):
    """Refresh after current or dynamically added reporters using this frozen source."""
    import os
    from tools.slurm.queue_experiments import active_jobs
    state_path = Path(state_path)
    state = read_json(state_path)
    previous = state.get("dataset_cards", {}).get("next_job")
    if previous and previous != os.environ.get("SLURM_JOB_ID"):
        if active_jobs({"existing": {"job_id": previous}}):
            return previous
    jobs = {"collector": state.get("collector"), "model_cards": state.get("model_cards", {}).get("next_job")}
    for session in workflow_sessions(state):
        submitted = read_json(session / "gpu_submission.json", {})
        for identifier in ([submitted["reporter"]] if submitted.get("reporter") else submitted.get("arrays", [])):
            jobs[str(session) + identifier] = identifier
    live = active_jobs({key: {"job_id": value} for key, value in jobs.items() if value})
    if not live:
        return None
    directory = state_path.parent / "dataset-cards"
    directory.mkdir(parents=True, exist_ok=True)
    environment = state["campaign"]["environment"]
    command = ["bash", str(ROOT / "tools/slurm/experiment_job.sh"), environment["conda_sh"], environment["conda_env"],
               str(ROOT / "tools/slurm/dataset_cards.py"), "--workflow", str(state_path), "--config", str(config),
               "--output", str(Path(output).resolve()), "--docs-root", str(Path(docs_root).resolve()), "--follow"]
    if write_docs:
        command.append("--write-docs")
    if publish_cards:
        command.append("--publish")
    arguments = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--job-name=osl-dataset-cards",
                 f"--chdir={ROOT}", f"--output={directory}/cards-%j.out", f"--error={directory}/cards-%j.err",
                 "--dependency=afterany:" + ":".join(sorted(live))]
    arguments += [f"--{k.replace('_', '-')}={v}" for k, v in state["campaign"]["resources"]["control"].items()]
    arguments += ["--wrap", shlex.join(command)]
    identifier = subprocess.check_output(arguments, text=True).strip().split(";")[0]
    with locked(directory / ".state.lock"):
        current = read_json(state_path)
        current["dataset_cards"] = {"next_job": identifier, "source": str(ROOT), "updated_utc": now()}
        write_json(state_path, current)
    return identifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "reproduction/dataset-cards.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-docs", action="store_true")
    parser.add_argument("--docs-root", type=Path, default=ROOT)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    prediction_result = None
    if args.publish:
        from tools.slurm.prediction_exports import backfill
        prediction_result = backfill(args.workflow, args.output / "prediction-publication.json", only_missing=True)
    snapshot, specs = prepare(args.workflow, args.config, args.output, args.write_docs, args.docs_root)
    result = {"counts": snapshot["counts"], "docs": [s["documentation"] for s in specs.values()]}
    if args.publish:
        result["prediction_publication"] = prediction_result
        result["datasets"] = publish(specs, args.output)
    if args.follow:
        result["next_job"] = follow_workflow(args.workflow, args.config, args.output, docs_root=args.docs_root,
                                            write_docs=args.write_docs, publish_cards=args.publish)
    print(json.dumps(result, indent=2))
    return 1 if prediction_result and prediction_result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
