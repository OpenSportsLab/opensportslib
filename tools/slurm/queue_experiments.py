#!/usr/bin/env python3
"""Queue an extensible experiment campaign, including data preparation and reporting.

Usage: python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml
Submission only imports the standard library and PyYAML. Training and data work
run in Slurm allocations, never on the login node.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.slurm.experiment_io import (
    adapter, config_document, digest, implementation_identity, locked, master_path, now, read_json,
    required_files, working_directory, write_json,
)

SCRIPT = Path(__file__).resolve()
RESOURCE_KEYS = {"partition", "gpus", "cpus_per_task", "mem", "time", "constraint", "account", "qos"}


def load_campaign(path, args=None):
    import yaml
    campaign = yaml.safe_load(Path(path).read_text())
    profile = getattr(args, "profile", None) or os.environ.get("OSL_CLUSTER_PROFILE")
    companion = Path(path).with_suffix(".local.yaml")
    if not profile and companion.is_file():
        profile = companion
    if profile:
        def merge(target, overrides):
            for key, value in overrides.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = value
        merge(campaign, yaml.safe_load(Path(profile).expanduser().read_text()) or {})
    if campaign.get("version") != 1:
        raise ValueError("Campaign version must be 1")
    if getattr(args, "from_scratch", False):
        campaign["from_scratch"] = True
    for name in ("data_root", "output_root"):
        override = getattr(args, name, None)
        campaign[name] = str(Path(os.path.expandvars(override or campaign[name])).expanduser().resolve())
    campaign["environment"]["conda_sh"] = str(
        Path(campaign["environment"]["conda_sh"]).expanduser().resolve())
    for item in getattr(args, "resource", []) or []:
        target, value = item.split("=", 1)
        profile, key = target.split(".", 1)
        if key not in RESOURCE_KEYS or profile not in campaign["resources"]:
            raise ValueError(f"Unknown resource override: {target}")
        campaign["resources"][profile][key] = int(value) if key in {"gpus", "cpus_per_task"} else value
    for profile in campaign["resources"].values():
        if set(profile) - RESOURCE_KEYS:
            raise ValueError(f"Unknown resource fields: {set(profile) - RESOURCE_KEYS}")
        for key in ("account", "qos"):
            if getattr(args, key, None):
                profile[key] = getattr(args, key)
    for algorithm, spec in campaign["algorithms"].items():
        for experiment, profile in spec.get("profiles", {}).items():
            if profile not in campaign["resources"]:
                raise ValueError(f"Unknown resource profile for {algorithm}/{experiment}: {profile}")
    if campaign.get("include_registered", False):
        from tools.slurm.reproduce_localization import expanded_campaign
        campaign, inventory = expanded_campaign(campaign)
        campaign["inventory"] = inventory
    for method, spec in campaign["algorithms"].items():
        if spec.get("verification"):
            spec["verification"] = str(Path(campaign["output_root"]) / "checks" / method / "verification.json")
    return campaign


def select_jobs(campaign, algorithms=(), experiments=(), long_running=()):
    jobs = []
    if set(algorithms) - campaign["algorithms"].keys():
        raise ValueError("Unknown algorithm filter")
    matched = set()
    for algorithm, spec in campaign["algorithms"].items():
        if algorithms and algorithm not in algorithms:
            continue
        entries = (read_json(ROOT / spec["matrix"])["experiments"]
                   if "matrix" in spec else spec["experiments"])
        for entry in entries:
            if any(entry.get(key) not in values for key, values in spec.get("select", {}).items()):
                continue
            if entry["id"] in spec.get("exclude", []):
                continue
            experiment = entry["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", algorithm) or not re.fullmatch(r"[A-Za-z0-9_-]+", experiment):
                raise ValueError("Algorithm and experiment IDs must be safe directory names")
            selectors = {experiment, f"{algorithm}/{experiment}"}
            if experiments and not selectors.intersection(experiments):
                continue
            matched.update(selectors.intersection(experiments))
            config = entry[spec.get("config_field", "config")]
            configuration = ROOT / config
            if not configuration.resolve().is_relative_to(ROOT) or not configuration.is_file():
                raise ValueError(f"Missing/non-repository configuration: {config}")
            datasets = entry.get("datasets", spec["datasets"][entry["dataset"]]) + spec.get("requires", [])
            for seed in entry.get("seeds", spec.get("seeds", [1, 2])):
                if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                    raise ValueError("Seeds must be integers in [0, 2**32)")
                jobs.append({
                    "algorithm": algorithm, "experiment": experiment, "seed": seed,
                    "key": f"{algorithm}/{experiment}/seed-{seed}",
                    "config": config, "config_sha256": digest(configuration),
                    "datasets": sorted(set(datasets)), "entry": entry,
                    "profile": ("long" if selectors.intersection(long_running) else
                                spec.get("profiles", {}).get(experiment, spec.get("profile", "train"))),
                })
    if not jobs or set(experiments) - matched:
        raise ValueError(f"No matching experiments, or unknown filters: {set(experiments) - matched}")
    valid_long = {j["experiment"] for j in jobs} | {f"{j['algorithm']}/{j['experiment']}" for j in jobs}
    if set(long_running) - valid_long:
        raise ValueError("Long-running override is outside the selected experiments")
    if len({j["key"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate experiment/seed")
    return jobs


def dataset_order(campaign, jobs):
    selected, visiting, result = set(), set(), []

    def visit(name):
        if name in visiting:
            raise ValueError(f"Dataset dependency cycle: {name}")
        if name in selected:
            return
        if name not in campaign["datasets"]:
            raise ValueError(f"Unregistered dataset: {name}")
        visiting.add(name)
        for dependency in campaign["datasets"][name].get("requires", []):
            visit(dependency)
        visiting.remove(name)
        selected.add(name)
        result.append(name)

    for job in jobs:
        for name in job["datasets"]:
            visit(name)
    return result


class Slurm:
    def __init__(self, campaign, session, *, dry_run=False, runtime_source=None):
        self.campaign, self.session, self.dry_run = campaign, Path(session), dry_run
        self.runtime_source = Path(runtime_source) if runtime_source else ROOT
        self.commands = []

    def submit(self, phase, resources, *, array=None, dependencies=(), index=None, job_name=None, begin=None):
        source = self.runtime_source if phase == "worker" else ROOT
        args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1",
                f"--job-name={job_name or 'osl-' + phase}",
                f"--output={self.session}/slurm/{phase}-%A_%a.out",
                f"--error={self.session}/slurm/{phase}-%A_%a.err",
                f"--chdir={source}"]
        args += [f"--{key.replace('_', '-')}={value}" for key, value in resources.items()]
        if array is not None:
            args.append("--array=" + ",".join(map(str, array)))
        if phase == "worker":
            args.append("--no-requeue")
        if dependencies:
            args.append("--dependency=afterany:" + ":".join(dict.fromkeys(dependencies)))
        if begin:
            args.append("--begin=" + begin)
        environment = self.campaign["environment"]
        command = ["bash", str(source / "tools/slurm/experiment_job.sh"),
                   environment["conda_sh"], environment["conda_env"]]
        if phase in {"worker", "implementation"}:
            command.append("--gpu")
        command += [str(source / "tools/slurm/queue_experiments.py"), "--internal", phase, "--session", str(self.session)]
        if index is not None:
            command += ["--index", str(index)]
        args += ["--wrap", shlex.join(command)]
        self.commands.append(args)
        print(shlex.join(args), flush=True)
        if self.dry_run:
            return str(1000 + len(self.commands))
        (self.session / "slurm").mkdir(parents=True, exist_ok=True)
        output = subprocess.check_output(args, text=True).strip()
        identifier = output.split(";")[0]
        if not identifier.isdigit():
            raise RuntimeError(f"Unexpected sbatch response: {output}")
        return identifier


def active_jobs(state):
    identifiers = sorted({r["job_id"] for r in state.values()})
    if not identifiers:
        return set()
    # Fail closed if the scheduler cannot be queried; don't duplicate costly jobs.
    result = subprocess.run(["squeue", "-h", "-r", "-j", ",".join(identifiers), "-o", "%i"],
                            text=True, capture_output=True)
    if result.returncode and result.stderr.strip() and "Invalid job id" not in result.stderr:
        raise RuntimeError(f"Cannot check active submissions: {result.stderr}")
    return set(result.stdout.split())


def launch(campaign, jobs, *, dry_run=False):
    output = Path(campaign["output_root"])
    session = output / "submissions" / (
        "DRY-RUN" if dry_run else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    datasets = dataset_order(campaign, jobs)
    if dry_run:
        scheduler = Slurm(campaign, session, dry_run=True)
        prep = {}
        for index, name in enumerate(datasets):
            prep[name] = scheduler.submit(
                "prepare", campaign["resources"]["prepare"], index=index,
                dependencies=[prep[d] for d in campaign["datasets"][name].get("requires", [])])
        scheduler.submit("dispatch", campaign["resources"]["control"], dependencies=list(prep.values()))
        print(json.dumps({"runs": len(jobs), "datasets": datasets,
                          "from_scratch": bool(campaign.get("from_scratch", False)),
                          "selected": {job["key"]: job["profile"] for job in jobs},
                          "GPU_profiles": campaign["resources"],
                          "note": ("Full training arrays are chosen after data validation; historical baselines are ignored."
                                   if campaign.get("from_scratch") else
                                   "GPU arrays are chosen after data validation and historical-log classification.")}, indent=2))
        return session
    with locked(output / ".queue.lock"):
        state = read_json(output / "active.json", {})
        active = active_jobs(state)
        pending = []
        for job in jobs:
            record = state.get(job["key"])
            if record and record["job_id"] in active:
                print(f"Already queued/running: {job['key']} -> {record['job_id']}")
            else:
                pending.append(job)
        if not pending:
            return None
        jobs = pending
        datasets = dataset_order(campaign, jobs)
        session.mkdir(parents=True)
        manifest = {"created_utc": now(), "campaign": campaign, "jobs": jobs,
                    "datasets": datasets, "source_revision": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
        write_json(session / "manifest.json", manifest)
        scheduler = Slurm(campaign, session)
        preparation = {}
        try:
            for index, name in enumerate(datasets):
                preparation[name] = scheduler.submit(
                    "prepare", campaign["resources"]["prepare"], index=index,
                    dependencies=[preparation[d] for d in campaign["datasets"][name].get("requires", [])])
            dispatcher = scheduler.submit("dispatch", campaign["resources"]["control"],
                                          dependencies=list(preparation.values()))
        except Exception:
            write_json(session / "submission_failure.json", {"traceback": traceback.format_exc(),
                                                            "submitted_preparation": preparation})
            raise
        for job in jobs:
            state[job["key"]] = {"job_id": dispatcher, "session": str(session)}
        write_json(output / "active.json", state)
        write_json(session / "submission.json", {"preparation": preparation, "dispatcher": dispatcher})
    print(f"Queued {len(jobs)} experiments. Preparation and status: {session}")
    return session


def launch_datasets(campaign, jobs, selected=(), *, dry_run=False):
    """Submit one CPU preparation per collection, without a training dispatcher."""
    names = list(dict.fromkeys(selected)) if selected else [
        name for name, spec in campaign["datasets"].items() if "path" in spec]
    if not names:
        raise ValueError("No datasets selected")
    datasets = dataset_order(campaign, [{"datasets": names}])
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in datasets):
        raise ValueError("Dataset IDs must be safe directory names")
    # Recipes supply the manifests and media contracts used by prepare().
    jobs = [job for job in jobs if set(job["datasets"]).intersection(datasets)]
    for name in names:
        if "path" in campaign["datasets"][name] and not any(name in job["datasets"] for job in jobs):
            raise ValueError(f"No selected recipe describes dataset: {name}")
    output = Path(campaign["output_root"])
    session = output / "dataset-submissions" / (
        "DRY-RUN" if dry_run else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    manifest = {"created_utc": now(), "campaign": campaign, "jobs": jobs,
                "datasets": datasets, "mode": "datasets-only"}
    # Changing a root, source or recipe must not reuse an unrelated active job.
    identity = hashlib.sha256(json.dumps({
        "data_root": campaign["data_root"], "datasets": campaign["datasets"],
        "recipes": sorted({(job["config"], job["config_sha256"]) for job in jobs}),
    }, sort_keys=True).encode()).hexdigest()

    def submit(state, active):
        scheduler = Slurm(campaign, session, dry_run=dry_run)
        preparation = {}
        try:
            for index, name in enumerate(datasets):
                record = state.get(name, {})
                if record.get("identity") == identity and record.get("job_id") in active:
                    preparation[name] = record["job_id"]
                    print(f"Already queued/running: {name} -> {record['job_id']}")
                    continue
                preparation[name] = scheduler.submit(
                    "prepare", campaign["resources"]["prepare"], index=index,
                    job_name=f"osl-data-{name}",
                    dependencies=[preparation[d] for d in campaign["datasets"][name].get("requires", [])])
                state[name] = {"identity": identity, "job_id": preparation[name], "session": str(session)}
                if not dry_run:
                    write_json(output / "dataset-active.json", state)
        finally:
            if not dry_run:
                write_json(session / "submission.json", {"preparation": preparation})
        return preparation

    if dry_run:
        submit({}, set())
        print(json.dumps({"mode": "datasets-only", "datasets": datasets,
                          "data_root": campaign["data_root"]}, indent=2))
    else:
        with locked(output / ".queue.lock"):
            state = read_json(output / "dataset-active.json", {})
            active = active_jobs(state)
            session.mkdir(parents=True)
            write_json(session / "manifest.json", manifest)
            submit(state, active)
        print(f"Dataset jobs and validation reports: {session}")
    return session


@contextmanager
def shared_workspace(data_root):
    with tempfile.TemporaryDirectory(prefix="osl-preflight-") as directory:
        workspace = Path(directory)
        (workspace / "data").symlink_to(data_root, target_is_directory=True)
        with working_directory(workspace):
            yield workspace


def prepare(manifest, session, index):
    campaign = manifest["campaign"]
    name = manifest["datasets"][index]
    spec = campaign["datasets"][name]
    context = {**campaign, "dataset": name,
               "documents": [config_document(ROOT / j["config"]) for j in manifest["jobs"]
                             if name in j["datasets"]]}
    # Dependencies (references/weights) need no experiment documents.
    result = {"dataset": name, "started_utc": now(), "status": "preparing"}
    try:
        with locked(Path(campaign["data_root"]) / ".locks" / f"{name}.lock"):
            instance = adapter(spec["adapter"])
            try:
                evidence = instance.validate(spec, context)
                result["reused"] = True
            except (OSError, ValueError, KeyError, TypeError):
                try:
                    instance.prepare(spec, context)
                    evidence = instance.validate(spec, context)
                except (OSError, ValueError, KeyError, TypeError):
                    if not spec.get("repair_commands"):
                        raise
                    from tools.slurm.experiment_data import repair_commands
                    repair_commands(spec, context)
                    evidence = instance.validate(spec, context)
            result.update(status="ready", evidence=evidence)
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
    result["ended_utc"] = now()
    write_json(session / "data" / f"{name}.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["status"] == "ready" else 2


def data_gate(manifest, session):
    failures = {}
    for name in manifest["datasets"]:
        result = read_json(session / "data" / f"{name}.json", {})
        if result.get("status") != "ready":
            failures[name] = result.get("error", "Preparation job did not finish successfully")
    return failures


def available_verification_gpus():
    try:
        features = subprocess.check_output(
            ["sinfo", "-h", "-p", "gpu4", "-o", "%f"], text=True)
        return {kind for kind in ("a100", "v100") if kind in features}
    except (OSError, subprocess.CalledProcessError):
        return set()


def dispatch(manifest, session):
    from tools.slurm.experiment_adapters import find_baseline
    from tools.slurm.experiment_retries import learned_allocation, seconds
    campaign = manifest["campaign"]
    failures = data_gate(manifest, session)
    prepared = []
    inventory_cache = {}
    gpu_types = None
    checks = {}
    requests = {}
    prior_requests = read_json(session / "verification-plan.json", {})
    if not failures:
        with shared_workspace(campaign["data_root"]) as workspace:
            for index, job in enumerate(manifest["jobs"]):
                try:
                    algorithm = adapter(campaign["algorithms"][job["algorithm"]]["adapter"])
                    check = algorithm.preflight(job, campaign, workspace)
                    if not check["ready"] and str(index) in prior_requests:
                        check["errors"] = [*check["errors"], "Implementation check failed or was incomplete; inspect its private report"]
                    elif not check["ready"] and hasattr(algorithm, "prepare_verification"):
                        request = algorithm.prepare_verification(job, campaign, workspace)
                        if request:
                            requests[str(index)] = request
                    checks[job["key"]] = check
                except Exception as error:
                    checks[job["key"]] = {"ready": False, "errors": [str(error)]}
    if requests:
        write_json(session / "verification-plan.json", requests)
        scheduler = Slurm(campaign, session)
        identifier = scheduler.submit("implementation", campaign["resources"]["verify"], array=[int(i) for i in requests])
        dispatcher = scheduler.submit("dispatch", campaign["resources"]["control"], dependencies=[identifier])
        write_json(session / "implementation-submission.json", {"array": identifier, "dispatcher": dispatcher})
        # Collectors and duplicate detection must follow the dynamically queued
        # dispatcher while implementation checks run, before training exists.
        write_json(session / "gpu_submission.json", {"arrays": [identifier], "reporter": dispatcher,
                                                       "phase": "implementation"})
        with locked(Path(campaign["output_root"]) / ".queue.lock"):
            state = read_json(Path(campaign["output_root"]) / "active.json", {})
            for job in manifest["jobs"]:
                state[job["key"]] = {"job_id": dispatcher, "session": str(session)}
            write_json(Path(campaign["output_root"]) / "active.json", state)
        return 0
    # Recheck per-recipe contracts even when all shared datasets are present.
    if not failures:
        with shared_workspace(campaign["data_root"]) as workspace:
            for job in manifest["jobs"]:
                try:
                    if digest(ROOT / job["config"]) != job["config_sha256"]:
                        raise ValueError("Configuration changed since submission")
                    algorithm = adapter(campaign["algorithms"][job["algorithm"]]["adapter"])
                    check = checks.get(job["key"]) or algorithm.preflight(job, campaign, workspace)
                    if not check["ready"]:
                        raise ValueError("; ".join(check["errors"]))
                    files = required_files(config_document(ROOT / job["config"]), campaign["data_root"])
                    inventory = {}
                    for name, path in files.items():
                        if name not in inventory_cache:
                            inventory_cache[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
                        inventory[name] = inventory_cache[name]
                    identity = {"config_sha256": job["config_sha256"], "seed": job["seed"],
                                "manifest_sha256": {name: info["sha256"] for name, info in inventory.items()
                                                    if name.endswith(".json")}}
                    roots = [str(Path(campaign["output_root"]) / "runs" / "{algorithm}" /
                                 "{experiment}" / "seed-{seed}"), *campaign.get("baseline_roots", [])]
                    learned = learned_allocation(campaign, job, identity)
                    baseline = (None if campaign.get("from_scratch") or learned.get("pending") else
                                find_baseline(job, roots, identity))
                    profile = "verify" if baseline else job["profile"]
                    resources = dict(campaign["resources"][profile])
                    if not baseline and learned.get("time") and seconds(learned["time"]) > seconds(resources["time"]):
                        resources["time"] = learned["time"]
                    gpu = str((baseline or {}).get("gpu", "")).lower()
                    # The initial campaign uses A100/V100 on gpu4; prefer the
                    # baseline type within that pool without changing equality.
                    if baseline and ("v100" in gpu or "a100" in gpu):
                        if gpu_types is None:
                            gpu_types = available_verification_gpus()
                        kind = "v100" if "v100" in gpu else "a100"
                        if kind in gpu_types:
                            resources["constraint"] = kind
                    prepared.append({**job, "identity": identity, "inventory": inventory,
                                     "baseline": baseline, "mode": "verify" if baseline else "train",
                                     "resources": resources, "preflight": check,
                                     "attempt": str(session.name)})
                except Exception as error:
                    failures[job["key"]] = f"{type(error).__name__}: {error}"
    write_json(session / "readiness.json", {"ready": not failures, "failures": failures})
    if failures and (not prepared or any(name in manifest["datasets"] for name in failures)):
        write_json(session / "report.json", {
            "status": "blocked", "failures": failures, "runs": len(manifest["jobs"]),
            "paper_reproduced": False})
        (session / "report.md").write_text(
            "# Blocked campaign\n\nNo GPU experiments were queued.\n\n" +
            "\n".join(f"- {name}: {error}" for name, error in failures.items()) + "\n")
        print("No GPU jobs queued. See " + str(session / "report.json"), flush=True)
        if campaign.get("publication", {}).get("enabled"):
            from tools.slurm.experiment_release import publish_campaign
            publish_campaign(manifest, session)
        return 2
    manifest["blocked_jobs"] = [{**job, "reason": failures[job["key"]]} for job in manifest["jobs"] if job["key"] in failures]
    manifest["jobs"] = prepared
    manifest["implementation_sha256"] = implementation_identity()
    manifest["runtime_source"] = str(ROOT)
    write_json(session / "manifest.json", manifest)
    groups = defaultdict(list)
    for index, job in enumerate(prepared):
        groups[json.dumps(job["resources"], sort_keys=True)].append(index)
    scheduler = Slurm(campaign, session)
    identifiers = []
    with locked(Path(campaign["output_root"]) / ".queue.lock"):
        state = read_json(Path(campaign["output_root"]) / "active.json", {})
        submitted = set()
        try:
            for resources, indices in groups.items():
                identifier = scheduler.submit("worker", json.loads(resources), array=indices)
                identifiers.append(identifier)
                for index in indices:
                    submitted.add(index)
                    job = prepared[index]
                    state[job["key"]] = {"job_id": f"{identifier}_{index}", "session": str(session)}
                    write_json(Path(campaign["output_root"]) / "active.json", state)
        except Exception as error:
            for index in set(range(len(prepared))) - submitted:
                write_json(session / "outcomes" / f"{index}.json",
                           {"status": "failed", "error": f"Submission failed: {error}"})
        reporter = scheduler.submit("report", campaign["resources"]["control"], dependencies=identifiers)
    write_json(session / "gpu_submission.json", {"arrays": identifiers, "reporter": reporter})
    return 0


def implementation(manifest, session, index):
    job = manifest["jobs"][index]
    request = read_json(session / "verification-plan.json")[str(index)]
    algorithm = adapter(manifest["campaign"]["algorithms"][job["algorithm"]]["adapter"])
    return algorithm.verify_implementation(job, request, session / "implementation-checks")


def stage_data(job, campaign, workspace):
    """Copy and hash only required files. Never silently read master media in place."""
    needed = sum(info["bytes"] for info in job["inventory"].values())
    reserve = int(campaign.get("local_reserve_gb", 10) * 1e9)
    if shutil.disk_usage(workspace).free < needed + reserve:
        raise RuntimeError(f"Insufficient node-local storage: need {needed} bytes plus {reserve} reserved")
    for logical, info in job["inventory"].items():
        relative = Path(logical)
        source = master_path(campaign["data_root"], relative)
        if not source.resolve().is_relative_to(Path(campaign["data_root"]).resolve()):
            raise ValueError(f"External dataset path: {source}")
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != info["sha256"]:
            raise ValueError(f"Staged file changed since preflight: {logical}")
    return needed


def attempt_directory(campaign, job):
    return (Path(campaign["output_root"]) / "runs" / job["algorithm"] /
            job["experiment"] / f"seed-{job['seed']}" / "attempts" / job["attempt"])


def worker(manifest, session, index):
    job, campaign = manifest["jobs"][index], manifest["campaign"]
    output = attempt_directory(campaign, job)
    output.mkdir(parents=True, exist_ok=True)
    outcome = {"status": "incomplete", "mode": job["mode"], "started_utc": now(),
               "output": str(output), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    array = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "unknown"))
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "4294967294")
    outcome.update(slurm_stdout=str(session / "slurm" / f"worker-{array}_{task}.out"),
                   slurm_stderr=str(session / "slurm" / f"worker-{array}_{task}.err"))
    write_json(session / "outcomes" / f"{index}.json", outcome)
    monitor = None
    try:
        with locked(output.parent.parent / ".worker.lock", blocking=False):
            local_root = os.environ.get("SLURM_TMPDIR", "/tmp")
            with tempfile.TemporaryDirectory(prefix=f"osl-{os.getuid()}-{index}-", dir=local_root) as directory:
                workspace = Path(directory)
                started = time.monotonic()
                outcome["staged_bytes"] = stage_data(job, campaign, workspace)
                outcome["staging_seconds"] = time.monotonic() - started
                environment = os.environ.copy()
                environment.update(
                    PYTHONHASHSEED=str(job["seed"]), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                    OSL_PRETRAINED_WEIGHTS="1",
                    HF_HOME=str(Path(campaign["data_root"]) / "cache/huggingface"),
                    HF_HUB_CACHE=str(Path(campaign["data_root"]) / "cache/huggingface/hub"),
                    MPLCONFIGDIR=str(workspace / "matplotlib"),
                )
                with (output / "gpu.csv").open("w") as log:
                    monitor = subprocess.Popen([
                        "nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total",
                        "--format=csv", "--loop=60"], stdout=log, stderr=subprocess.STDOUT)
                command = [
                    sys.executable, str(ROOT / "tools/reproduction/record_training.py"),
                    "--source", str(Path(campaign["output_root"]) / "runs" / job["algorithm"]),
                    "--archive", str(Path(campaign["output_root"]) / "archive" / job["algorithm"]),
                    "--run", str(output.relative_to(Path(campaign["output_root"]) / "runs" / job["algorithm"])),
                    "--cwd", str(workspace), "--",
                    sys.executable, "-u", str(SCRIPT), "--internal", "train",
                    "--session", str(session), "--index", str(index),
                ]
                command[command.index("--"):command.index("--")] = [
                    "--log-link", str(output / "training.log")]
                with (output / "recorder.log").open("x") as log:
                    completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                comparison = read_json(output / "comparison.json", {})
                result = read_json(output / "results.json", {})
                outcome["status"] = ("verification_passed" if comparison.get("status") == "passed" and completed.returncode == 0
                                     else "mismatch" if comparison.get("status") == "mismatch"
                                     else "completed" if result and completed.returncode == 0 else "failed")
                outcome["returncode"] = completed.returncode
    except Exception as error:
        outcome.update(status="failed", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc())
    finally:
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        outcome["ended_utc"] = now()
        write_json(session / "outcomes" / f"{index}.json", outcome)
    return 0 if outcome["status"] in {"completed", "verification_passed"} else 1


def train(manifest, session, index):
    import importlib.metadata
    import torch
    campaign, job = manifest["campaign"], manifest["jobs"][index]
    if digest(ROOT / job["config"]) != job["config_sha256"]:
        raise ValueError("Configuration changed since preflight")
    if implementation_identity() != manifest["implementation_sha256"]:
        raise ValueError("Implementation changed since preflight; rerun the launcher")
    output = attempt_directory(campaign, job)
    metadata = {
        "kind": job["mode"], "identity": job["identity"], "gpu": torch.cuda.get_device_name(0),
        "started_utc": now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "timm", "numpy")},
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "implementation_sha256": manifest["implementation_sha256"],
        "pretrained": read_json(session / "data/pretrained.json"),
    }
    write_json(output / "experiment.json", metadata)
    algorithm = adapter(campaign["algorithms"][job["algorithm"]]["adapter"])
    if job.get("completed_training"):
        result = algorithm.recover_training(job, output)
    else:
        result = algorithm.train(job, output)
    if implementation_identity() != manifest["implementation_sha256"]:
        raise ValueError("Implementation changed during the experiment")
    metadata = read_json(output / "experiment.json", metadata)
    metadata.update(ended_utc=now(), status=result["status"])
    write_json(output / "experiment.json", metadata)
    return 0


def report(manifest, session):
    from tools.slurm.experiment_retries import recover
    supervision = read_json(session / "timeout-supervision.json", {})
    if supervision:
        manifest = {**manifest, "campaign": {**manifest["campaign"],
                    "timeout_retries": supervision["timeout_retries"]},
                    "runtime_source": supervision.get("runtime_source", manifest.get("runtime_source"))}
    retries = recover(manifest, session)
    rows = []
    for index, job in enumerate(manifest["jobs"]):
        row = read_json(session / "outcomes" / f"{index}.json", {"status": "incomplete"})
        row.update(key=job["key"], mode=job.get("mode"))
        if job.get("attempt"):
            output = attempt_directory(manifest["campaign"], job)
            row["results"] = read_json(output / "results.json")
            row["comparison"] = read_json(output / "comparison.json")
        rows.append(row)
    result = {"ended_utc": now(), "counts": dict(Counter(r["status"] for r in rows)),
              "runs": rows, "paper_reproduced": False}
    if retries:
        result["timeout_retries"] = retries
    result["paper_comparisons"] = {}
    for name, spec in manifest["campaign"]["algorithms"].items():
        completed = [(j, r) for j, r in zip(manifest["jobs"], rows)
                     if j["algorithm"] == name and r["status"] == "completed"]
        if completed:
            algorithm = adapter(spec["adapter"])
            if hasattr(algorithm, "summarize"):
                try:
                    result["paper_comparisons"][name] = algorithm.summarize(completed)
                except (KeyError, TypeError, ValueError) as error:
                    result["paper_comparisons"][name] = {"error": str(error), "status": "unmapped_protocol"}
    write_json(session / "report.json", result)
    lines = ["# Experiment campaign", "", f"Counts: {result['counts']}", "",
             "| Experiment | Action | Status |", "|---|---|---|"]
    lines += [f"| {r['key']} | {r['mode']} | {r['status']} |" for r in rows]
    (session / "report.md").write_text("\n".join(lines) + "\n")
    if (Path(manifest["campaign"]["output_root"]) / ".publication-hold").exists():
        result["publication"] = {"status": "held_for_review"}
        write_json(session / "report.json", result)
    elif manifest["campaign"].get("publication", {}).get("enabled"):
        from tools.slurm.experiment_release import publish_campaign
        result["publication"] = publish_campaign(manifest, session)
        write_json(session / "report.json", result)
    print(json.dumps(result, indent=2))
    return 0 if all(r["status"] in {"completed", "verification_passed"} for r in rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "reproduction/localization.yaml")
    parser.add_argument("--profile", type=Path, help="Local cluster/publication overrides; kept outside version control")
    parser.add_argument("--algorithm", action="append", default=[])
    parser.add_argument("--experiment", action="append", default=[])
    parser.add_argument("--long-running", action="append", default=[])
    parser.add_argument("--data-root")
    parser.add_argument("--output-root")
    parser.add_argument("--account")
    parser.add_argument("--qos")
    parser.add_argument("--resource", action="append", default=[], metavar="PROFILE.KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-scratch", action="store_true",
                        help="Run full training in new attempts, ignoring historical first-epoch baselines")
    parser.add_argument("--datasets-only", action="store_true",
                        help="Queue separate CPU download/validation jobs; do not queue training")
    parser.add_argument("--dataset", action="append", default=[], metavar="KEY",
                        help="Dataset key to prepare with --datasets-only (repeatable; default: all collections)")
    parser.add_argument("--internal", choices=["prepare", "dispatch", "implementation", "worker", "train", "report"],
                        help=argparse.SUPPRESS)
    parser.add_argument("--session", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.internal:
        if not args.session:
            parser.error("Internal phase requires --session")
        session = args.session.resolve()
        manifest = read_json(session / "manifest.json")
        index = args.index
        if args.internal in {"prepare", "implementation", "worker", "train"} and index is None:
            index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        function = globals()[args.internal]
        return (function(manifest, session, index) if index is not None
                else function(manifest, session))
    try:
        if args.dataset and not args.datasets_only:
            parser.error("--dataset requires --datasets-only")
        campaign = load_campaign(args.campaign, args)
        jobs = select_jobs(campaign, args.algorithm, args.experiment, args.long_running)
        if args.datasets_only:
            if args.output_root is None:
                campaign["output_root"] = str(Path(campaign["data_root"]) / ".jobs")
            launch_datasets(campaign, jobs, args.dataset, dry_run=args.dry_run)
        else:
            if campaign.get("include_registered", False):
                from tools.slurm.reproduce_localization import queue_campaign
                queue_campaign(campaign, jobs, dry_run=args.dry_run)
            else:
                launch(campaign, jobs, dry_run=args.dry_run)
    except (ValueError, KeyError, FileNotFoundError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
