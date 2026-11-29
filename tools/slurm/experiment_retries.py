"""Recover full training attempts that exhaust their Slurm allocation."""

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.slurm.experiment_io import locked, now, read_json, write_json


def seconds(value):
    """Parse the finite time formats accepted by sbatch."""
    days, separator, clock = str(value).partition("-")
    if not separator:
        days, clock = "0", days
    parts = [int(part) for part in clock.split(":")]
    if separator and 1 <= len(parts) <= 3:
        padded = parts + [0] * (3 - len(parts))
        result = padded[0] * 3600 + padded[1] * 60 + padded[2]
    elif len(parts) == 1:
        result = parts[0] * 60
    elif len(parts) == 2:
        result = parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        result = parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        raise ValueError(f"Invalid Slurm time: {value}")
    result += int(days) * 86400
    if result <= 0 or int(days) < 0 or any(part < 0 for part in parts):
        raise ValueError(f"Expected a positive finite Slurm time: {value}")
    return result


def duration(value):
    days, remainder = divmod(int(value), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"


def worker_ids(manifest, session):
    """Recover array-task IDs, including historical resource-group arrays."""
    import json

    groups = list(dict.fromkeys(json.dumps(j.get("resources", {}), sort_keys=True)
                                for j in manifest["jobs"]))
    arrays = read_json(Path(session) / "gpu_submission.json", {}).get("arrays", [])
    parents = dict(zip(groups, arrays))
    return {index: f"{parents[key]}_{index}" for index, job in enumerate(manifest["jobs"])
            if (key := json.dumps(job.get("resources", {}), sort_keys=True)) in parents}


def accounting(identifiers):
    parents = sorted({identifier.split("_")[0] for identifier in identifiers})
    if not parents:
        return {}
    output = subprocess.check_output([
        "sacct", "-n", "-X", "-P", "-j", ",".join(parents),
        "--format=JobID%100,State%40,TimelimitRaw,ElapsedRaw",
    ], text=True)
    records = {}
    for line in output.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) >= 4 and fields[0] in identifiers:
            records[fields[0]] = {"state": fields[1].split()[0].rstrip("+"),
                                  "limit_seconds": int(fields[2]) * 60,
                                  "elapsed_seconds": int(fields[3])}
    return records


def learned_allocation(campaign, job, identity):
    record = read_json(Path(campaign["output_root"]) / "runtime-overrides.json", {}).get(job["key"], {})
    return record if record.get("identity") == identity else {}


def next_allocation(job, output, record, policy):
    from tools.slurm.experiment_adapters import historical_record
    increment = int(policy.get("increment_hours", 24)) * 3600
    maximum = int(policy.get("max_hours", 336)) * 3600
    margin = float(policy.get("margin", 1.25))
    if increment <= 0 or maximum < increment or not math.isfinite(margin) or margin < 1:
        raise ValueError("Invalid timeout retry allocation policy")
    maximum = maximum // increment * increment
    previous = record["limit_seconds"]
    estimate = previous + increment
    recipe = historical_record(Path(output) / "recipe.json", {})
    epochs = recipe.get("TRAIN", {}).get("epochs")
    completed = 0
    for name in ("history.json", "loss.json"):
        for row in historical_record(Path(output) / name, []):
            if not isinstance(row, dict) or not isinstance(row.get("epoch"), int):
                continue
            losses = [row.get("train_loss", row.get("train")), row.get("valid_loss", row.get("valid"))]
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in losses):
                completed = max(completed, row.get("epoch", -1) + 1)
    if completed and isinstance(epochs, int) and epochs > 0:
        estimate = max(estimate, record["elapsed_seconds"] * epochs / completed * margin + 3600)
    rounded = math.ceil(estimate / increment) * increment
    return {"previous_seconds": previous, "next_seconds": min(rounded, maximum),
            "estimated_seconds": math.ceil(estimate), "completed_epochs": completed,
            "total_epochs": epochs, "capped": rounded > maximum,
            "can_retry": previous < maximum}


def related_sessions(session):
    record = read_json(Path(session) / "timeout-retries.json", {})
    values = record.get("related_sessions", [])
    if record.get("retry_session"):
        values = [*values, record["retry_session"]]
    return values


def existing_timeout_retry(campaign, job, identifier):
    """Follow a recorded retry chain even after its workers have finished."""
    active = read_json(Path(campaign["output_root"]) / "active.json", {}).get(job["key"], {})
    latest = active.get("session")
    current, seen = latest, set()
    while current and current not in seen:
        seen.add(current)
        prior = read_json(Path(current) / "manifest.json", {})
        candidate = next((j for j in prior.get("jobs", []) if j.get("key") == job["key"]), {})
        if candidate.get("identity") != job.get("identity"):
            return None
        retry = candidate.get("timeout_retry", {})
        if retry.get("job") == identifier:
            return latest
        current = retry.get("session")
    return None


def recover(manifest, session):
    """Flag genuine timeouts and submit fresh full attempts with more walltime."""
    from tools.slurm.queue_experiments import Slurm, active_jobs, attempt_directory

    session = Path(session)
    campaign = manifest["campaign"]
    policy = campaign.get("timeout_retries", {})
    if not policy.get("enabled"):
        return {}
    with locked(session / ".timeout-retries.lock"):
        record_file = session / "timeout-retries.json"
        previous_record = read_json(record_file, {})
        if previous_record.get("status") in {"queued", "submission_uncertain", "allocation_limit_reached"}:
            return previous_record
        identifiers = worker_ids(manifest, session)
        if not identifiers:
            return {}
        try:
            records = accounting(set(identifiers.values()))
            missing = sorted(set(identifiers.values()) - records.keys())
            if missing:
                raise ValueError(f"Accounting has not returned task records: {missing}")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            result = {"status": "accounting_unavailable", "error": str(error),
                      "checks": previous_record.get("checks", 0) + 1}
            # Accounting can lag job termination. Retry reporting, never training,
            # until the scheduler has supplied the terminal state.
            if result["checks"] <= 5:
                scheduler = Slurm(campaign, session)
                identifier = scheduler.submit("report", campaign["resources"]["control"], begin="now+2minutes")
                submission = read_json(session / "gpu_submission.json", {})
                submission["reporter"] = identifier
                write_json(session / "gpu_submission.json", submission)
                result["deferred_reporter"] = identifier
            write_json(record_file, result)
            return result

        candidates, flags, handled = [], {}, set()
        storage = Path(campaign["output_root"])
        with locked(storage / ".runtime-overrides.lock"):
            overrides = read_json(storage / "runtime-overrides.json", {})
            for index, identifier in identifiers.items():
                job, record = manifest["jobs"][index], records[identifier]
                if record["state"] == "COMPLETED":
                    current = overrides.get(job["key"], {})
                    outcome = read_json(session / "outcomes" / f"{index}.json", {})
                    if (job.get("mode") == "train" and outcome.get("status") == "completed"
                            and current.get("identity") == job.get("identity")):
                        current.update(pending=False, recovered_session=str(session), updated_utc=now())
                    continue
                if record["state"] != "TIMEOUT":
                    if record["state"] in {"FAILED", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL",
                                            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}:
                        path = session / "outcomes" / f"{index}.json"
                        outcome = read_json(path, {})
                        if outcome.get("status") not in {"completed", "verification_passed", "mismatch"}:
                            outcome.update(status="failed", slurm_state=record["state"], slurm_job_id=identifier)
                            outcome.setdefault("error", f"Slurm ended with {record['state']}")
                            write_json(path, outcome)
                    continue
                outcome_path = session / "outcomes" / f"{index}.json"
                outcome = read_json(outcome_path, {})
                output = attempt_directory(campaign, job)
                outcome.update(status="timed_out" if job.get("mode") == "train" else "incomplete",
                               slurm_state="TIMEOUT", slurm_job_id=identifier, runtime_exhausted=True,
                               limit_seconds=record["limit_seconds"], elapsed_seconds=record["elapsed_seconds"])
                write_json(outcome_path, outcome)
                flag = {"job": identifier, "state": "TIMEOUT", "mode": job.get("mode"),
                        "identity": job.get("identity"), **record}
                if job.get("mode") == "train":
                    allocation = next_allocation(job, output, record, policy)
                    flag.update(allocation)
                    prior = existing_timeout_retry(campaign, job, identifier)
                    if prior:
                        flag["handled_session"] = prior
                        handled.add(prior)
                    else:
                        overrides[job["key"]] = {
                            "identity": job["identity"], "time": duration(allocation["next_seconds"]),
                            "pending": True, "source_session": str(session), "source_job": identifier,
                            "updated_utc": now(),
                        }
                    if allocation["can_retry"] and not prior:
                        retry = copy.deepcopy(job)
                        retry.update(mode="train", baseline=None,
                                     resources={**job["resources"], "partition": "batch",
                                                "time": duration(allocation["next_seconds"])},
                                     timeout_retry={"session": str(session), "job": identifier})
                        candidates.append(retry)
                write_json(output / "timeout.json", flag)
                flags[job["key"]] = flag
            write_json(storage / "runtime-overrides.json", overrides)
        if not candidates:
            result = {"status": "queued" if handled else
                      "allocation_limit_reached" if any(f.get("mode") == "train" for f in flags.values())
                      else "no_training_timeouts", "timeouts": flags,
                      "related_sessions": sorted(handled)}
            write_json(record_file, result)
            return result

        with locked(storage / ".queue.lock"):
            registry = read_json(storage / "active.json", {})
            live = active_jobs(registry)
            related = sorted(handled)
            pending = []
            for job in candidates:
                active = registry.get(job["key"], {})
                if active.get("job_id") in live:
                    related.append(active["session"])
                    flags[job["key"]]["existing_job_id"] = active["job_id"]
                else:
                    pending.append(job)
            result = {"status": "queued", "timeouts": flags, "related_sessions": sorted(set(related))}
            if not pending:
                write_json(record_file, result)
                return result
            child = storage / "submissions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            child.mkdir(parents=True)
            for job in pending:
                job["attempt"] = child.name
            retry_manifest = {**manifest, "jobs": pending, "created_utc": now(), "retry_of": str(session)}
            write_json(child / "manifest.json", retry_manifest)
            if (session / "data").is_dir():
                shutil.copytree(session / "data", child / "data")
            result.update(status="submission_uncertain", retry_session=str(child))
            # Persist intent before sbatch: a failed/uncertain submission must not
            # be blindly duplicated on another invocation.
            write_json(record_file, result)
            scheduler = Slurm(campaign, child, runtime_source=manifest.get("runtime_source"))
            groups = defaultdict(list)
            import json
            for index, job in enumerate(pending):
                groups[json.dumps(job["resources"], sort_keys=True)].append(index)
            arrays, submitted = [], set()
            try:
                for resources, indices in groups.items():
                    identifier = scheduler.submit("worker", json.loads(resources), array=indices)
                    arrays.append(identifier)
                    for index in indices:
                        submitted.add(index)
                        registry[pending[index]["key"]] = {"job_id": f"{identifier}_{index}", "session": str(child)}
                    write_json(storage / "active.json", registry)
                reporter = scheduler.submit("report", campaign["resources"]["control"], dependencies=arrays)
                submission = {"arrays": arrays, "reporter": reporter}
                write_json(child / "gpu_submission.json", submission)
                result.update(status="queued", **submission)
            except (OSError, subprocess.CalledProcessError) as error:
                result.update(error=f"{type(error).__name__}: {error}", arrays=arrays)
                write_json(child / "gpu_submission.json", {"arrays": arrays})
                for index in set(range(len(pending))) - submitted:
                    write_json(child / "outcomes" / f"{index}.json", {"status": "failed", "error": result["error"]})
            write_json(record_file, result)
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path)
    args = parser.parse_args()
    manifest = copy.deepcopy(read_json(args.session / "manifest.json"))
    if args.runtime_source:
        manifest["runtime_source"] = str(args.runtime_source.resolve())
    manifest["campaign"].setdefault("timeout_retries", {})["enabled"] = True
    write_json(args.session / "timeout-supervision.json", {
        "runtime_source": manifest.get("runtime_source", str(ROOT)),
        "timeout_retries": manifest["campaign"]["timeout_retries"],
    })
    report = args.session / "report.json"
    if report.is_file() and not (args.session / "report-before-timeout-supervision.json").exists():
        shutil.copyfile(report, args.session / "report-before-timeout-supervision.json")
    from tools.slurm.queue_experiments import report as report_session
    return report_session(manifest, args.session)


if __name__ == "__main__":
    raise SystemExit(main())
