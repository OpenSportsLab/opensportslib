"""Publish named OSL prediction manifests beside their matching trained models."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.slurm.experiment_io import ROOT, digest, locked, now, read_json, write_json


def descriptor(job, output):
    """Validate saved inference output without modifying its bytes or time axis."""
    output = Path(output)
    result, experiment = read_json(output / "results.json", {}), read_json(output / "experiment.json", {})
    if job.get("mode") != "train" or result.get("status") != "completed" or experiment.get("kind") != "train":
        raise ValueError("Prediction publication requires completed full training and evaluation")
    if job.get("identity") is not None and any(r.get("identity") != job["identity"] for r in (result, experiment)):
        raise ValueError("Prediction run identity differs from the selected experiment")
    if job.get("identity", {}).get("seed", job["seed"]) != job["seed"]:
        raise ValueError("Prediction filename seed differs from the run identity")
    path = output / "predictions.json"
    if not path.is_file():
        raise FileNotFoundError(f"No saved prediction manifest: {path}")
    document = read_json(path)
    if not isinstance(document, dict) or document.get("version") != "2.0" or document.get("task") not in {"localization", "action_spotting"} or not isinstance(document.get("data"), list):
        raise ValueError("Expected an OSL JSON v2 localization prediction manifest")
    recipe = read_json(output / "recipe.json", {})
    classes = set(recipe.get("DATA", {}).get("common", {}).get("classes", []))
    classes.update(recipe.get("TRAIN", {}).get("sampling", {}).get("auxiliary", {}).get("classes", []))
    identities, events = set(), 0
    for row in document["data"]:
        identity = row.get("id")
        if identity is None or not isinstance(identity, (str, int)) or identity in identities:
            raise ValueError("Prediction sample IDs must be present and unique")
        identities.add(identity)
        if not isinstance(row.get("inputs"), list) or not row["inputs"] or any(not i.get("path") for i in row["inputs"]):
            raise ValueError(f"Prediction sample {identity!r} has no input reference")
        if not isinstance(row.get("events"), list):
            raise ValueError(f"Prediction sample {identity!r} has no event list")
        for event in row["events"]:
            label = event.get("label")
            if not isinstance(label, str) or (classes and label not in classes):
                raise ValueError(f"Prediction sample {identity!r} has an unknown label")
            position, confidence = event.get("position_ms"), event.get("confidence")
            if not isinstance(position, (int, float)) or not math.isfinite(position) or position < 0:
                raise ValueError(f"Prediction sample {identity!r} has an invalid timestamp")
            if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Prediction sample {identity!r} has an invalid confidence")
            events += 1
    if not identities:
        raise ValueError("Prediction manifest contains no samples")
    expected = job.get("preflight", {}).get("splits", {}).get("test", {}).get("videos")
    if expected is not None and len(identities) != expected:
        raise ValueError(f"Prediction manifest has {len(identities)} samples; expected {expected}")
    pooling = job.get("entry", {}).get("pooling")
    algorithm = pooling.lower().replace("++", "pp") if pooling else job["algorithm"]
    dataset = job.get("entry", {}).get("dataset") or recipe.get("DATA", {}).get("common", {}).get("dataset_name")
    if not dataset:
        raise ValueError("Prediction filename requires an explicit dataset identity")
    method = "nms" if pooling else recipe.get("TRAIN", {}).get("selection", {}).get("postprocessing", "configured")
    slug = lambda value: re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-")
    name = "__".join(map(slug, (algorithm, dataset, job["experiment"], f"seed-{job['seed']}", "test", method.replace("_", "-")))) + ".osl.json"
    git_hash = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            git_hash.update(chunk)
    return {"path": "predictions/" + name, "sha256": digest(path), "git_blob_sha1": git_hash.hexdigest(),
            "bytes": path.stat().st_size, "samples": len(identities), "events": events,
            "format": "OSL JSON 2.0", "task": document["task"], "split": "test", "postprocessing": method,
            "algorithm": algorithm, "dataset": dataset, "experiment": job["experiment"], "seed": job["seed"],
            "checkpoint_sha256": result["checkpoint_sha256"]}


def file_map(info):
    return {item.rfilename: (item.blob_id, item.lfs.sha256 if item.lfs else None) for item in info.siblings}


def publish_predictions(job, output, receipt):
    """Use OSL's file uploader, verify remote bytes and retain immutable URLs."""
    from huggingface_hub import HfApi, hf_hub_download
    output = Path(output)
    with locked(output / ".model-card.lock"):
        current = read_json(output / "publication.json", receipt)
        if current.get("status") != "published" or current.get("model_url") != receipt.get("model_url"):
            raise ValueError("Prediction publication requires the matching published model receipt")
        record = descriptor(job, output)
        if current.get("training_checkpoint_sha256") != record["checkpoint_sha256"]:
            raise ValueError("Predictions and published model refer to different training checkpoints")
        api = HfApi()
        original = api.model_info(current["repo"], revision=current["commit"], files_metadata=True)
        before = api.model_info(current["repo"], revision=current["revision"], files_metadata=True)
        expected, files = file_map(original), file_map(before)
        for name in ("model.pth", "config.yaml"):
            if name not in expected or files.get(name) != expected[name]:
                raise ValueError(f"Published {name} no longer matches this experiment")
        matches = lambda values: values is not None and (values[1] == record["sha256"] if values[1] else values[0] == record["git_blob_sha1"])
        if not matches(files.get(record["path"])):
            command = [sys.executable, str(ROOT / "tools/upload/upload_model_hf.py"), "file", "--repo-id", current["repo"],
                       "--revision", current["revision"], "--file-path", str(output / "predictions.json"),
                       "--path-in-repo", record["path"], "--commit-message", f"Publish OSL predictions for {job['experiment']}, seed {job['seed']}"]
            completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(completed.stdout[-4000:])
            after = api.model_info(current["repo"], revision=current["revision"], files_metadata=True)
            changed = file_map(after)
            allowed = {record["path"], ".gitattributes"}
            if {k: v for k, v in files.items() if k not in allowed} != {k: v for k, v in changed.items() if k not in allowed}:
                raise RuntimeError("A model artifact outside the prediction upload changed")
            if files.get(".gitattributes") != changed.get(".gitattributes"):
                old = Path(hf_hub_download(current["repo"], ".gitattributes", revision=before.sha)).read_text().splitlines()
                new = Path(hf_hub_download(current["repo"], ".gitattributes", revision=after.sha)).read_text().splitlines()
                rule = record["path"] + " filter=lfs diff=lfs merge=lfs -text"
                if set(old) - set(new) or set(new) - set(old) != {rule}:
                    raise RuntimeError("Unexpected LFS tracking changes outside the prediction path")
            if before.private != after.private or not matches(changed.get(record["path"])):
                raise RuntimeError("Remote prediction checksum or repository visibility differs")
        else:
            after = before
        if digest(output / "predictions.json") != record["sha256"]:
            raise RuntimeError("Local prediction manifest changed during publication")
        previous = current.get("predictions", {})
        if previous.get("sha256") == record["sha256"] and previous.get("path") == record["path"] and previous.get("commit"):
            commit = previous["commit"]
        else:
            commit = after.sha
        record.update(commit=commit, url=f"https://huggingface.co/{current['repo']}/resolve/{commit}/{quote(record['path'], safe='/')}",
                      model_commit=current["commit"])
        current["predictions"] = record
        write_json(output / "publication.json", current)
        return current


def backfill(state_path, report_path, workers=4, only_missing=False):
    from tools.slurm.dataset_cards import collect_runs, scheduler_states
    snapshot = collect_runs(state_path, scheduler_states())
    selected = [r for r in snapshot["runs"] if r["status"] == "completed" and r.get("huggingface")]
    if only_missing:
        selected = [r for r in selected if not r["huggingface"].get("predictions", {}).get("url")]
    results, failures = [], {}
    write_json(report_path, {"updated_utc": now(), "selected": len(selected), "predictions": results, "failures": failures})

    def run(record):
        session = Path(record["session"])
        manifest = read_json(session / "manifest.json")
        job = next(j for j in manifest["jobs"] if j["key"] == record["key"])
        updated = publish_predictions(job, record["output"], record["huggingface"])
        with locked(session / ".prediction-publication.lock"):
            publication = read_json(session / "publication.json")
            for row in publication["runs"]:
                if row["key"] == record["key"]:
                    row["huggingface"] = updated
            write_json(session / "publication.json", publication)
            if publication.get("archive"):
                evidence = Path(publication["archive"]) / job["algorithm"] / job["experiment"] / f"seed-{job['seed']}"
                write_json(evidence / "publication.json", updated)
        return {"key": record["key"], "repo": updated["repo"], **updated["predictions"]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(run, record): record for record in selected}
        for future in as_completed(pending):
            record = pending[future]
            try:
                results.append(future.result())
                print(f"Published {len(results)}/{len(selected)}: {record['key']}", flush=True)
            except Exception as error:
                failures[record["key"]] = f"{type(error).__name__}: {error}"
                print(f"Failed: {record['key']}: {failures[record['key']]}", flush=True)
            write_json(report_path, {"updated_utc": now(), "selected": len(selected), "predictions": results, "failures": failures})
    return {"published": len(results), "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    result = backfill(args.workflow, args.report, args.workers)
    print(json.dumps(result, indent=2))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
