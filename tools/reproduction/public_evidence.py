"""Portable scientific evidence shared by task-specific publication adapters.

Raw execution records stay in the operator's workspace. Public exports use
explicit fields and preserve numeric values; they are never replacement inputs
for resuming an original training attempt.
"""

from copy import deepcopy
import json
from pathlib import Path
import re

SCHEMA = 1
_PRIVATE = re.compile(
    r"/(?:home|ibex/(?:scratch|user)|tmp)/[^\s\"']+|"
    r"\b(?:gpu\d{3}-\d{2}|cn\d{3}-\d{2}|vsc\d{3}-\d{2}(?:-r)?|conf-[\w.-]+|pi-[\w-]+)\b|"
    r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{50,})\b"
)


def _pick(value, fields):
    return {name: deepcopy(value[name]) for name in fields if name in value}


def assert_public(value):
    """Fail closed on operational values in a public export, without echoing them."""
    if _PRIVATE.search(json.dumps(value, allow_nan=False)):
        raise ValueError("Public evidence contains a machine-specific path, account, node or credential")
    def visit(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key.lower() in {"job_id", "slurm_job_id", "hostname", "account", "qos", "node", "token", "api_key"}:
                    raise ValueError(f"Operational field is not public evidence: {key}")
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
    visit(value)
    return value


def portable_path(value, *, category="data"):
    if not isinstance(value, str) or not (value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value)):
        return value
    marker = "/data/"
    if marker in value:
        return "data/" + value.split(marker, 1)[1]
    return category + "/" + Path(value).name


def public_recipe(document):
    """Keep the full recipe, replacing execution locations with portable paths."""
    document = deepcopy(document)
    paths = document.setdefault("SYSTEM", {}).setdefault("paths", {})
    for key in paths:
        paths[key] = "outputs/reproduction" + ("/logs" if key == "log_dir" else "")
    def normalize(item):
        if isinstance(item, dict):
            return {key: normalize(value) for key, value in item.items()
                    if key.lower() not in {"token", "api_key", "account", "qos", "job_id", "slurm_job_id"}}
        if isinstance(item, list):
            return [normalize(value) for value in item]
        return portable_path(item)
    document = normalize(document)
    common = document.get("DATA", {}).get("common", {})
    for split in common.get("splits", {}).values():
        if "results" in split:
            split["results"] = "outputs/reproduction/predictions.json"
    return assert_public(document)


def public_identity(identity):
    result = _pick(identity or {}, ["seed", "config_sha256", "recipe_sha256", "checkpoint_sha256"])
    for key in ["manifest_sha256", "implementation_sha256", "pretrained_sha256"]:
        value = (identity or {}).get(key)
        if isinstance(value, dict):
            result[key] = {portable_path(name): digest for name, digest in value.items()}
    return assert_public(result)


def public_baseline(record):
    result = _pick(record or {}, ["kind", "metrics", "precision", "gpu"])
    if (record or {}).get("identity"):
        result["identity"] = public_identity(record["identity"])
    return assert_public(result)


def public_result(record):
    return assert_public(_pick(record or {}, [
        "status", "seed", "metrics", "checkpoint_sha256", "scope", "paper_reproduced",
        "protocol", "scale", "selected_epoch", "first_epoch_equality_proves_full_run",
    ]))


def public_experiment(record):
    original = (record or {}).get("completed_training", {}).get("experiment", record or {})
    result = _pick(original, ["kind", "seed", "gpu", "packages", "cuda", "cudnn", "elapsed_seconds", "git_head", "implementation_sha256"])
    if original.get("identity"):
        result["identity"] = public_identity(original["identity"])
    source = original.get("source", {})
    if isinstance(source, dict):
        result["source"] = _pick(source, ["original_git_head", "snapshot_git_head", "archive_sha256"])
    return assert_public(result)


def public_history(rows):
    fields = ["epoch", "train", "valid", "train_loss", "valid_loss", "valid_mAP", "valid_score",
              "validation_measured", "metrics", "lr", "elapsed_seconds"]
    return assert_public([_pick(row, fields) for row in rows or []])


def public_publication(receipt):
    result = _pick(receipt or {}, [
        "repo", "revision", "commit", "version_url", "model_url", "config_url", "model_sha256",
        "config_sha256", "training_checkpoint_sha256", "readme_url", "readme_commit", "readme_sha256",
        "access",
    ])
    if (receipt or {}).get("predictions"):
        result["predictions"] = _pick(receipt["predictions"], [
            "repo", "revision", "commit", "url", "path", "sha256", "samples", "events", "postprocessing", "format",
        ])
    return assert_public(result)


def public_run(record):
    """Project a private workflow row into a stable release catalog entry."""
    if record.get("status") != "completed":
        raise ValueError("Only completed releases belong in the public catalog")
    result = _pick(record, ["key", "method", "task", "experiment", "seed", "dataset", "config",
                            "recipe_scope", "paper_table", "registered_seeds", "historical", "results_sha256"])
    result.setdefault("task", "localization")
    result["status"] = "completed"
    result["results"] = public_result(record.get("results", {}))
    result["huggingface"] = public_publication(record.get("huggingface", {}))
    if record.get("recipe"):
        result["recipe"] = public_recipe(record["recipe"])
    if record.get("identity"):
        result["identity"] = public_identity(record["identity"])
    result["entry"] = _pick(record.get("entry", {}), [
        "id", "dataset", "phase", "group", "paper_table", "recipe_scope", "pooling", "feature", "changes", "paper_target_loose",
    ])
    for key in ["history_epochs", "evidence"]:
        if record.get(key) is not None:
            result[key] = deepcopy(record[key])
    return assert_public(result)


def protocol_description(record):
    """Describe recorded units instead of assuming every RGB model uses frames."""
    metrics = record.get("metrics", record.get("results", {}).get("metrics", {})) or {}
    def contains(item, key):
        return isinstance(item, dict) and (key in item or any(contains(v, key) for v in item.values()))
    if contains(metrics, "loose") or contains(metrics, "tight"):
        return "SoccerNet action spotting: tight/loose average-mAP with tolerances in seconds. Input clocks and feature/RGB representations follow the recorded recipe."
    if contains(metrics, "ball"):
        return "Ball action spotting: the recorded BAS event-matching protocol in seconds. Standard held-out test and private challenge scores remain separate."
    return "Precise event spotting: event AP with native-frame tolerances. Each postprocessor is reported separately; the config records checkpoint selection and inference settings."


def write_public_training(output, destination):
    """Export structured logs without modifying the original run evidence."""
    output, destination = Path(output), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    transforms = {"first_epoch.json": public_baseline, "results.json": public_result,
                  "experiment.json": public_experiment, "recipe.json": public_recipe,
                  "history.json": public_history, "loss.json": public_history}
    written = []
    for name, transform in transforms.items():
        source = output / name
        if source.is_file():
            value = transform(json.loads(source.read_text()))
            (destination / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
            written.append(name)
    return written
