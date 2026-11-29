"""Algorithm adapters for independent training and first-epoch regression checks."""

import copy
from glob import glob
import math
from pathlib import Path
import re
import shutil
import time

from tools.slurm.experiment_io import ROOT, config_document, digest, read_json, write_json


def historical_record(path, default=None):
    try:
        value = read_json(path, default)
        expected = list if isinstance(default, list) else dict
        return value if isinstance(value, expected) else default
    except (OSError, ValueError):
        # A truncated historical log is not a usable baseline.
        return default


def usable_metrics(metrics):
    return isinstance(metrics, dict) and all(
        isinstance(metrics.get(name), (int, float)) and not isinstance(metrics[name], bool)
        and math.isfinite(metrics[name]) for name in ("train_loss", "valid_loss")
    )


def verification_document(document):
    """Limit execution to one epoch without changing the original LR schedule."""
    document = copy.deepcopy(document)
    training = document["TRAIN"]
    original_epochs = training["epochs"]
    training["epochs"] = 1
    schedule = training.get("scheduler", {})
    # num_epochs is the existing scheduler horizon, distinct from the trainer's
    # execution limit. Canonical configs remain unchanged.
    if "warm_up_epochs" in schedule:
        schedule.setdefault("num_epochs", original_epochs)
    return document


def epoch_metrics(directory, document):
    """Prefer full-precision histories; legacy console precision is explicit."""
    directory = Path(directory)
    for name in ("history.json", "loss.json"):
        history = historical_record(directory / name, [])
        first = next((r for r in history if isinstance(r, dict) and r.get("epoch") == 0), None)
        if first is not None:
            train = first.get("train_loss", first.get("train"))
            valid = first.get("valid_loss", first.get("valid"))
            if train is None or valid is None:
                continue
            result = {"train_loss": train, "valid_loss": valid}
            if first.get("metrics") is not None:
                result["validation"] = first["metrics"]
            if (document["TRAIN"].get("execution", {}).get("criterion_valid") == "map"
                    and first.get("validation_measured")):
                result["validation"] = {"mAP": first["valid_mAP"]}
            return result, None
    for name in ("training.log", "console.log"):
        path = directory / name
        if path.is_file():
            match = re.search(
                r"\[Epoch 1/\d+\] Train loss: ([\d.eE+-]+) Valid loss: ([\d.eE+-]+)",
                path.read_text(errors="replace"),
            )
            if match:
                return {"train_loss": float(match[1]), "valid_loss": float(match[2])}, 5
    return None, None


def flatten(value, prefix=""):
    if isinstance(value, dict):
        return {k: v for name, child in value.items()
                for k, v in flatten(child, f"{prefix}/{name}" if prefix else name).items()}
    if isinstance(value, list):
        return {k: v for index, child in enumerate(value)
                for k, v in flatten(child, f"{prefix}/{index}").items()}
    return {prefix: value}


def compare_epoch(baseline, actual):
    expected = flatten(baseline["metrics"])
    observed = flatten(actual)
    differences = {}
    precision = baseline.get("precision")
    for name, value in expected.items():
        other = observed.get(name)
        numeric = isinstance(value, (int, float)) and isinstance(other, (int, float))
        finite = not numeric or (math.isfinite(value) and math.isfinite(other))
        equal = other == value
        if precision is not None and numeric and finite:
            equal = format(other, f".{precision}f") == format(value, f".{precision}f")
        if not finite or not equal:
            differences[name] = {"expected": value, "actual": other,
                                 "difference": other - value if numeric and finite else None}
    return {"status": "passed" if not differences else "mismatch",
            "baseline": baseline, "actual": actual, "differences": differences}


def find_baseline(job, roots, identity):
    """Only original training attempts can supply a historical reference."""
    document = config_document(ROOT / job["config"])
    candidates = []
    bases = [Path(path) for template in roots for path in glob(template.format(repo=ROOT, **job))]
    for base in bases:
        paths = [base, *base.glob("attempts/*")]
        for path in paths:
            record = historical_record(path / "first_epoch.json")
            if record:
                if (record.get("kind") == "train" and record.get("identity") == identity
                        and usable_metrics(record.get("metrics"))):
                    candidates.append((path.stat().st_mtime_ns, {**record, "path": str(path)}))
                continue
            metadata = historical_record(path / "experiment.json", {})
            if metadata.get("kind") == "verify":
                continue
            compatible = metadata.get("identity") == identity
            if not compatible:
                legacy = historical_record(path / "run.json", {})
                recipe = legacy.get("recipe", {})
                manifests = historical_record(path / "data-identity.json", {})
                compatible = (
                    recipe.get("seed") == job["seed"]
                    and all(recipe.get(k) == document[k] for k in ("MODEL", "DATA", "TRAIN"))
                    and manifests == identity["manifest_sha256"]
                )
                metadata = legacy
            if not compatible:
                continue
            metrics, precision = epoch_metrics(path, document)
            if usable_metrics(metrics):
                candidates.append((path.stat().st_mtime_ns, {
                    "kind": "train", "identity": identity, "metrics": metrics,
                    "precision": precision, "path": str(path),
                    "gpu": metadata.get("gpu", metadata.get("environment", {}).get("gpu")),
                }))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


class Localization:
    def summarize(self, completed):
        return {"note": "No verified paper-target mapping registered for these metrics"}

    def evaluate(self, api, checkpoint, predictions):
        return api.evaluate(predictions=predictions, use_wandb=False)

    def select_checkpoint(self, api, checkpoint):
        """Algorithms may need to reload a validation-selected training state."""

    def train(self, job, output):
        from opensportslib.apis import Config, LocalizationModel
        document = config_document(ROOT / job["config"])
        verify = job["mode"] == "verify"
        if verify:
            document = verification_document(document)
        document["SYSTEM"].setdefault("reproducibility", {}).update(use_seed=True, seed=job["seed"])
        document["SYSTEM"].setdefault("paths", {}).update(
            save_dir=str(output), work_dir=str(output), log_dir=str(output / "logs"))
        document["DATA"]["common"]["splits"]["test"]["results"] = str(output / "predictions.json")
        write_json(output / "recipe.json", document)
        api = LocalizationModel(Config(document))
        api.save_dir = str(output)
        started = time.monotonic()
        checkpoint = api.train(use_wandb=False)
        timings = {"training_seconds": time.monotonic() - started}
        write_json(output / "timings.json", timings)
        self.collect_history(api, checkpoint, output)
        return self.complete_training(api, job, output, document, checkpoint, timings)

    def collect_history(self, api, checkpoint, output):
        """Native trainers already write history at the attempt root."""

    def complete_training(self, api, job, output, document, checkpoint, timings):
        """Record the first epoch and evaluate a completed training checkpoint."""
        verify = job["mode"] == "verify"
        metrics, precision = epoch_metrics(output, document)
        if metrics is None:
            raise RuntimeError("Training did not retain a completed first epoch")
        # Capture this before inference or another epoch can overwrite model state.
        experiment = read_json(output / "experiment.json")
        original = experiment.get("completed_training", {}).get("experiment", experiment)
        first = {"kind": "verify" if verify else "train", "metrics": metrics,
                 "precision": precision, "identity": experiment["identity"],
                 "gpu": original["gpu"]}
        write_json(output / "first_epoch.json", first)
        if verify:
            comparison = compare_epoch(job["baseline"], metrics)
            comparison["verification_training"] = document["TRAIN"]
            comparison["gpu"] = experiment["gpu"]
            comparison["hardware_matches"] = job["baseline"].get("gpu") == experiment["gpu"]
            write_json(output / "comparison.json", comparison)
            if comparison["status"] != "passed":
                raise RuntimeError("First-epoch metrics differ; see comparison.json")
            return {"status": "verification_passed", "metrics": metrics}
        started = time.monotonic()
        self.select_checkpoint(api, checkpoint)
        predictions = api.infer(weights=checkpoint, use_wandb=False)
        api.save_predictions(str(output / "predictions.json"), predictions)
        scores = self.evaluate(api, checkpoint, predictions)
        timings["evaluation_seconds"] = time.monotonic() - started
        write_json(output / "timings.json", timings)
        if not scores:
            raise RuntimeError("Evaluation returned no metrics")
        result = {"status": "completed", "seed": job["seed"], "metrics": scores,
                  "checkpoint": str(Path(checkpoint).resolve()),
                  "checkpoint_sha256": digest(checkpoint), "paper_reproduced": False,
                  "scope": job["entry"].get("recipe_scope"),
                  "identity": experiment["identity"]}
        write_json(output / "results.json", result)
        return result


class TDEED(Localization):
    def summarize(self, completed):
        from tools.reproduction.tdeed import aggregate
        entries = list({j["experiment"]: {**j["entry"], "seeds": j["entry"].get(
            "registered_seeds", j["entry"]["seeds"])} for j, _ in completed}.values())
        rows = aggregate({"runs": [
            {"experiment": j["experiment"], "seed": j["seed"], "status": "completed",
             "results": r["results"]} for j, r in completed
        ]}, entries)
        for row in rows:
            row["comparison_protocol_matches"] = row["required_seeds_complete"] and row["paper_recipe_exact"]
            if not row["comparison_protocol_matches"]:
                for comparison in row["comparison"].values():
                    comparison.update(gap_percentage_points=None, matches_reported_rounding=None)
        return rows

    def evaluate(self, api, checkpoint, predictions):
        return api.evaluate(weights=checkpoint, use_wandb=False)

    def preflight(self, job, campaign, workspace):
        from tools.reproduction.tdeed import preflight
        from tools.slurm.experiment_data import reference_root
        return preflight(config_document(ROOT / job["config"]),
                         reference_root(campaign), verify_hashes=False)


class E2ESpot(Localization):
    def preflight(self, job, campaign, workspace):
        from tools.reproduction.paper_queue import readiness
        return readiness(
            job["entry"], {"verification": campaign["algorithms"][job["algorithm"]]["verification"]},
            data_root=workspace,
        )

    def prepare_verification(self, job, campaign, workspace):
        """Audit data on the CPU allocation before requesting a bounded GPU check."""
        import hashlib
        import json
        import subprocess
        from tools.reproduction.paper_queue import identity_and_data
        from tools.reproduction.check_e2espot_parity import dataset_alignment, reference_revision, REFERENCE_COMMIT
        from tools.slurm.experiment_io import locked

        entry = job["entry"]
        identity, errors = identity_and_data(entry, data_root=workspace)
        if errors:
            return None
        if entry.get("recipe_scope") == "paper-reconstructed-head":
            raise ValueError("GRU* author settings remain unconfirmed")
        if config_document(ROOT / job["config"])["DATA"]["common"]["splits"]["test"].get("metric") != "precise":
            raise ValueError("Separate coarse/BAS protocol verification is required")
        spec = campaign["algorithms"][job["algorithm"]]
        receipt = Path(spec["verification"])
        previous = read_json(receipt, {}).get("experiments", {}).get(entry["id"], {})
        if previous.get("status") == "failed" and all(previous.get(k) == v for k, v in identity.items()):
            raise ValueError("Implementation verification failed for this identity; inspect its private report")
        reference = Path(campaign["data_root"]) / "spotting-cleanup/references" / ("E2E-Spot-" + REFERENCE_COMMIT[:7])
        with locked(reference.parent / ".e2e-reference.lock"):
            if not (reference / ".git").is_dir():
                subprocess.run(["git", "clone", "--no-checkout", "https://github.com/jhong93/spot.git", str(reference)], check=True)
                subprocess.run(["git", "-C", str(reference), "checkout", "--detach", REFERENCE_COMMIT], check=True)
            reference_revision(reference)
        key = hashlib.sha256(json.dumps({"manifests": identity["manifest_sha256"],
                                        "code": identity["implementation_sha256"], "reference": REFERENCE_COMMIT}, sort_keys=True).encode()).hexdigest()
        alignment_path = receipt.parent / "alignment" / (key + ".json")
        with locked(alignment_path.with_suffix(".lock")):
            alignment = read_json(alignment_path)
            if alignment is None:
                alignment = dataset_alignment(entry, Path(campaign["data_root"]), reference)
                write_json(alignment_path, alignment)
        return {"identity": identity, "alignment": alignment, "reference": str(reference), "receipt": str(receipt)}

    def verify_implementation(self, job, request, output):
        import os
        import subprocess
        import sys
        import tempfile
        from tools.slurm.experiment_io import locked
        output = Path(output)
        report_path = output / (job["experiment"] + ".json")
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="osl-implementation-", dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as temporary:
            local = Path(temporary)
            if shutil.disk_usage(local).free < 10_000_000_000:
                raise RuntimeError("Insufficient node-local space for the independent reference")
            shutil.copytree(request["reference"], local / "reference")
            command = [sys.executable, str(ROOT / "tools/reproduction/check_e2espot_parity.py"),
                       "--reference-root", str(local / "reference"), "--config", str(ROOT / job["config"]),
                       "--output", str(report_path)]
            completed = subprocess.run(command, env={**os.environ, "HF_HUB_OFFLINE": "1", "OSL_PRETRAINED_WEIGHTS": "0", "WANDB_MODE": "disabled"})
        report = read_json(report_path, {})
        passed = completed.returncode == 0 and report.get("status") == "passed"
        record = {**request["identity"], "status": "passed" if passed else "failed",
                  "checks": {**report.get("checks", {}), "dataset_alignment": True},
                  "scope": report.get("model", {}).get("scope"), "evidence": str(report_path)}
        receipt = Path(request["receipt"])
        with locked(receipt.with_suffix(".lock")):
            records = read_json(receipt, {"experiments": {}})
            records["experiments"][job["experiment"]] = record
            write_json(receipt, records)
        return 0 if passed else 1


class FeaturePooling(Localization):
    """Use the shared localization API for pinned feature-based recipes."""

    def collect_history(self, api, checkpoint, output):
        # Lightning's work_dir includes the model family and run ID. Read the
        # exact checkpoint directory, never a recursive/ambiguous history glob.
        directory = Path(checkpoint).resolve().parent
        if not directory.is_relative_to(Path(output).resolve()):
            raise ValueError("Training history is outside the experiment attempt")
        history = read_json(directory / "history.json")
        if not isinstance(history, list):
            raise ValueError("Completed pooling training has no structured history")
        write_json(Path(output) / "history.json", history)

    def recover_training(self, job, output):
        """Evaluate an audited completed run without repeating its training."""
        from opensportslib.apis import Config, LocalizationModel

        record = job["completed_training"]
        source = Path(record["output"]).resolve()
        output = Path(output).resolve()
        if job["mode"] != "train" or source == output:
            raise ValueError("Completed training recovery requires a separate full-run attempt")
        original = read_json(source / "experiment.json", {})
        if original.get("kind") != "train" or original.get("identity") != job["identity"]:
            raise ValueError("Completed training identity does not match this experiment")
        for name in ("checkpoint", "history", "recipe"):
            path = Path(record[name]).resolve()
            if not path.is_relative_to(source) or digest(path) != record[name + "_sha256"]:
                raise ValueError(f"Completed training {name} path or checksum changed")
        document = read_json(record["recipe"])
        # Only output paths change; initialization, scheduling and data recipe
        # remain those of the completed training run.
        document["SYSTEM"].setdefault("paths", {}).update(
            save_dir=str(output), work_dir=str(output), log_dir=str(output / "logs"))
        document["DATA"]["common"]["splits"]["test"]["results"] = str(output / "predictions.json")
        history = read_json(record["history"])
        if not isinstance(history, list):
            raise ValueError("Completed training has no structured history")
        write_json(output / "history.json", history)
        metrics, _ = epoch_metrics(output, document)
        if not usable_metrics(metrics):
            raise ValueError("Completed training has no usable first epoch")
        write_json(output / "recipe.json", document)
        checkpoint = output / "recovered-training" / "best.ckpt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(record["checkpoint"], checkpoint)
        if digest(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError("Copied training checkpoint checksum changed")
        metadata = read_json(output / "experiment.json")
        metadata["completed_training"] = {**record, "experiment": original}
        write_json(output / "experiment.json", metadata)
        timings = read_json(source / "timings.json", {})
        timings["training_reused"] = True
        api = LocalizationModel(Config(document))
        api.save_dir = str(output)
        return self.complete_training(api, job, output, document, checkpoint, timings)

    def select_checkpoint(self, api, checkpoint):
        api.load_weights(weights=checkpoint)

    def evaluate(self, api, checkpoint, predictions):
        from opensportslib.core.config.accessors import get_split_cfg
        from opensportslib.core.trainer.localization_trainer import build_evaluator
        split = copy.deepcopy(get_split_cfg(api.config, "test"))
        split.return_metrics = True
        evaluator = build_evaluator(api.config)
        scores = {}

        def plain(value):
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            if hasattr(value, "tolist"):
                return plain(value.tolist())
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value

        for metric in ("loose", "tight"):
            split.metric = metric
            value = evaluator.evaluate(split, json_gz_file=predictions)
            scores[metric] = plain(value)
            if not isinstance(scores[metric].get("a_mAP"), (int, float)):
                raise ValueError(f"Undefined overall {metric} feature-spotting mAP")
        truth = read_json(split.annotation_path)
        visibility_available = all("visibility" in event for row in truth["data"] for event in row.get("events", []))
        if not visibility_available:
            for value in scores.values():
                for key in ("a_mAP_visible", "a_mAP_per_class_visible", "a_mAP_unshown", "a_mAP_per_class_unshown"):
                    value[key] = None
        scores["scale"] = "0..1"
        scores["visibility_available"] = visibility_available
        return scores

    def preflight(self, job, campaign, workspace):
        from tools.slurm.experiment_io import master_path, split_specs
        document = config_document(ROOT / job["config"])
        errors = []
        for name in job["datasets"]:
            spec = campaign["datasets"][name]
            sampling = document["DATA"]["inputs"]["video"]["sampling"]
            encoder = document["MODEL"]["components"]["video_encoder"]["params"]
            if sampling["framerate"] != spec["framerate"] or encoder["feature_dim"] != spec["feature_dim"]:
                errors.append(f"Feature recipe dimension/sampling differs from {name}")
        for split in split_specs(document):
            path = master_path(campaign["data_root"], split["annotation_path"])
            data = read_json(path)
            if not data or not data.get("data"):
                errors.append(f"Missing/empty feature manifest: {path}")
            elif data["labels"]["action"]["labels"] != document["DATA"]["common"]["classes"]:
                errors.append(f"Feature class order differs: {path}")
        return {"ready": not errors, "errors": errors,
                "feature": job["entry"]["feature"], "scope": job["entry"]["recipe_scope"]}

    def summarize(self, completed):
        import statistics
        grouped = {}
        for job, outcome in completed:
            # The official evaluator returns fractions; reports use percentages.
            metrics = outcome["results"]["metrics"]
            loose = metrics.get("loose", {}).get("a_mAP")
            if loose is not None:
                grouped.setdefault(job["experiment"], []).append((job, 100 * float(loose)))
        rows = []
        for name, values in sorted(grouped.items()):
            entry = values[0][0]["entry"]
            target = entry.get("paper_target_loose")
            required = entry.get("registered_seeds", entry.get("seeds", list(range(5))))
            seed_protocol_matches = sorted(job["seed"] for job, _ in values) == sorted(required)
            mean = statistics.mean(value for _, value in values)
            rows.append({"experiment": name, "seeds": [job["seed"] for job, _ in values],
                         "loose_mean_percent": mean,
                         "loose_std_percent": statistics.stdev(value for _, value in values) if len(values) > 1 else None,
                         "paper_target_percent": target,
                         "comparison_protocol_matches": seed_protocol_matches and target is not None,
                         "gap_percentage_points": mean - target if target is not None and seed_protocol_matches else None})
        return {"metric": "SoccerNet-v2 test loose average-mAP (%)", "experiments": rows,
                "paper_reproduced": False}
