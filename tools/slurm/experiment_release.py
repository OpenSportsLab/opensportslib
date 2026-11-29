"""Publish completed localization models and retain per-attempt training evidence.

Weights go through OpenSportsLib's model uploader. GitHub receives only the
explicit evidence allowlist, never checkpoints, predictions or dataset files.
"""

import copy
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote

from tools.reproduction.record_training import ARTIFACTS
from tools.slurm.experiment_io import ROOT, digest, locked, now, read_json, write_json
from tools.reproduction.public_evidence import (
    assert_public, public_recipe, public_run, write_public_training,
)


def version_for(job):
    """One version per experiment; commit URLs preserve publication history."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", job["experiment"])


def portable_config(document):
    document = public_recipe(document)
    document["SYSTEM"]["device"] = "cpu"
    document["SYSTEM"]["paths"] = {name: "outputs/localization" for name in ("save_dir", "work_dir", "log_dir")}
    for component in document["MODEL"].get("components", {}).values():
        params = component.get("params", {})
        if "pretrained" in params:
            params["pretrained"] = False
    for spec in document["DATA"]["common"]["splits"].values():
        spec.get("dataloader", {})["num_workers"] = 0
        if "results" in spec:
            spec["results"] = "outputs/localization/predictions.json"
    return document


def export_model(output, bundle):
    """Extract inference weights and verify them through the public task API."""
    import torch
    import yaml
    from opensportslib.apis import Config, LocalizationModel

    output, bundle = Path(output), Path(bundle)
    result = read_json(output / "results.json")
    if result.get("status") != "completed":
        raise ValueError("Only completed full training runs may publish weights")
    checkpoint = Path(result["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(output.resolve()) or digest(checkpoint) != result["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint is outside the run or its checksum changed")
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = checkpoint_state.get("model_state_dict", checkpoint_state.get("state_dict"))
    if not isinstance(weights, dict) or not weights or any(not isinstance(v, torch.Tensor) for v in weights.values()):
        raise ValueError("Checkpoint has no supported tensor model state")
    weights = {name: value.detach().cpu().contiguous() for name, value in weights.items()}
    bundle.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": weights}, bundle / "model.pth")
    config = portable_config(read_json(output / "recipe.json"))
    (bundle / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (bundle / "training-config.yaml").write_text(yaml.safe_dump(public_recipe(read_json(output / "recipe.json")), sort_keys=False))
    api = LocalizationModel(Config(config))
    api.load_weights(str(bundle / "model.pth"))
    loaded = api.model.state_dict()
    if set(loaded) != set(weights) or any(not torch.equal(loaded[k].cpu(), weights[k]) for k in weights):
        raise ValueError("Exported checkpoint did not reload identically through LocalizationModel")
    return {"model_sha256": digest(bundle / "model.pth"),
            "config_sha256": digest(bundle / "config.yaml"),
            "training_checkpoint_sha256": result["checkpoint_sha256"]}


def archive_evidence(output, destination, outcome):
    output, destination = Path(output), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        source = output / name
        if source.is_file():
            # Incomplete JSON snapshots cannot become regression baselines.
            value = read_json(source)
            write_json(destination / name, value)
    write_json(destination / "outcome.json", outcome)
    log_index = {}
    logs = {name: output / name for name in ("training.log", "recorder.log", "gpu.csv")}
    logs.update({name: Path(outcome[name]) for name in ("slurm_stdout", "slurm_stderr") if outcome.get(name)})
    for name, source in logs.items():
        if not source.is_file():
            continue
        chunks = []
        with source.open("rb") as handle:
            while data := handle.read(16 * 1024 * 1024):
                target = destination / f"{name}.{len(chunks):04d}.gz"
                with target.open("wb") as raw:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as archive:
                        archive.write(data)
                chunks.append({"path": target.name, "uncompressed_bytes": len(data), "sha256": digest(target)})
        log_index[name] = chunks
    write_json(destination / "logs.json", log_index)
    return log_index


def upload_bundle(bundle, repo, revision):
    """Use the library's uploader; return immutable URLs for the committed files."""
    from huggingface_hub import HfApi

    command = [
        sys.executable, str(ROOT / "tools/upload/upload_model_hf.py"), "folder",
        "--repo-id", repo, "--revision", revision, "--folder-path", str(bundle),
        "--commit-message", f"Publish localization experiment {revision}",
    ]
    for name in ("model.pth", "config.yaml", "training-config.yaml", "README.md",
                 "first_epoch.json", "history.json", "results.json", "experiment.json"):
        command += ["--allow-pattern", name]
    subprocess.run(command, check=True)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    commit = info.sha
    prefix = f"https://huggingface.co/{repo}/resolve/{commit}"
    from tools.slurm.model_cards import SCHEMA
    return {"repo": repo, "revision": revision, "commit": commit,
            "access": "restricted" if getattr(info, "private", False) else "public",
            "model_url": prefix + "/model.pth", "config_url": prefix + "/config.yaml",
            "version_url": f"https://huggingface.co/{repo}/tree/{quote(revision, safe='')}",
            "readme_sha256": digest(Path(bundle) / "README.md"), "readme_schema": SCHEMA,
            "readme_commit": commit, "readme_url": prefix + "/README.md"}


def sync_github(campaign, evidence, campaign_id):
    """Push evidence only, on a dedicated branch based on dev."""
    publication = campaign["publication"]
    github = publication["github"]
    if github.get("mode", "git") != "git":
        return {"status": "pending_chat_publication", "archive": str(evidence)}
    storage = Path(campaign["output_root"]) / ".publication"
    storage.mkdir(parents=True, exist_ok=True)
    checkout = storage / "github" / campaign_id
    checkout.parent.mkdir(parents=True, exist_ok=True)
    branch = github.get("branch", f"reproduction/localization-{campaign_id}")
    remote = f"https://github.com/{github['repository']}.git"

    def git(*args, **kwargs):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True, **kwargs).strip()

    with locked(storage / ".github.lock"):
        if not (checkout / ".git").is_dir():
            subprocess.run(["git", "clone", "--single-branch", "--branch", "dev", remote, str(checkout)], check=True)
            if git("ls-remote", "--heads", "origin", branch):
                git("fetch", "origin", branch)
                git("checkout", "-b", branch, "FETCH_HEAD")
            else:
                git("checkout", "-b", branch)
        else:
            if git("branch", "--show-current") != branch:
                raise ValueError("Evidence checkout belongs to another publication branch")
            if git("ls-remote", "--heads", "origin", branch):
                git("fetch", "origin", branch)
                git("rebase", "FETCH_HEAD")
        for key in ("user.name", "user.email"):
            value = subprocess.check_output(["git", "-C", str(ROOT), "config", "--get", key], text=True).strip()
            git("config", key, value)
        relative = Path("docs/reproducibility/runs") / campaign_id
        shutil.copytree(evidence, checkout / relative, dirs_exist_ok=True)
        git("add", "--", str(relative))
        if git("diff", "--cached", "--name-only"):
            git("commit", "-m", f"docs: record localization training evidence {campaign_id}")
        git("push", "origin", f"HEAD:refs/heads/{branch}")
        commit = git("rev-parse", "HEAD")
    return {"status": "published", "repository": github["repository"], "branch": branch,
            "commit": commit,
            "url": f"https://github.com/{github['repository']}/tree/{commit}/{relative.as_posix()}"}


def publish_campaign(manifest, session):
    """Archive every attempt; publish weights only after completed evaluation."""
    from tools.slurm.queue_experiments import attempt_directory

    campaign, session = manifest["campaign"], Path(session)
    publication = campaign.get("publication", {})
    if not publication.get("enabled"):
        return {}
    if (Path(campaign["output_root"]) / ".publication-hold").exists():
        return {"status": "held_for_review"}
    evidence = Path(campaign["output_root"]) / "evidence" / session.name
    evidence.mkdir(parents=True, exist_ok=True)
    public = evidence / "public"
    public.mkdir(parents=True, exist_ok=True)
    public_rows = []
    if publication.get("source"):
        write_json(evidence / "source.json", publication["source"])
    target_files = {"tdeed": "reproduction/tdeed/targets.json",
                    "e2espot": "reproduction/e2espot/targets.json",
                    "netvlad": "reproduction/feature-pooling/targets.json",
                    "netvladpp": "reproduction/feature-pooling/targets.json"}
    rows, failures = [], {}
    for index, job in enumerate(manifest["jobs"]):
        outcome = read_json(session / "outcomes" / f"{index}.json", {"status": "incomplete"})
        readiness = read_json(session / "readiness.json", {})
        if not job.get("attempt") and readiness.get("ready") is False:
            outcome = {"status": "blocked", "failures": readiness.get("failures", {})}
        output = attempt_directory(campaign, job) if job.get("attempt") else None
        relative = Path(job["algorithm"]) / job["experiment"] / f"seed-{job['seed']}"
        row = {"key": job["key"], "method": job["algorithm"], "experiment": job["experiment"],
               "seed": job["seed"], "datasets": job["datasets"], "status": outcome["status"],
               "evidence_path": str(relative), "published_utc": now(),
               "paper_reproduced": False, "first_epoch_equality_proves_full_run": False}
        if job["algorithm"] in target_files:
            target = ROOT / target_files[job["algorithm"]]
            if target.is_file():
                write_json(evidence / "paper-targets" / f"{job['algorithm']}.json", read_json(target))
                row["reported_performance_source"] = {
                    "path": target_files[job["algorithm"]], "sha256": digest(target),
                    "paper_table": job["entry"].get("paper_table"),
                    "recipe_scope": job["entry"].get("recipe_scope"),
                }
        try:
            if output is not None and output.is_dir():
                archive_evidence(output, evidence / relative, outcome)
                row["results"] = read_json(output / "results.json")
                row["comparison"] = read_json(output / "comparison.json")
                if outcome["status"] == "completed" and job.get("mode") == "train":
                    receipt = read_json(output / "publication.json", {})
                    if receipt.get("status") == "published" and receipt.get("training_checkpoint_sha256") != row["results"]["checkpoint_sha256"]:
                        raise ValueError("Published model receipt belongs to a different checkpoint")
                    if receipt.get("status") != "published":
                        bundle = output / "release"
                        export = export_model(output, bundle)
                        from tools.slurm.model_cards import version_card
                        (bundle / "README.md").write_text(version_card(manifest, job, output))
                        write_public_training(output, bundle)
                        receipt = {"status": "published", **export, **upload_bundle(
                            bundle, publication["repositories"][job["algorithm"]], version_for(job))}
                        write_json(output / "publication.json", receipt)
                    from tools.slurm.model_cards import sync_version_card
                    from tools.slurm.prediction_exports import publish_predictions
                    receipt = publish_predictions(job, output, receipt)
                    receipt = sync_version_card(manifest, job, output, receipt)
                    row["huggingface"] = receipt
                    scientific = {**row, "dataset": job["entry"].get("dataset"),
                                  "entry": job["entry"], "config": job.get("config"),
                                  "recipe": read_json(output / "recipe.json", {}),
                                  "identity": job.get("identity", {})}
                    write_public_training(output, public / relative)
                    release_root = Path(campaign["output_root"]) / "public/releases"
                    release_relative = relative / receipt["commit"]
                    written = write_public_training(output, release_root / "evidence" / release_relative)
                    public_record = public_run(scientific)
                    public_record["evidence"] = {name.removesuffix(".json"): str(Path("reproduction/releases/evidence") / release_relative / name) for name in written}
                    write_json(public / relative / "record.json", public_record)
                    public_rows.append(public_record)
                    from tools.reproduction.release_catalog import add_release, load_catalog
                    add_release(release_root / "index.json", public_record, initial=load_catalog())
                    shutil.copyfile(output / "release/README.md", evidence / relative / "model-README.md")
                    write_json(evidence / relative / "publication.json", receipt)
                elif outcome["status"] == "verification_passed" and job.get("baseline"):
                    row["huggingface"] = read_json(Path(job["baseline"]["path"]) / "publication.json")
        except Exception as error:
            row["publication_error"] = f"{type(error).__name__}: {error}"
            failures[job["key"]] = row["publication_error"]
        write_json(evidence / relative / "record.json", row)
        (evidence / relative / "README.md").write_text(
            f"# {job['key']}\n\nStatus: **{outcome['status']}**.\n\n"
            "See `record.json` for result/artifact identities, `first_epoch.json` for the regression baseline, "
            "and `logs.json` for lossless compressed console and Slurm logs.\n")
        rows.append(row)
    for job in manifest.get("blocked_jobs", []):
        rows.append({"key": job["key"], "method": job["algorithm"], "experiment": job["experiment"],
                     "seed": job["seed"], "status": "blocked", "reason": job["reason"],
                     "paper_reproduced": False})
    write_json(evidence / "index.json", {"campaign": session.name, "runs": rows, "failures": failures})
    write_json(public / "index.json", assert_public({"schema_version": 1, "runs": public_rows}))
    staged = None
    if public_rows:
        try:
            from tools.reproduction.release_catalog import stage_documentation
            staged, specs = stage_documentation(campaign)
            if publication.get("refresh_dataset_cards", False):
                from tools.slurm.dataset_cards import publish
                publish(specs, staged / "dataset-cards")
        except Exception as error:
            failures["documentation"] = f"{type(error).__name__}: {error}"
    try:
        github = sync_github(campaign, public, session.name)
        if staged:
            github["documentation_archive"] = str(staged)
    except Exception as error:
        github = {"status": "blocked", "error": f"{type(error).__name__}: {error}", "archive": str(evidence)}
    result = {"runs": rows, "failures": failures, "github": github, "archive": str(evidence)}
    write_json(session / "publication.json", result)
    return result
