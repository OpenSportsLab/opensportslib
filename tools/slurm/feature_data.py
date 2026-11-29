"""Pinned feature releases for localization; acquisition runs in CPU jobs."""

from pathlib import Path

from tools.slurm.experiment_data import HubDataset, materialize_release, pinned_source
from tools.slurm.experiment_io import digest, master_path, read_json, split_specs, write_json


class Features(HubDataset):
    def prepare(self, spec, context):
        from huggingface_hub import hf_hub_download, snapshot_download

        cache = Path(context["data_root"]) / ".acquisition" / context["dataset"]
        commit = pinned_source(spec["source"], cache / "revision.json")
        source = cache / commit
        if not spec.get("legacy_prefix"):
            patterns = set(spec["manifests"])
            for name in spec["manifests"]:
                manifest = hf_hub_download(spec["source"]["repo"], name, repo_type="dataset",
                                           revision=commit, local_dir=source)
                for row in read_json(manifest)["data"]:
                    for item in row["inputs"]:
                        relative = Path(item["path"])
                        if relative.is_absolute() or ".." in relative.parts:
                            raise ValueError(f"Nonportable feature path: {relative}")
                        patterns.add(str(relative))
            snapshot_download(spec["source"]["repo"], repo_type="dataset", revision=commit,
                              local_dir=source, allow_patterns=sorted(patterns), max_workers=4)
            destination = master_path(context["data_root"], spec["path"])
            destination.mkdir(parents=True, exist_ok=True)
            return materialize_release(source, destination, spec["manifests"])
        snapshot_download(
            spec["source"]["repo"], repo_type="dataset", revision=commit,
            local_dir=source, allow_patterns=spec["allow_patterns"], max_workers=4,
        )
        for output_name, split in spec["manifests"].items():
            prefix = Path(spec["legacy_prefix"]) / split
            original = read_json(source / prefix / "annotations.json")
            labels = original["labels"]
            rows = []
            for video in original["videos"]:
                relative = Path(video["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Nonportable feature path: {relative}")
                events = []
                for event in video["annotations"]:
                    value = {**event, "head": "action", "position_ms": int(event["position"])}
                    value.pop("position", None)
                    events.append(value)
                rows.append({
                    "id": str(relative), "metadata": {"source_id": str(relative)},
                    "inputs": [{"type": "features", "name": spec["feature_name"],
                                "path": str(prefix / relative), "dim": spec["feature_dim"],
                                "hop_ms": 1000 / spec["framerate"]}],
                    "events": events,
                })
            write_json(source / output_name, {
                "version": "2.0", "task": "localization",
                "labels": {"action": {"type": "single_label", "labels": labels}},
                "metadata": {"source_repo": spec["source"]["repo"], "source_commit": commit,
                             "source_manifest": str(prefix / "annotations.json")},
                "data": rows,
            })
        destination = master_path(context["data_root"], spec["path"])
        destination.mkdir(parents=True, exist_ok=True)
        materialize_release(source, destination, spec["manifests"])

    def validate(self, spec, context):
        """Check numeric features, sampling, labels and full split membership."""
        import numpy as np

        root, prefix = Path(context["data_root"]), Path(spec["path"])
        assets, manifests, counts, identities = {}, {}, {}, {}
        checked = set()
        for document in context["documents"]:
            classes = document["DATA"]["common"]["classes"]
            for split in split_specs(document):
                logical = Path(split["annotation_path"])
                if not logical.is_relative_to(prefix) or str(logical) in checked:
                    continue
                checked.add(str(logical))
                manifest = master_path(root, logical)
                data = read_json(manifest)
                if data["labels"]["action"]["labels"] != classes:
                    raise ValueError(f"Feature class order differs: {manifest}")
                expected = spec.get("split_counts", {}).get(logical.stem)
                if not data.get("data") or (expected is not None and len(data["data"]) != expected):
                    raise ValueError(f"Incomplete feature split: {manifest}; expected {expected}")
                counts[logical.stem] = len(data["data"])
                for row in data["data"]:
                    identity = row.get("metadata", {}).get("source_id", row.get("id"))
                    if identity is None or identity in identities:
                        raise ValueError(f"Duplicate/missing feature sample identity: {identity}")
                    identities[identity] = str(logical)
                    inputs = row["inputs"]
                    if len(inputs) != 1 or inputs[0].get("type") != "features":
                        raise ValueError("Feature pooling requires one features input per half")
                    item = inputs[0]
                    if item.get("dim") != spec["feature_dim"] or item.get("hop_ms") != 1000 / spec["framerate"]:
                        raise ValueError(f"Feature dimension/sampling metadata differs: {identity}")
                    media = Path(split["source_path"]) / item["path"]
                    path = master_path(root, media)
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError(f"External feature file: {path}")
                    array = np.load(path, mmap_mode="r", allow_pickle=False)
                    if (array.ndim != 2 or array.shape[0] < 2 or array.shape[1] != spec["feature_dim"]
                            or array.dtype.kind != "f"):
                        raise ValueError(f"Invalid feature array: {path}: {array.shape}, {array.dtype}")
                    for start in range(0, len(array), 1024):
                        if not np.isfinite(array[start:start + 1024]).all():
                            raise ValueError(f"Nonfinite feature values: {path}")
                    for event in row.get("events", []):
                        position = event.get("position_ms")
                        if event.get("label") not in classes or not isinstance(position, (int, float)) or position < 0:
                            raise ValueError(f"Invalid feature annotation: {identity}")
                    assets[str(media)] = {"sha256": digest(path), "bytes": path.stat().st_size,
                                          "frames": len(array), "dim": array.shape[1],
                                          "framerate": spec["framerate"], "dtype": str(array.dtype)}
                manifests[str(logical)] = digest(manifest)
        if not manifests:
            raise ValueError(f"No feature manifests registered below {prefix}")
        return {"manifest_sha256": manifests, "features": assets, "split_counts": counts}
