"""Dataset acquisition adapters. All network/decoding work runs in CPU allocations."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

from tools.slurm.experiment_io import (
    ROOT, digest, master_path, read_json, split_specs, write_json,
)

REFERENCE_COMMIT = "d953b4de8a2ad941c565e1683c5b07255cbe644e"


def reference_root(context):
    return Path(context["data_root"]) / "spotting-cleanup/references/T-DEED-d953b4d/data"


def pinned_source(source, receipt):
    """Resolve moving dataset branches once and retain the actual downloaded commit."""
    from huggingface_hub import HfApi
    previous = read_json(receipt, {})
    if previous.get("requested") == source:
        return previous["commit"]
    commit = HfApi().dataset_info(source["repo"], revision=source["revision"]).sha
    write_json(receipt, {"requested": source, "commit": commit})
    return commit


class References:
    def prepare(self, spec, context):
        root = reference_root(context)
        for name, expected in read_json(ROOT / "reproduction/tdeed/reference-files.sha256.json").items():
            path = root / name
            if path.is_file() and digest(path) == expected:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/arturxe2/T-DEED/{REFERENCE_COMMIT}/data/{name}"
            with urlopen(url, timeout=120) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Pinned reference checksum mismatch: {name}")
            temporary = path.with_suffix(".download")
            temporary.write_bytes(content)
            temporary.replace(path)

    def validate(self, spec, context):
        root = reference_root(context)
        files = {}
        for name, expected in read_json(ROOT / "reproduction/tdeed/reference-files.sha256.json").items():
            path = root / name
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Missing/different reference: {name}")
            files[name] = expected
        return {"files": files, "reference_commit": REFERENCE_COMMIT}


class Pretrained:
    def prepare(self, spec, context):
        from huggingface_hub import snapshot_download
        cache = Path(context["data_root"]) / "cache/huggingface/hub"
        for model in read_json(ROOT / "reproduction/tdeed/pretrained.json").values():
            snapshot_download(
                model["repo"], revision=model["revision"], cache_dir=cache,
                allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
            )
            # timm's unqualified E2E RegNet names request main; bind that cache ref
            # to the same immutable initialization used by the T-DEED recipes.
            refs = cache / ("models--" + model["repo"].replace("/", "--")) / "refs"
            refs.mkdir(parents=True, exist_ok=True)
            (refs / "main").write_text(model["revision"])

    def validate(self, spec, context):
        cache = Path(context["data_root"]) / "cache/huggingface/hub"
        files = {}
        for model in read_json(ROOT / "reproduction/tdeed/pretrained.json").values():
            directory = cache / ("models--" + model["repo"].replace("/", "--"))
            snapshot = directory / "snapshots" / model["revision"]
            if not (snapshot / "config.json").is_file() or not any(
                (snapshot / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
            ):
                raise FileNotFoundError(f"Missing pinned pretrained weights: {model['repo']}")
            if not (directory / "refs/main").is_file() or (
                directory / "refs/main").read_text().strip() != model["revision"]:
                raise ValueError(f"E2E initialization is not pinned: {model['repo']}")
            for path in snapshot.iterdir():
                if path.is_file():
                    files[str(path.relative_to(cache))] = digest(path)
        return {"files": files}


def materialize_release(source, destination, manifests):
    """Reuse the OSL Parquet converter; preserve the published sample payload."""
    for output_name, split in manifests.items():
        candidates = [source / output_name, source / split / output_name,
                      source / split / f"{split}.json"]
        manifest = next((p for p in candidates if p.is_file()), None)
        if manifest is None:
            directory = source / split
            if not (directory / "metadata.parquet").is_file():
                raise FileNotFoundError(f"No {output_name} or {split}/metadata.parquet in {source}")
            from opensportslib.tools import convert_parquet_to_json
            manifest = source / output_name
            convert_parquet_to_json(
                dataset_dir=str(directory), output_json_path=str(manifest),
                extract_media=True, output_media_root=str(source),
            )
        document = read_json(manifest)
        if not document.get("data"):
            raise ValueError(f"Empty OSL manifest: {manifest}")
        for row in document["data"]:
            for item in row["inputs"]:
                if item.get("type") not in {"video", "features"}:
                    continue
                relative = Path(item["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Nonportable release path: {relative}")
                src, dst = source / relative, destination / relative
                if not src.is_file() and (source / split / "metadata.parquet").is_file():
                    # A generated JSON can survive an interrupted extraction or
                    # cleanup. Reuse cached shards to restore missing inputs;
                    # the converter leaves existing media untouched.
                    from opensportslib.tools import convert_parquet_to_json
                    convert_parquet_to_json(
                        dataset_dir=str(source / split), output_json_path=str(manifest),
                        extract_media=True, output_media_root=str(source),
                    )
                if not src.is_file():
                    raise FileNotFoundError(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.is_file() or digest(src) != digest(dst):
                    temporary = dst.with_name(dst.name + ".download")
                    temporary.unlink(missing_ok=True)
                    try:
                        # Acquisition and prepared media are immutable. Share
                        # their storage when both live on the same filesystem.
                        os.link(src, temporary)
                    except OSError:
                        shutil.copyfile(src, temporary)
                    temporary.replace(dst)
        write_json(destination / output_name, document)


class HubDataset:
    def prepare(self, spec, context):
        from huggingface_hub import snapshot_download
        cache = Path(context["data_root"]) / ".acquisition" / context["dataset"]
        cache.mkdir(parents=True, exist_ok=True)
        commit = pinned_source(spec["source"], cache / "revision.json")
        source = cache / commit
        snapshot_download(
            spec["source"]["repo"], repo_type="dataset", revision=commit,
            local_dir=source, allow_patterns=spec.get("allow_patterns"),
            ignore_patterns=spec.get("ignore_patterns", ["raw/**", "*.zip"]),
            max_workers=4,
        )
        destination = master_path(context["data_root"], spec["path"])
        destination.mkdir(parents=True, exist_ok=True)
        materialize_release(source, destination, spec["manifests"])

    def validate(self, spec, context):
        return validate_media(spec, context)


class SoccerDataset:
    """Read JSON annotations and media from the same official pinned versions."""

    def prepare(self, spec, context):
        from opensportslib.tools.hf_transfer import download_dataset_split_from_hf
        from tools.reproduction.prepare_tdeed_soccer import normalize
        cache = Path(context["data_root"]) / ".acquisition" / context["dataset"]
        roots = []
        for revision in spec["annotation_revisions"]:
            source = {"repo": spec["annotation_repo"], "revision": revision}
            commit = pinned_source(source, cache / f"{revision}.json")
            directory = cache / commit
            directory.mkdir(parents=True, exist_ok=True)
            for split in ("train", "valid", "test"):
                result = download_dataset_split_from_hf(
                    source["repo"], commit, split, str(directory),
                    download_format="json", annotations_only=True,
                )
                write_json(directory / f"{split}.json", read_json(result["json_path"]))
            roots.append(directory)
        output = master_path(context["data_root"], spec["path"])
        normalize(roots[0], reference_root(context) / "soccernet", output,
                  output / "official" / spec["media_branch"], "soccernet",
                  roots[1] if len(roots) > 1 else None,
                  frame_rate_policy=spec.get("frame_rate_policy", "reference"))
        subprocess.run([
            sys.executable, str(ROOT / "tools/reproduction/prepare_tdeed_soccer.py"),
            "--dataset", "soccernet", "--existing-manifests", "--output", str(output),
            "--media-root", str(output / "official" / spec["media_branch"]),
            "--download-media", "--reserve-gb", str(spec.get("reserve_gb", 100)),
        ], check=True)

    def validate(self, spec, context):
        return validate_media(spec, context)


class FineGymSources(HubDataset):
    """Build benchmark clips from the completed clean source-video download.

    The released frame/FPS/geometry checks remain authoritative. Incompatible
    source encodings are recorded as blockers rather than silently resampled.
    """

    def prepare(self, spec, context):
        from tools.convert.prepare_finegym_spotting import prepare_source, finalize

        source = master_path(context["data_root"], spec["source_path"])
        output = master_path(context["data_root"], spec["path"])
        reference = reference_root(context) / "finegym"
        videos = {}
        for split in ("train", "valid", "test"):
            path = source / f"annotations-localization-{split}.json"
            for row in read_json(path)["data"]:
                videos[row["metadata"]["video"]] = row
        expected = {row["video"].split("_E_")[0]
                    for split in ("train", "val", "test")
                    for row in read_json(reference / f"{split}.json")}
        missing = sorted(expected - videos.keys())
        missing += [name for name in sorted(expected & videos.keys())
                    if not (source / videos[name]["inputs"][0]["path"]).is_file()]
        if missing:
            raise FileNotFoundError(f"FineGym source download is incomplete: {missing}")
        failures = {}
        complete = []
        for name in sorted(expected):
            row = videos[name]
            path = source / row["inputs"][0]["path"]
            try:
                if digest(path) != row["metadata"]["sha256"]:
                    raise ValueError("Source SHA-256 differs from the clean release")
                prepare_source(path, reference, output, REFERENCE_COMMIT, workers=6)
                complete.append(name)
            except ValueError as error:
                failures[name] = str(error)
            write_json(output / "reports/source-preparation.json", {
                "source": spec["source"], "completed": len(complete), "expected": len(expected),
                "failures": failures, "last_source": name,
            })
        if failures:
            raise ValueError(f"{len(failures)} FineGym sources cannot reproduce the released frame geometry; "
                             f"see {output / 'reports/source-preparation.json'}")
        finalize(reference, output, REFERENCE_COMMIT)


def repair_commands(spec, context):
    values = {"python": sys.executable, "repo": str(ROOT),
              "data": context["data_root"], "references": str(reference_root(context))}
    for command in spec.get("repair_commands", []):
        subprocess.run([part.format_map(values) for part in command], check=True, cwd=ROOT)


def validate_media(spec, context):
    """Decode unique videos and optionally reconcile whole-video frame windows.

    ``available`` retains the reference cap for longer videos and records the
    decoded length for shorter ones. Reference annotations and media stay intact.
    """
    import cv2
    root = Path(context["data_root"])
    prefix = Path(spec["path"])
    policy = spec.get("frame_count_policy", "reference")
    if policy not in {"reference", "available"}:
        raise ValueError(f"Unknown frame_count_policy: {policy}")
    assets, manifests, frame_counts = {}, {}, {}
    for document in context["documents"]:
        for split in split_specs(document):
            logical = Path(split["annotation_path"])
            if not logical.is_relative_to(prefix):
                continue
            manifest = master_path(root, logical)
            payload = read_json(manifest)
            changed = False
            for row in payload["data"]:
                meta = row.setdefault("metadata", {})
                for item in row["inputs"]:
                    if item.get("type") != "video":
                        continue
                    if spec.get("frame_rate_policy") == "source":
                        if (meta.get("frame_rate_policy") != "source"
                                or meta.get("media_revision") not in spec["annotation_revisions"]
                                or not item["path"].startswith(f"official/{spec['media_branch']}/")):
                            raise ValueError(f"Media does not match the requested source-only policy: {manifest}")
                    logical_media = Path(split["source_path"]) / item["path"]
                    path = master_path(root, logical_media)
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError(f"External dataset file: {path}")
                    cached = assets.get(str(logical_media))
                    sha = cached["sha256"] if cached else digest(path)
                    if meta.get("sha256") and meta["sha256"] != sha:
                        raise ValueError(f"Media SHA-256 mismatch: {path}")
                    receipt = root / ".validation" / f"{sha}.json"
                    info = read_json(receipt)
                    if info is None:
                        capture = cv2.VideoCapture(str(path))
                        try:
                            fps = capture.get(cv2.CAP_PROP_FPS)
                            count, width, height = 0, 0, 0
                            while True:
                                ok, frame = capture.read()
                                if not ok:
                                    break
                                height, width = frame.shape[:2]
                                count += 1
                        finally:
                            capture.release()
                        if count == 0 or fps <= 0:
                            raise ValueError(f"Undecodable video: {path}")
                        info = {"frames": count, "fps": fps, "width": width, "height": height}
                        write_json(receipt, info)
                    expected = meta.get("num_frames")
                    start = int(meta.get("source_start_frame", 0))
                    if meta.get("frame_rate_policy") == "source":
                        # Hub manifests can report average FPS while OpenCV's
                        # frame-indexed readers use the decoder-reported rate.
                        # Retain both values and reconcile labels/windows without
                        # transcoding or substituting the source file.
                        values = {
                            "source_manifest_fps": meta.get("source_manifest_fps", item.get("fps")),
                            "fps_raw": info["fps"], "decoder_fps": info["fps"],
                            "reference_num_frames": round(
                                meta["benchmark_num_frames"] * info["fps"] / meta["benchmark_fps"]),
                        }
                        changed |= any(meta.get(key) != value for key, value in values.items())
                        meta.update(values)
                        changed |= item.get("fps") != info["fps"]
                        item["fps"] = info["fps"]
                        for event in row.get("events", []):
                            frames = {
                                "frame": int(int(event["position_ms"]) / 1000 * info["fps"]),
                                "benchmark_frame": int(int(event["position_ms"]) / 1000 * meta["benchmark_fps"]),
                            }
                            changed |= any(event.get(key) != value for key, value in frames.items())
                            event.update(frames)
                            if "reference_frame" in event:
                                event.pop("reference_frame")
                                changed = True
                    if policy == "available":
                        reference = meta.get("reference_num_frames", expected)
                        if (not isinstance(reference, int) or reference <= 0
                                or start or meta.get("intervals")
                                or sum(i.get("type") == "video" for i in row["inputs"]) != 1):
                            raise ValueError("Available frame counts require one whole video and a positive reference count")
                        expected = min(reference, info["frames"])
                        values = {"num_frames": expected, "reference_num_frames": reference,
                                  "decoded_num_frames": info["frames"],
                                  "frame_count_policy": policy, "sha256": sha}
                        changed |= any(meta.get(key) != value for key, value in values.items())
                        meta.update(values)
                        frame_counts[str(logical_media)] = {
                            "reference": reference, "decoded": info["frames"],
                            "effective": expected, "difference": expected - reference,
                        }
                    if expected and info["frames"] < start + expected:
                        raise ValueError(f"Short media: {path}: {info['frames']} < {start + expected}")
                    if expected and spec.get("exact_frames") and not meta.get("intervals") and info["frames"] != expected:
                        raise ValueError(f"Frame count differs: {path}")
                    fps = meta.get("fps_raw", item.get("fps"))
                    if fps and fps > 0 and abs(info["fps"] - fps) > 0.01:
                        raise ValueError(f"Source FPS differs: {path}")
                    if info["width"] < spec.get("min_width", 1) or info["height"] < spec.get("min_height", 1):
                        raise ValueError(f"Media below required resolution: {path}: {info['width']}x{info['height']}")
                    if spec.get("required_dimensions") and [info["width"], info["height"]] != spec["required_dimensions"]:
                        raise ValueError(f"Media dimensions differ from source release: {path}")
                    assets[str(logical_media)] = {"sha256": sha, "bytes": path.stat().st_size, **info}
            if changed:
                write_json(manifest, payload)
            manifests[str(logical)] = digest(manifest)
    if not manifests:
        raise ValueError(f"No required manifests registered below {prefix}")
    return {"manifest_sha256": manifests, "media": assets,
            "frame_count_policy": policy, "frame_counts": frame_counts}
