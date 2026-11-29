"""Numerical E2E-Spot checks against an independent pinned author checkout.

These are bounded implementation checks, not paper benchmark measurements or
proof of identical full training. Full runs retain their own first-epoch logs.
"""

import argparse
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.slurm.experiment_io import config_document, digest, read_json, write_json

REFERENCE_COMMIT = "edec4201471beed631bed374bd0b95fcdc8a2f4f"


def reference_revision(root):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REFERENCE_COMMIT:
        raise ValueError("E2E parity requires the pinned author commit")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD"], check=True)
    return revision


def dataset_alignment(entry, data_root, reference_root):
    """Compare every prepared logical clip/event with the author's annotations."""
    from tools.reproduction.paper_queue import identity_and_data
    from tools.slurm.queue_experiments import shared_workspace
    from opensportslib.core.utils.load_annotations import annotationstoe2eformat, expand_localization_intervals

    document = config_document(ROOT / entry["canonical_config"])
    if document["DATA"]["inputs"]["video"]["sampling"]["extract_fps"] > 0:
        raise ValueError("This verifier currently admits precise native-frame recipes only")
    source = Path(reference_root) / "data" / entry["dataset"]
    classes = [s.strip() for s in (source / "class.txt").read_text().splitlines() if s.strip()]
    if classes != document["DATA"]["common"]["classes"]:
        raise ValueError("Canonical class order differs from the author class file")
    splits = {}
    with shared_workspace(data_root) as workspace:
        identity, errors = identity_and_data(entry, ROOT, data_root=workspace)
        if errors:
            raise ValueError("; ".join(errors))
        for split, reference_split in [("train", "train"), ("valid", "val"), ("test", "test")]:
            spec = document["DATA"]["common"]["splits"][split]
            manifest, media = workspace / spec["annotation_path"], workspace / spec["source_path"]
            prepared = read_json(manifest)["data"]
            expected = {r["video"]: r for r in read_json(source / f"{reference_split}.json")}
            actual, _ = annotationstoe2eformat(str(manifest), str(media), 25, -1, False)
            logical = {r["path"]: r for r in actual}
            seen = set()
            events = 0
            for row in prepared:
                name = row.get("metadata", {}).get("video", row["id"])
                if name not in expected or name in seen:
                    raise ValueError(f"{split}: duplicate or unregistered author clip {name}")
                seen.add(name)
                segments = expand_localization_intervals(row)
                if len(segments) != 1:
                    raise ValueError("Paper clips require one logical interval per reference row")
                got, ref = logical[segments[0]["logical_path"]], expected[name]
                if got["num_frames"] != ref["num_frames"]:
                    raise ValueError(f"{split}/{name}: native frame count differs from author reference")
                key = lambda e: (int(e["frame"]), e["label"])
                if sorted(map(key, got["events"])) != sorted(map(key, ref["events"])):
                    raise ValueError(f"{split}/{name}: native event frames differ from author reference")
                events += len(got["events"])
            if seen != set(expected):
                raise ValueError(f"{split}: author split membership differs")
            splits[split] = {"videos": len(seen), "events": events,
                             "author_sha256": digest(source / f"{reference_split}.json")}
    return {"identity": identity, "splits": splits,
            "scope": "All split membership, decoded frame counts, native event indices and class ordering; source pixel identity is not asserted."}


def metric_parity(reference_root):
    from opensportslib.metrics.localization_metric import precise_event_metrics
    sys.path.insert(0, str(reference_root))
    scorer, evaluator = importlib.import_module("util.score"), importlib.import_module("util.eval")
    truth = [{"video": "clip", "events": [{"frame": 0, "label": "a"}, {"frame": 14, "label": "b"}]}]
    events = [{"frame": f, "label": label, "score": (f + 1) / 25} for f in range(20) for label in ["a", "b"]]
    pred = [{"video": "clip", "events": events}]
    actual_truth = [{"path": r["video"], "events": r["events"]} for r in truth]
    actual_pred = [{"video": "clip", "events": [{**e, "confidence": e["score"]} for e in events]}]
    actual = precise_event_metrics(actual_truth, actual_pred)
    for method, rows in [("none", pred), ("nms", evaluator.non_maximum_supression(pred, 1))]:
        expected, tolerances = scorer.compute_mAPs(truth, rows, tolerances=[1, 2, 4])
        assert expected == [actual[method]["tolerances"][str(t)]["mAP"] for t in tolerances]
    return {"native_AP_exact": True, "NMS_exact": True, "tolerances_frames": [1, 2, 4]}


def model_parity(document, reference_root, device):
    import numpy as np
    import torch
    import timm
    import torchvision
    from opensportslib.models.base.e2e import E2EModel
    from opensportslib.core.utils.checkpoint import localization_remap
    from opensportslib.core.utils.video_processing import _get_img_transforms, _get_deferred_rgb_transform

    sys.path.insert(0, str(reference_root))
    # Namespace aliases for timm's module move; tensor code stays pinned.
    if not hasattr(timm.models, "layers"):
        timm.models.layers = timm.layers
    if not hasattr(torchvision.ops.misc, "ConvNormActivation"):
        torchvision.ops.misc.ConvNormActivation = torchvision.ops.misc.Conv2dNormActivation
    reference = importlib.import_module("train_e2e")
    frames = importlib.import_module("dataset.frame")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    components = document["MODEL"]["components"]
    backbone, head = components["video_encoder"]["params"]["type"], components["task_head"]["params"]["type"]
    if head == "gru_star":
        raise ValueError("GRU* author implementation/settings are unconfirmed")
    sampling = document["DATA"]["inputs"]["video"]["sampling"]
    length, classes = sampling["clip_len"], len(document["DATA"]["common"]["classes"]) + 1
    original_create = timm.create_model
    def offline(*args, **kwargs):
        kwargs["pretrained"] = False
        return original_create(*args, **kwargs)
    def build_osl():
        return E2EModel.Impl(classes, SimpleNamespace(type=backbone), SimpleNamespace(type=head), length, "rgb").to(device)
    with patch("timm.create_model", offline):
        torch.manual_seed(7)
        original = reference.E2EModel.Impl(classes, backbone, head, length, "rgb").to(device)
        torch.manual_seed(9)
        osl = build_osl()
    initial = {localization_remap(k): v.clone() for k, v in original.state_dict().items()}
    osl.load_state_dict(initial, strict=True)
    torch.manual_seed(11)
    rgb = torch.randn(1, length, 3, 32, 32, device=device)
    labels = torch.randint(classes, (length,), device=device)
    weight = torch.tensor([1.] + [5.] * (classes - 1), device=device)
    results = []
    original_initial = {k: v.clone() for k, v in original.state_dict().items()}
    for amp in ([False, True] if device.startswith("cuda") else [False]):
        original.load_state_dict(original_initial); osl.load_state_dict(initial)
        original.eval(); osl.eval()
        with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], enabled=amp):
            expected, actual = original(rgb), osl(rgb)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        original.train(); osl.train(); original.zero_grad(); osl.zero_grad()
        def loss(model):
            torch.manual_seed(23)
            with torch.autocast(device_type=device.split(":")[0], enabled=amp):
                logits = model(rgb)
                if logits.ndim == 3:
                    logits = logits.unsqueeze(0)
                return sum(torch.nn.functional.cross_entropy(p.reshape(-1, classes), labels, weight=weight) for p in logits)
        expected_loss, actual_loss = loss(original), loss(osl)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        expected_loss.backward(); actual_loss.backward()
        parameters = dict(osl.named_parameters())
        for name, parameter in original.named_parameters():
            other = parameters[localization_remap(name)]
            if parameter.grad is None:
                assert other.grad is None
            else:
                torch.testing.assert_close(other.grad, parameter.grad, rtol=0, atol=0)
        results.append({"amp": amp, "logits_exact": True, "loss_exact": True, "gradients_exact": True})
    # Repeat a seeded optimizer update from the same initialization, then reload
    # a fresh model. This bounded check is not first-epoch/full-run equivalence.
    states, losses = [], []
    for _ in range(2):
        osl.load_state_dict(initial); osl.train(); osl.zero_grad()
        optimizer = torch.optim.AdamW(osl.parameters(), lr=.001)
        torch.manual_seed(37)
        value = osl(rgb)
        if value.ndim == 3:
            value = value.unsqueeze(0)
        loss = sum(torch.nn.functional.cross_entropy(p.reshape(-1, classes), labels, weight=weight) for p in value)
        loss.backward(); optimizer.step()
        losses.append(loss.item());states.append({k: v.detach().clone() for k, v in osl.state_dict().items()})
    assert losses[0] == losses[1]
    for name in states[0]:
        torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)
    with patch("timm.create_model", offline):
        fresh = build_osl()
    fresh.load_state_dict(states[1]);fresh.eval();osl.eval()
    with torch.no_grad():
        torch.testing.assert_close(fresh(rgb), osl(rgb), rtol=0, atol=0)
    # Check the original evaluation and training transforms on identical RGB
    # tensors. Decoded-source pixel equality is outside this check's scope.
    video = document["DATA"]["inputs"]["video"]
    crop = video["params"]["crop_dim"]
    ref_crop, ref_transform = frames._get_img_transforms(True, crop, "rgb", True)
    got_crop, got_transform = _get_img_transforms([.485,.456,.406], [.229,.224,.225], True, crop, "rgb", True)
    size = video["transform"]["resize"]
    torch.manual_seed(41)
    pixels = torch.rand(3, size["height"], size["width"])
    expected = ref_transform(ref_crop(pixels) if ref_crop else pixels)
    actual = got_transform(got_crop(pixels) if got_crop else pixels)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for factory in (frames._get_deferred_rgb_transform,
                    lambda: _get_deferred_rgb_transform([.485,.456,.406], [.229,.224,.225])):
        torch.manual_seed(43)
        transform = factory().to(device)
        torch.manual_seed(47)
        result = transform(torch.ones(2, 3, crop, crop, device=device) * .4)
        if factory is frames._get_deferred_rgb_transform:
            transformed = result
        else:
            torch.testing.assert_close(result, transformed, rtol=0, atol=0)
    return {"state_keys_mapped": True, "numerical": results, "preprocessing_fixture_exact": True,
            "repeatability": "exact seeded optimizer step and fresh state reload",
            "scope": f"Pinned author operators, {length} configured frames, 32px synthetic RGB; no author benchmark checkpoint or full-epoch equality claim.",
            "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else "CPU"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    report = {"reference_commit": reference_revision(args.reference_root), "checks": {}, "status": "failed"}
    try:
        document = config_document(args.config)
        report["metric"] = metric_parity(args.reference_root)
        report["checks"]["metric_parity"] = True
        report["model"] = model_parity(document, args.reference_root, args.device)
        report["checks"].update(model_parity=True, repeatability=True)
        report["status"] = "passed"
    except Exception as error:
        import traceback
        report.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
