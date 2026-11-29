#!/usr/bin/env python3
"""Build the registered E2E-Spot Table 3a-d recipes from pinned author configs.

The resulting YAMLs are ordinary standalone OSL configs. This command neither
trains nor certifies numerical parity. Use --check to detect stale generated
recipes, registry entries or provenance without writing anything.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CODE_COMMIT = "edec4201471beed631bed374bd0b95fcdc8a2f4f"
MODELS_COMMIT = "10d07a4fb01f2eb76785e15552e5648bf0793509"
PAPER = "https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf"
SUPPLEMENT = "https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033-supp.pdf"
CHECKS = ["model_parity", "dataset_alignment", "metric_parity", "repeatability"]
START = "<!-- osl-e2espot-recipes:start -->"
END = "<!-- osl-e2espot-recipes:end -->"
SUPPORTED_CHANGES = {"clip_len", "feature_arch", "temporal_arch", "crop_dim", "resize_height"}
VARIANTS = {
    **{f"length_{n}": {"clip_len": n} for n in (8, 16, 25, 50, 250, 500)},
    "no_gru": {"temporal_arch": ""},
    "tsm": {"feature_arch": "rny002_tsm"},
    "no_gsm": {"feature_arch": "rny002"},
    "no_gsm_no_gru": {"feature_arch": "rny002", "temporal_arch": ""},
    "resolution_112": {"crop_dim": 112, "resize_height": 112},
    **{f"head_{name}": {"temporal_arch": arch} for name, arch in (
        ("mstcn", "mstcn"), ("asformer", "asformer"),
        ("deeper_gru", "deeper_gru"), ("multiscale_gru", "gru_star"),
    )},
}
# Dagger flags in paper Table 3. Unmarked cells use raw predictions.
ALL = {"tennis", "fs_comp", "fs_perf", "finediving", "finegym"}
NMS = {
    "length_8": ALL, "length_16": ALL, "length_25": ALL,
    "length_50": ALL - {"finediving"},
    "length_250": ALL - {"tennis", "finediving"},
    "length_500": ALL - {"tennis", "finediving"},
    "no_gru": ALL - {"finediving"}, "tsm": ALL - {"tennis"},
    "no_gsm": ALL - {"finediving"}, "no_gsm_no_gru": ALL,
    "resolution_112": ALL,
    "head_mstcn": ALL - {"tennis", "finediving"},
    "head_asformer": ALL - {"tennis", "finediving"},
    "head_deeper_gru": ALL - {"tennis", "finediving"},
    "head_multiscale_gru": ALL - {"tennis", "finediving"},
}


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def build_recipe(entry, root=ROOT):
    """Translate published options; reject unknown changes and reference drift."""
    root = Path(root)
    dataset, changes = entry["dataset"], entry["changes"]
    if dataset not in ALL or set(changes) - SUPPORTED_CHANGES:
        raise ValueError(f"Unaudited dataset or option in {entry['id']}")
    suffix = entry["id"][len(dataset) + 1:]
    if suffix not in NMS:
        raise ValueError(f"No Table 3 postprocessing audit for {entry['id']}")
    if changes != VARIANTS[suffix]:
        raise ValueError(f"Changes disagree with paper Table 3 for {entry['id']}")
    reference_path = root / entry["source_config"]
    reference_hashes = json.loads((root / "reproduction/e2espot/reference-models.json").read_text())
    expected = next(r["sha256"] for r in reference_hashes["configs"]
                    if r["model"] + ".json" == reference_path.name)
    if sha256(reference_path.read_bytes()) != expected:
        raise ValueError(f"Pinned author config changed: {entry['source_config']}")
    author = json.loads(reference_path.read_text())
    options = {**author, **changes}
    base_path = root / f"opensportslib/configs/localization/e2espot/{dataset}_small_rgb.yaml"
    doc = deepcopy(yaml.safe_load(base_path.read_text()))
    video = doc["DATA"]["inputs"]["video"]
    video["sampling"].update(clip_len=options["clip_len"], epoch_num_frames=options["epoch_num_frames"])
    video["sampling"]["extract_fps"] = -1  # Existing sampler convention: retain every native frame.
    video["params"].update(crop_dim=options["crop_dim"], mixup=options["mixup"], dilate_len=options["dilate_len"])
    if "resize_height" in changes:
        resize = video["transform"]["resize"]
        resize["width"] = round(resize["width"] * changes["resize_height"] / resize["height"])
        resize["height"] = changes["resize_height"]
    splits = doc["DATA"]["common"]["splits"]
    for spec in splits.values():
        spec["metric"] = "precise"
    for split in ("train", "valid"):
        splits[split]["dataloader"]["batch_size"] = options["batch_size"]
    for split in ("valid_data_frames", "test"):
        splits[split]["dataloader"]["batch_size"] = 4  # train_e2e.INFERENCE_BATCH_SIZE
    splits["valid_data_frames"]["overlap_len"] = 0
    splits["test"].update(overlap_len=options["clip_len"] // 2,
                          nms_window=1 if dataset in NMS[suffix] else 0)
    components = doc["MODEL"]["components"]
    for name, value in [("video_encoder", options["feature_arch"]), ("task_head", options["temporal_arch"])]:
        components[name]["source"]["name"] = value
        components[name]["params"]["type"] = value
    reconstructed_head = options["temporal_arch"] == "gru_star"
    scope = "paper-reconstructed-head" if reconstructed_head else "paper-reconstructed-config"
    metadata = doc["MODEL"]["metadata"]
    metadata.update(experiment=entry["id"], recipe_scope=scope, paper_table=entry["paper_table"],
                    reference_config=entry["source_config"], ablation=deepcopy(changes))
    train = doc["TRAIN"]
    train.setdefault("selection", {})["postprocessing"] = "none"  # infer() saves raw high-recall events.
    train["epochs"] = options["num_epochs"]
    train["optimizer"]["lr"] = options["learning_rate"]
    train["scheduler"].update(num_epochs=options["num_epochs"], warm_up_epochs=options["warm_up_epochs"], acc_grad_iter=1)
    train["execution"].update(start_valid_epoch=options["start_val_epoch"], acc_grad_iter=1, multi_gpu=False)
    provenance = {
        "experiment": entry["id"], "paper_table": entry["paper_table"], "recipe_scope": scope,
        "base_config": str(base_path.relative_to(root)), "base_sha256": sha256(base_path.read_bytes()),
        "reference_config": entry["source_config"], "reference_sha256": expected,
        "changes": deepcopy(changes), "paper_postprocessing_delta1": "nms_1" if dataset in NMS[suffix] else "none",
        "verification_required": CHECKS,
        "unresolved": (["GRU* is absent from the pinned author code. Feature-width projections, "
                        "bidirectionality, hidden width and output dropout follow the released GRU conventions; "
                        "these choices are not all specified in supplement A.2."] if reconstructed_head else []),
    }
    return doc, provenance


def recipe_tables(matrix, targets):
    """Use the paper's study rows and dataset columns, with local YAML links."""
    entries = {e["id"]: e for e in matrix["experiments"] if e["phase"] == "ablations"}
    datasets = ["tennis", "fs_comp", "fs_perf", "finediving", "finegym"]
    studies = [
        ("Table 3a: Temporal context", [(f"length_{n}", f"{n} frames") for n in (8, 16, 25, 50, 250, 500)]),
        ("Table 3b: Temporal components", [("no_gru", "No GRU"), ("tsm", "TSM instead of GSM"),
                                          ("no_gsm", "No GSM"), ("no_gsm_no_gru", "No GSM or GRU")]),
        ("Table 3c: Spatial resolution", [("resolution_112", "112-pixel height/crop")]),
        ("Table 3d: Temporal heads", [("head_mstcn", "MS-TCN"), ("head_asformer", "ASFormer"),
                                    ("head_deeper_gru", "Three-layer GRU"), ("head_multiscale_gru", "GRU* (supplement reconstruction)")]),
    ]
    lines = [START, "### Ablations and additional experiments {#additional-experiments}", "",
             "All 74 registered RGB ablations now have standalone YAML recipes reconstructed from "
             "the pinned author configurations and paper Table 3a–d. They extend the existing E2E "
             "implementation and use its prepared-data adapters. Numerical parity, repeatability "
             "and data checks remain required before training.", "",
             "The numbers below are **paper mAP at ±1 frame (%)**, not OpenSportsLib measurements. "
             "† identifies the paper's ±1-frame NMS; unmarked cells use raw predictions. YAML links "
             "refer to recipes in this repository. FineDiving-500 is unreported and has no recipe.", "",
             "Five GRU* recipes use supplement A.2's scales 4/16 and an explicit reconstruction of "
             "unreleased dimensions/dropout choices. See the [recipe audit](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/README.md) "
             "and [per-experiment provenance](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/config-provenance.json).", ""]
    for heading, rows in studies:
        lines += [f"#### {heading}", "", "| Variant | Tennis | FS-Comp | FS-Perf | FineDiving | FineGym-Full |",
                  "|---|---:|---:|---:|---:|---:|"]
        for suffix, label in rows:
            cells = []
            for dataset in datasets:
                entry = entries.get(dataset + "_" + suffix)
                value = targets["Table3_delta1"][suffix].get(dataset)
                if entry is None or value is None:
                    cells.append("—")
                else:
                    dagger = "†" if dataset in NMS[suffix] else ""
                    cells.append(f"{value:.2f}{dagger} · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/{entry['canonical_config']})")
            lines.append(f"| {label} | {' | '.join(cells)} |")
        lines.append("")
    return "\n".join([*lines, END]) + "\n"


def generate(root=ROOT, *, check=False):
    root = Path(root)
    matrix_path = root / "reproduction/e2espot/matrix.json"
    matrix = json.loads(matrix_path.read_text())
    outputs, records = {}, []
    for entry in matrix["experiments"]:
        if entry["phase"] != "ablations":
            continue
        doc, provenance = build_recipe(entry, root)
        relative = f"opensportslib/configs/localization/e2espot/{entry['id']}.yaml"
        text = (f"# Generated by tools/reproduction/build_e2espot_configs.py; paper Table {entry['paper_table']}.\n"
                "# Recipe reconstruction; numerical parity and dataset verification are still required.\n"
                + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        outputs[root / relative] = text
        provenance.update(canonical_config=relative, config_sha256=sha256(text.encode()))
        records.append(provenance)
        entry.update(canonical_config=relative, status="configured-awaiting-verification",
                     recipe_scope=provenance["recipe_scope"])
    outputs[matrix_path] = json.dumps(matrix, indent=2, ensure_ascii=False) + "\n"
    audit = {
        "paper": PAPER, "supplement": SUPPLEMENT,
        "reference_code": {"repo": "https://github.com/jhong93/spot", "commit": CODE_COMMIT},
        "reference_models": {"repo": "https://github.com/jhong93/e2e-spot-models", "commit": MODELS_COMMIT},
        "scope": "Registered RGB Table 3a-d ablations; no numerical parity or paper reproduction claim.",
        "common_recipe": {"epoch_num_frames": 500000, "batch_size": 8, "learning_rate": 0.001,
                          "warm_up_epochs": 3, "optimizer": "AdamW with AMP (AdamWithScaler)",
                          "author_training_seed": "not established", "campaign_seed": 1},
        "notes": ["Full standalone YAMLs preserve the prepared-data adapters and class ordering from the existing main configs.",
                  "Precise spotting retains native frame indices (extract_fps=-1) and validates at frame tolerances 0/1/2/4.",
                  "OpenCV loader workers remain at the main configs' four; author train_e2e defaults to eight training workers.",
                  "Clip-length variants retain the 500,000-frame budget, so step counts vary; scheduler horizons remain full length.",
                  "FineDiving clip length 500 is unreported in Table 3 and remains absent.",
                  "Configs alone do not satisfy the existing model/data/metric/repeatability gates."],
        "recipes": records,
    }
    outputs[root / "reproduction/e2espot/config-provenance.json"] = json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
    doc_path = root / "docs/methods/e2espot/index.md"
    if doc_path.exists():
        existing = doc_path.read_text()
        block = recipe_tables(matrix, json.loads((root / "reproduction/e2espot/targets.json").read_text()))
        if START in existing and END in existing:
            begin, finish = existing.index(START), existing.index(END) + len(END)
            outputs[doc_path] = existing[:begin] + block.rstrip() + existing[finish:]
        elif "### Ablations and additional experiments" in existing:
            begin = existing.index("### Ablations and additional experiments")
            finish = existing.index("\n## Artifact availability", begin)
            outputs[doc_path] = existing[:begin] + block + existing[finish:]
        else:
            raise ValueError("E2E documentation has no recognized recipe section")
    changed = [str(p.relative_to(root)) for p, text in outputs.items() if not p.exists() or p.read_text() != text]
    if not check:
        changed_paths = set(changed)
        for path, text in outputs.items():
            if str(path.relative_to(root)) in changed_paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    return {"recipes": len(records), "changed": changed, "checked": check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate(check=args.check)
    print(json.dumps(result, indent=2))
    return 1 if args.check and result["changed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
