"""Version-specific model cards and a catalog for localization model repositories."""

import argparse
import copy
import json
import shlex
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.slurm.experiment_io import ROOT, digest, locked, read_json, write_json

SCHEMA = 2
START = "<!-- osl-model-versions:start -->"
END = "<!-- osl-model-versions:end -->"
NAMES = {"tdeed": "T-DEED", "e2espot": "E2E-Spot", "netvlad": "NetVLAD", "netvladpp": "NetVLAD++"}


def metric_rows(metrics):
    """Display percentages without changing the structured metric scale."""
    rows = []
    for method, values in (metrics or {}).items():
        if not isinstance(values, dict):
            continue
        if isinstance(values.get("a_mAP"), (int, float)):
            rows.append((f"{method} average-mAP", values["a_mAP"] * 100))
        for protocol in ("tight", "loose"):
            nested = values.get(protocol, {})
            if isinstance(nested, dict) and isinstance(nested.get("a_mAP"), (int, float)):
                rows.append((f"{method} {protocol} average-mAP", nested["a_mAP"] * 100))
        for tolerance, value in values.get("tolerances", {}).items():
            if isinstance(value.get("mAP"), (int, float)):
                rows.append((f"{method} mAP, ±{tolerance} frames", value["mAP"] * 100))
    return rows


def version_card(manifest, job, output):
    """Render a card from recorded recipe/results, never inferred performance."""
    output = Path(output)
    campaign, entry = manifest["campaign"], job["entry"]
    document = read_json(output / "recipe.json", {})
    result = read_json(output / "results.json", {})
    metadata = read_json(output / "experiment.json", {})
    original = metadata.get("completed_training", {}).get("experiment", metadata)
    first = read_json(output / "first_epoch.json", {})
    history = read_json(output / "history.json", [])
    repo = campaign["publication"]["repositories"][job["algorithm"]]
    revision = job.get("hub_revision", job["experiment"])
    family = NAMES.get(job["algorithm"], job["algorithm"])
    common = document.get("DATA", {}).get("common", {})
    video = document.get("DATA", {}).get("inputs", {}).get("video", {})
    training = document.get("TRAIN", {})
    dataset = common.get("dataset_name", entry.get("dataset", "not recorded"))
    scope = entry.get("recipe_scope", "not recorded")
    lines = ["---", "library_name: opensportslib", "tags:", "- action-spotting", "- sports", "---",
             f"# {family}: {revision}", "",
             f"This version contains the validation-selected **{job['experiment']}** model, "
             f"trained with **seed {job['seed']}** for **{dataset}** action localization.", "",
             "| Property | Value |", "|---|---|",
             f"| Model repository | `{repo}` |", f"| Version | `{revision}` |",
             f"| Recipe scope | {scope} |", f"| Input representation | {video.get('representation', 'not recorded')} |",
             f"| Classes | {len(common.get('classes', []))} |", "",
             "## What this version changes", ""]
    if entry.get("pooling"):
        lines.append(f"Pooling: **{entry['pooling']}**; feature release: **{entry.get('feature', 'not recorded')}**. "
                     "Feature encoders and sampling rates are part of the recipe; their results are not interchangeable.")
    else:
        sampling = video.get("sampling", {})
        lines.append(f"Recipe `{job['experiment']}` uses a {sampling.get('clip_len', 'recorded-config')}-frame "
                     f"clip with stride {sampling.get('stride', 'recorded-config')}. "
                     f"{entry.get('reason', 'The exact architecture and execution settings are recorded below and in the config.')}")
    lines += ["", "## Dataset and inputs", "",
              "Dataset revisions are pinned. Download the data separately and preserve the class order, "
              "feature encoding, timestamps and split membership from the config.", ""]
    for name in job.get("datasets", []):
        spec = campaign.get("datasets", {}).get(name, {})
        source = spec.get("source", {})
        if source.get("repo"):
            url = f"https://huggingface.co/datasets/{source['repo']}/tree/{source['revision']}"
            lines.append(f"- **{name}**: [{source['repo']}]({url}), revision `{source['revision']}`.")
            if spec.get("feature_dim"):
                lines.append(f"  Feature vectors: {spec['feature_dim']} dimensions at {spec['framerate']} Hz "
                             f"(`{spec.get('feature_name', 'recorded feature')}`).")
    counts = {name: item.get("videos") for name, item in job.get("preflight", {}).get("splits", {}).items()}
    if not counts:
        for name in job.get("datasets", []):
            counts.update(campaign.get("datasets", {}).get(name, {}).get("split_counts", {}))
    if counts:
        unit = "feature sequences (match halves)" if video.get("representation") == "features" else "clips/videos"
        lines += ["", f"Split sizes, in {unit}: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + "."]
    lines += ["", f"Sampling: `{json.dumps(video.get('sampling', {}), sort_keys=True)}`.",
              f"Preprocessing: `{json.dumps(video.get('transform', {}), sort_keys=True)}`.", "",
              "Class order: " + ", ".join(f"`{label}`" for label in common.get("classes", [])) + ".", "",
              "## Architecture and training", "", "| Component | Implementation | Parameters |", "|---|---|---|"]
    for name, component in document.get("MODEL", {}).get("components", {}).items():
        params = component.get("params", {})
        lines.append(f"| {name} | `{component.get('source', {}).get('name', component.get('kind', 'unknown'))}` "
                     f"| `{json.dumps(params, sort_keys=True)}` |")
    selection = training.get("selection", {})
    monitor = selection.get("monitor", training.get("monitor", "valid_loss"))
    mode = selection.get("mode", training.get("mode", "min"))
    lines += ["", f"- Configured maximum epochs: **{training.get('epochs', 'not recorded')}**.",
              f"- Completed epochs: **{len(history) if history else 'not recorded in this release'}**.",
              f"- Checkpoint selection: `{monitor}`, mode `{mode}`, using validation data.",
              f"- Optimizer: `{json.dumps(training.get('optimizer', {}), sort_keys=True)}`.",
              f"- Scheduler: `{json.dumps(training.get('scheduler', {}), sort_keys=True)}`.",
              f"- Training GPU: `{original.get('gpu', 'not recorded')}`.",
              f"- Recorded software versions: `{json.dumps(original.get('packages', {}), sort_keys=True)}`."]
    if training.get("execution"):
        lines.append(f"- Execution/validation settings: `{json.dumps(training['execution'], sort_keys=True)}`.")
    if metadata.get("completed_training"):
        lines.append("- Training was completed in the original attempt. This publication reused its checkpoint "
                     "and full-precision history, then ran held-out evaluation without repeating training.")
    lines += ["", "## Measured test performance", "",
              "Scores below are percentages for this single seed. Structured results retain their original numeric scale.", "",
              "| Evaluation metric | Score (%) |", "|---|---:|"]
    rows = metric_rows(result.get("metrics", {}))
    lines += [f"| {name} | {value:.4f} |" for name, value in rows]
    if not rows:
        lines.append("| No measured metrics recorded | — |")
    if video.get("representation") == "features":
        lines += ["", "Evaluation uses SoccerNet-v2 test loose and tight average-mAP at the configured feature rate. "
                  "Visibility-specific scores are available only when the annotations preserve visibility labels."]
    else:
        from tools.reproduction.public_evidence import protocol_description
        lines += ["", protocol_description(result)]
    lines += ["", "## Paper comparison and reproduction status", ""]
    target = entry.get("paper_target_loose")
    if target is not None:
        lines.append(f"The registered paper reference is **{target}% loose average-mAP** "
                     f"(NetVLAD++ Table {entry.get('paper_table', '2')}, "
                     "[registered source](https://arxiv.org/abs/2104.06779)). "
                     "That target is a five-seed mean; this release is one seed. No matched paper gap is asserted.")
    else:
        lines.append(f"Scope: **{scope}**. No matched paper target is asserted for this exact trained version.")
    lines.append("Training and evaluation are complete. Exact paper reproduction is not established. "
                 "First-epoch equality is a regression check and cannot prove that later epochs or final scores match.")
    lines += ["", "## Load this version", "",
              "Use the OpenSportsLib development version with localization and the revision-aware "
              "`from_pretrained` API. Config and weights are loaded from the same snapshot.", "", "```python",
              "from opensportslib.apis import LocalizationModel", "",
              "model = LocalizationModel.from_pretrained(", f"    {repo!r},", f"    revision={revision!r},",
              '    device="cpu",  # use "cuda" for GPU inference', ")"]
    if video.get("representation") == "features":
        lines += ['model.update_config(data={"data_root": "/path/to/features",',
                  '                          "test_set": "/path/to/test.json"})',
                  "predictions = model.infer(use_wandb=False)"]
    else:
        lines.append('predictions = model.infer(video_path="/path/to/clip.mp4", use_wandb=False)')
    prefix = (f"https://huggingface.co/{repo}/resolve/{job['hub_commit']}/"
              if job.get("legacy_release") else "")
    lines += ['model.save_predictions("predictions.json", predictions)', "```", "",
              "Pin a model commit SHA in `revision` when exact artifact identity is required. "
              "Inference returns predictions in memory; saving is explicit.", "", "## Files and evidence", "",
              f"- [model.pth]({prefix}model.pth): inference weights; optimizer/RNG resume state is retained separately.",
              f"- [config.yaml]({prefix}config.yaml): portable inference configuration."]
    if not job.get("legacy_release"):
        lines += ["- [training-config.yaml](training-config.yaml): executed training recipe.",
                  "- [results.json](results.json): full measured test metrics.",
                  "- [first_epoch.json](first_epoch.json): full-precision baseline losses and recorded validation metrics.",
                  "- [experiment.json](experiment.json): data/config/code identities, hardware and environment.", ""]
        prediction = read_json(output / "publication.json", {}).get("predictions", {})
        if prediction.get("url"):
            lines += [f"- [Predictions (OSL JSON v2)]({prediction['url']}): "
                      f"{prediction['samples']} test samples, `{prediction['postprocessing']}` postprocessing; "
                      "source sampling and interval metadata are preserved.", ""]
        if first.get("metrics"):
            lines += ["First completed epoch (unrounded structured values):", "", "```json",
                      json.dumps(first["metrics"], indent=2), "```", ""]
        if history:
            lines.append("- [history.json](history.json): structured training/validation history with original numeric precision.")
        lines.append("Public evidence retains scientific identities, measured values and the first-epoch baseline. "
                     "Raw operational logs are retained by the experiment operator.")
    else:
        lines += ["", "This historical tag includes the config and inference weights. "
                  "Complete launch provenance and a structured first-epoch baseline are not included in the tag.",
                  "[Historical seed-level ledger](https://github.com/OpenSportsLab/opensportslib/blob/"
                  "dev/reproduction/releases/historical.json)."]
    source = campaign.get("publication", {}).get("source", {})
    lines += ["", f"Training source Git snapshot: `{original.get('git_head', 'not recorded')}`."]
    if source.get("archive_sha256"):
        lines.append(f"Publication source archive SHA-256: `{source['archive_sha256']}`.")
    if result.get("checkpoint_sha256"):
        lines.append(f"Training checkpoint SHA-256: `{result['checkpoint_sha256']}`.")
    return "\n".join(lines) + "\n"


def catalog_entry(manifest, job, output, receipt, *, card_url=None):
    document = read_json(Path(output) / "recipe.json", {})
    rows = metric_rows(read_json(Path(output) / "results.json", {}).get("metrics", {}))
    preferred = [r for r in rows if r[0].startswith(("loose", "tight", "soft_nms"))]
    entry = {"revision": receipt.get("revision", job.get("hub_revision", job["experiment"])),
            "experiment": job["experiment"], "seed": job["seed"],
            "scope": job["entry"].get("recipe_scope", "not recorded"),
            "dataset": document.get("DATA", {}).get("common", {}).get("dataset_name", "not recorded"),
            "group": job["entry"].get("group"),
            "legacy_release": bool(job.get("legacy_release")),
            "score_values": dict(rows),
            "scores": "; ".join(f"{name}: {value:.4f}%" for name, value in (preferred or rows)),
            "card_url": card_url or receipt.get("version_url"),
            "model_url": receipt.get("model_url"), "config_url": receipt.get("config_url")}
    if receipt.get("predictions", {}).get("url"):
        entry["prediction_url"] = receipt["predictions"]["url"]
    if job.get("algorithm") == "e2espot":
        entry["postprocessor"] = ("nms" if document.get("DATA", {}).get("common", {}).get("splits", {}).get("test", {}).get("nms_window", 0) else "none")
    return entry


TDEED_STUDIES = (
    ("Table 5(a): Temporal module", (("plain_transformer", "Transformer"), ("plain_gru", "GRU"), ("plain_sgp", "SGP"))),
    ("Table 5(b): Skip connection", (("skip_none", "Without skip connections"), ("skip_sum", "Sum"),
                                   ("skip_concat", "Concatenation"), ("sgp_mixer_sum", "SGP-Mixer (sum)"),
                                   ("sgp_mixer_concat", "SGP-Mixer"))),
    ("Table 6(a): Displacement head", (("dilation_0", "No head, dilation 0"), ("dilation_1", "No head, dilation 1"),
                                     ("displacement_1", "Displacement radius 1"), ("displacement_2", "Displacement radius 2"))),
    ("Table 6(b): Feature pyramids", (("tridet_pyramid", "TriDet pyramid"),)),
    ("Table 6(c): Feature extractor", (("gsm_all", "GSM (all layers)"), ("gsm_half", "GSM (last half)"),
                                      ("gsf_all", "GSF (all layers)"), ("gsf_half", "GSF (last half)"))),
    ("Table 6(d): Clip length", tuple((f"length_{length}", f"{length} frames") for length in (25, 50, 100, 200))),
    ("Table 6(e): Postprocessing", (("nms", "NMS"), ("soft_nms", "Soft-NMS"))),
)
TDEED_DATASETS = {"fs_comp": "FS-Comp", "fs_perf": "FS-Perf", "finediving": "FineDiving",
                  "tennis": "Tennis", "finegym": "FineGym", "soccernet": "SoccerNet AS",
                  "soccernetball": "SoccerNet BAS"}

E2E_STUDIES = (
    ("Table 3a: Clip length", tuple((f"length_{n}", f"{n} frames") for n in (8, 16, 25, 50, 250, 500))),
    ("Table 3b: Temporal components", (("no_gru", "Without GRU"), ("tsm", "TSM"),
                                     ("no_gsm", "Without GSM"), ("no_gsm_no_gru", "Without GSM or GRU"))),
    ("Table 3c: Resolution", (("resolution_112", "112-pixel crop"),)),
    ("Table 3d: Temporal head", (("head_mstcn", "MS-TCN"), ("head_asformer", "ASFormer"),
                               ("head_deeper_gru", "Deeper GRU"), ("head_multiscale_gru", "GRU*"))),
)


def e2espot_catalog(entries):
    """Keep E2E-Spot's main results and separate paper studies readable."""
    targets = read_json(ROOT / "reproduction/e2espot/targets.json")
    datasets = ("tennis", "fs_comp", "fs_perf", "finediving", "finegym")
    indexed, other = {}, []
    for revision, original in sorted(entries.items()):
        entry = {**original, "revision": revision}
        experiment = entry.get("experiment", revision)
        dataset = next((d for d in (*datasets, "soccernetball", "soccernet") if experiment.startswith(d + "_")), None)
        if dataset:
            indexed.setdefault((dataset, experiment[len(dataset) + 1:]), []).append(entry)
        else:
            other.append(entry)
    used = set()
    def cell(dataset, suffix, tolerance=1):
        values = []
        for entry in indexed.get((dataset, suffix), []):
            pp = entry.get("postprocessor", "none")
            if suffix == "small_rgb" and dataset in datasets:
                pp = targets["Table2e_default_postprocessing"][dataset][str(tolerance)].split("_")[0]
            score = catalog_score(entry, f"{pp} mAP, ±{tolerance} frames")
            values.append(f"[{score}]({entry['card_url']}) (seed {entry['seed']}; {artifact_links(entry)})")
            used.add(entry["revision"])
        return "<br>".join(values) or "—"
    block = ["### Tables 2e and 3e: Main precise event spotting results", "",
             "Scores are percentages. The 200MF columns follow Table 2e's per-tolerance NMS choices; "
             "800MF uses its recorded Table 3e postprocessing. All versions retain raw and NMS metrics.", "",
             "| Dataset | 200MF ±1 | 200MF ±2 | 800MF ±1 |", "|---|---|---|---|"]
    for dataset in datasets:
        block.append(f"| {TDEED_DATASETS[dataset]} | {cell(dataset, 'small_rgb')} | {cell(dataset, 'small_rgb', 2)} | {cell(dataset, 'big_rgb')} |")
    for title, variants in E2E_STUDIES:
        if not any((d, s) in indexed for d in datasets for s, _ in variants):
            continue
        block += ["", f"### {title}", "", "Each cell links its experiment README, weights and config; scores use ±1 frame and the recorded dagger/NMS setting.", "",
                  "| Variant | " + " | ".join(TDEED_DATASETS[d] for d in datasets) + " |",
                  "|---|" + "---|" * len(datasets)]
        for suffix, label in variants:
            if any((d, suffix) in indexed for d in datasets):
                block.append("| " + label + " | " + " | ".join(cell(d, suffix) for d in datasets) + " |")
    remaining = [e for group in indexed.values() for e in group if e["revision"] not in used] + other
    if remaining:
        block += ["", "### SoccerNet Table 4 and additional experiments", "",
                  "BAS is an extension without an ECCV 2022 paper target.", "",
                  "| Version / README | Scope | Measured test scores | Artifacts |", "|---|---|---|---|"]
        block += [f"| [{e['revision']}]({e['card_url']}) | {e['scope']} | {e['scores']} | {artifact_links(e)} |" for e in remaining]
    block += ["", "### Paper reference", "",
              "James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. "
              "[Spotting Temporally Precise, Fine-Grained Events in Video](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf). ECCV 2022, Tables 2e, 3a–e and 4."]
    return block


def catalog_score(entry, name):
    """Read structured percentages, including catalogs published before that field existed."""
    values = entry.get("score_values", {})
    for key in (name, "soft_nms " + name):
        if key in values:
            return f"{values[key]:.2f}"
    for item in entry.get("scores", "").split(";"):
        match = re.fullmatch(r"(.+): ([0-9.eE+-]+)%", item.strip())
        if match and match[1] == name:
            return f"{float(match[2]):.2f}"
    return "—"


def artifact_links(entry):
    text = f"[W]({entry['model_url']}) · [C]({entry['config_url']})"
    if entry.get("prediction_url"):
        text += f" · [P]({entry['prediction_url']})"
    if entry.get("history_url"):
        text += f" · [H]({entry['history_url']})"
    return text


def tdeed_catalog(entries):
    """Follow the extended paper's studies without mixing protocols or losing versions."""
    paper = "https://arturxe2.github.io/files/TDEED_Revisited.pdf"
    block = ["### Table 1: Precise event spotting", "",
             "| Dataset | Model / README | ±1 frame | ±2 frames | Artifacts |", "|---|---|---:|---:|---|"]
    main, soccer, legacy, other, studies = [], [], [], [], {}
    suffixes = {suffix for _, variants in TDEED_STUDIES for suffix, _ in variants}
    for revision, original in sorted(entries.items()):
        entry = {**original, "revision": revision}
        experiment = entry.get("experiment", revision)
        if entry.get("legacy_release") or revision.startswith("v1-") or entry.get("scope", "").startswith("historical"):
            legacy.append(entry)
            continue
        prefix = next((p for p in ("fs_comp_", "finediving_") if experiment.startswith(p)), None)
        suffix = experiment[len(prefix):] if prefix else None
        if suffix in suffixes:
            studies.setdefault((suffix, entry["seed"]), {}).setdefault(prefix[:-1], []).append(entry)
        elif entry.get("group") in {"released-main", "paper-main"} or re.fullmatch(
            r"(?:FineDiving|FineGym|FigureSkatingComp|FigureSkatingPerf|Tennis|SoccerNet)_(?:small|big)(?:_paper)?", experiment
        ):
            (soccer if entry["dataset"] == "soccernet" else other if entry["dataset"] == "soccernetball" else main).append(entry)
        else:
            other.append(entry)

    def model_label(entry):
        name = entry.get("experiment", entry["revision"])
        size = "200MF" if "_small" in name else "800MF" if "_big" in name else name
        architecture = " (paper architecture)" if name.endswith("_paper") else " (released code)"
        return f"{size}{architecture}, seed {entry['seed']}"

    def version_link(entry, label):
        return f"[{label}]({entry['card_url']})"

    def native_row(entry, label):
        return (f"| {TDEED_DATASETS.get(entry['dataset'], entry['dataset'])} | {version_link(entry, label)} | "
                f"{catalog_score(entry, 'soft_nms mAP, ±1 frames')} | {catalog_score(entry, 'soft_nms mAP, ±2 frames')} | "
                f"{artifact_links(entry)} |")

    order = list(TDEED_DATASETS)
    for entry in sorted(main, key=lambda e: (order.index(e["dataset"]) if e["dataset"] in order else len(order),
                                            model_label(e), e["revision"])):
        block.append(native_row(entry, model_label(entry)))
    block += ["", "PES scores are measured test mAP (%) with Soft-NMS in native video frames. "
              "Released-code and paper-architecture variants have separate rows. "
              "FineGym/FG-Start appears only when a compatible trained release is available.", "",
              "### Table 2: SoccerNet action spotting", "",
              "| Model / README | Tight average-mAP | Loose average-mAP | Artifacts |", "|---|---:|---:|---|"]
    for entry in soccer:
        block.append(f"| {version_link(entry, model_label(entry))} | {catalog_score(entry, 'tight average-mAP')} | "
                     f"{catalog_score(entry, 'loose average-mAP')} | {artifact_links(entry)} |")
    if not soccer:
        block += ["", "No published SoccerNet AS versions."]
    block += ["", "SoccerNet averages use time tolerances and are separate from PES frame-tolerance scores. "
              "A dash means the numeric value was not recorded in the release.", "",
              "### Tables 5 and 6: Ablation studies", "",
              "Controlled variants follow the paper's study topics; the original per-ablation hyperparameter "
              "searches are unavailable, so these are not exact replicas of its selected recipes. "
              "All cells show measured mAP at ±1 frame (%). Scores link to the version README.", ""]
    for heading, variants in TDEED_STUDIES:
        block += [f"#### {heading}", ""]
        if not any(suffix == key[0] for suffix, _ in variants for key in studies):
            block += ["No published checkpoints for this study.", ""]
            continue
        block += ["| Variant | FS-Comp | FineDiving |", "|---|---:|---:|"]
        for suffix, label in variants:
            seeds = sorted(seed for variant, seed in studies if variant == suffix)
            for seed in seeds:
                datasets = studies[(suffix, seed)]
                for index in range(max(map(len, datasets.values()))):
                    cells = []
                    method = "nms" if suffix == "nms" else "soft_nms"
                    for dataset in ("fs_comp", "finediving"):
                        candidates = datasets.get(dataset, [])
                        entry = candidates[index] if index < len(candidates) else None
                        cells.append((version_link(entry, catalog_score(entry, f"{method} mAP, ±1 frames"))
                                      + " · " + artifact_links(entry)) if entry else "—")
                    row_label = label + (f", seed {seed}" if seed != 1 or len(seeds) > 1 else "")
                    block.append(f"| {row_label} | {' | '.join(cells)} |")
        block.append("")
    block += ["Tables 5 and 6(a–d) use Soft-NMS; Table 6(e) uses each row's named postprocessor.", "",
              "### Historical releases", "",
              "These predate the current campaign and are kept separate from its seed-1 results.", "",
              "| Dataset | Version / README | ±1 frame | ±2 frames | Artifacts |", "|---|---|---:|---:|---|"]
    block += [native_row(entry, entry["revision"]) for entry in legacy]
    block.append("")
    if other:
        block += ["", "### Other published experiments", "",
                  "New or unclassified studies remain available here until a paper-study grouping is registered.", "",
                  "| Version / README | Dataset | Seed | Artifacts |", "|---|---|---:|---|"]
        block += [f"| {version_link(e, e['revision'])} | {e['dataset']} | {e['seed']} | {artifact_links(e)} |" for e in other]
    if not any(e.get("dataset") == "soccernetball" for e in entries.values()):
        block += ["", "SN-BAS challenge/test studies (Tables 4 and 7) have no published versions in this catalog."]
    return ["### Paper references", "",
            "[1] Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. "
            f"[**T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting**]({paper}). "
            "Authors' extended manuscript.", "",
            "[2] Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. "
            "[**T-DEED: Temporal-Discriminability Enhancer Encoder-Decoder for Precise Event Spotting in Sports Videos**]"
            "(https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/"
            "Xarles_T-DEED_Temporal-Discriminability_Enhancer_Encoder-Decoder_for_Precise_Event_Spotting_in_Sports_CVPRW_2024_paper.html). "
            "CVPR Workshops, 2024, pp. 3410–3419.", "",
            "Table numbering follows the extended manuscript [1]. "
            "Values below are OpenSportsLib measurements; table numbers identify study topics, not reproduction claims. "
            "W = weights, C = inference config. Full metrics and executed recipes are in each version.", "", *block]


def catalog_card(existing, repo, entries):
    """Keep hand-written repository content outside our managed version table."""
    block = [START, "## Trained model versions", "",
             "Select a version below to read its recipe, data, measured metrics and usage instructions. "
             "Each weight/config pair belongs to the linked experiment and seed.", "",
             "| Version / README | Dataset | Seed | Scope | Measured test scores | Artifacts |",
             "|---|---|---:|---|---|---|"]
    if repo.split("/")[-1] == "OSL-loc-TDEED":
        block = block[:5] + tdeed_catalog(entries)
    elif repo.split("/")[-1] in {"OSL-loc-E2ESpot", "OSL-loc-e2e"}:
        block = block[:5] + e2espot_catalog(entries)
    else:
        for revision, entry in sorted(entries.items()):
            block.append(f"| [{revision}]({entry['card_url']}) | {entry['dataset']} | {entry['seed']} | "
                         f"{entry['scope']} | {entry['scores']} | [weights]({entry['model_url']}) · [config]({entry['config_url']}) |")
    block += ["", "Per-seed measurements do not establish exact paper reproduction. "
              "Read each version's protocol and aggregation notes.", END]
    text = "\n".join(block)
    if START in existing and END in existing:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: text, existing, flags=re.S)
    if not existing.strip():
        existing = ("---\nlibrary_name: opensportslib\ntags:\n- action-spotting\n- sports\n---\n"
                    f"# {repo.split('/')[-1]}\n\n"
                    "OpenSportsLib localization models. `main` is the version catalog; "
                    "load an explicit experiment revision using `LocalizationModel.from_pretrained`.\n")
    return existing.rstrip() + "\n\n" + text + "\n"


def upload_documents(folder, repo, revision, files):
    """Documentation writes use the existing OSL uploader's explicit allowlist."""
    from huggingface_hub import HfApi
    command = [sys.executable, str(ROOT / "tools/upload/upload_model_hf.py"), "folder",
               "--repo-id", repo, "--revision", revision, "--folder-path", str(folder),
               "--commit-message", "docs: explain trained localization model versions"]
    for name in files:
        command += ["--allow-pattern", name]
    subprocess.run(command, check=True)
    return HfApi().model_info(repo, revision=revision, files_metadata=True)


def remote_document(repo, info, filename):
    from huggingface_hub import hf_hub_download
    if filename not in {item.rfilename for item in info.siblings}:
        return None
    return Path(hf_hub_download(repo, filename, revision=info.sha)).read_text()


def sync_catalog(campaign, repo, additions, extra_files=None):
    from huggingface_hub import HfApi
    folder = Path(campaign["output_root"]) / ".publication/model-cards" / repo.replace("/", "--")
    with locked(folder / ".index.lock"):
        info = HfApi().model_info(repo, revision="main", files_metadata=True)
        old = remote_document(repo, info, "README.md") or ""
        entries = json.loads(remote_document(repo, info, "model-versions.json") or "{}")
        entries.update(additions)
        text = catalog_card(old, repo, entries)
        serialized = json.dumps(entries, indent=2, sort_keys=True) + "\n"
        changed = text != old or serialized != (remote_document(repo, info, "model-versions.json") or "")
        (folder / "README.md").write_text(text)
        (folder / "model-versions.json").write_text(serialized)
        files = ["README.md", "model-versions.json"]
        for relative, content in (extra_files or {}).items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            files.append(relative)
            changed = changed or content != remote_document(repo, info, relative)
        if changed:
            info = upload_documents(folder, repo, "main", files)
        return info.sha


def sync_version_card(manifest, job, output, receipt):
    """Update README only; the weight/config commit URLs remain immutable."""
    with locked(Path(output) / ".model-card.lock"):
        return _sync_version_card(manifest, job, output, receipt)


def _sync_version_card(manifest, job, output, receipt):
    output = Path(output)
    bundle = output / "release"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "README.md").write_text(version_card(manifest, job, output))
    checksum = digest(bundle / "README.md")
    if receipt.get("readme_sha256") != checksum:
        info = upload_documents(bundle, receipt["repo"], receipt["revision"], ["README.md"])
        receipt = {**receipt, "readme_sha256": checksum, "readme_schema": SCHEMA,
                   "readme_commit": info.sha,
                   "readme_url": f"https://huggingface.co/{receipt['repo']}/blob/{info.sha}/README.md"}
        write_json(output / "publication.json", receipt)
    entry = catalog_entry(manifest, job, output, receipt)
    sync_catalog(manifest["campaign"], receipt["repo"], {receipt["revision"]: entry})
    return receipt


def workflow_sessions(state):
    from tools.slurm.experiment_retries import related_sessions
    pending = [Path(path) for path in state.get("campaigns", {}).values()]
    seen = set()
    while pending:
        path = pending.pop(0)
        if path in seen:
            continue
        seen.add(path)
        pending.extend(Path(child) for child in related_sessions(path))
    return sorted(seen)


def sync_legacy_tdeed(campaign):
    """Document historical tags on main without moving their immutable refs."""
    from huggingface_hub import HfApi, hf_hub_download
    from tools.slurm.experiment_io import config_document

    repo = campaign["publication"]["repositories"].get("tdeed")
    if not repo:
        return []
    api = HfApi()
    refs = api.list_repo_refs(repo)
    ledger = read_json(ROOT / "reproduction/releases/historical.json", {})
    by_key = {(r["experiment"], r["seed"]): r for r in ledger.get("runs", []) if r.get("status") == "completed"}
    entries, files, tags = {}, {}, []
    for ref in refs.tags:
        match = re.fullmatch(r"v1-finediving-(small|big)-seed([12])", ref.name)
        if not match:
            continue
        key = f"FineDiving_{match[1]}", int(match[2])
        if key not in by_key:
            raise ValueError(f"No measured historical ledger entry for {ref.name}")
        info = api.model_info(repo, revision=ref.name, files_metadata=True)
        config_path = hf_hub_download(repo, "config.yaml", revision=info.sha)
        document = config_document(config_path)
        result = by_key[key]["results"]
        output = Path(campaign["output_root"]) / ".publication/model-cards/legacy" / ref.name
        write_json(output / "recipe.json", document)
        write_json(output / "results.json", result)
        source = document["DATA"]["inputs"]["video"].get("source", {})
        context = copy.deepcopy(campaign)
        context["datasets"] = {"finediving": {"source": {
            "repo": source.get("repo_id", "OpenSportsLab/OSL-loc-FineDiving"),
            "revision": source.get("revision", "eb57d8ff662bd5c2fcdeb641870658259b03ea45")}}}
        job = {"algorithm": "tdeed", "experiment": key[0], "seed": key[1], "hub_revision": ref.name,
               "hub_commit": info.sha, "legacy_release": True, "datasets": ["finediving"],
               "entry": {"recipe_scope": "historical released-code run; launch provenance incomplete"}}
        text = version_card({"campaign": context}, job, output)
        relative = f"versions/{ref.name}/README.md"
        files[relative] = text
        receipt = {"revision": ref.name,
                   "model_url": f"https://huggingface.co/{repo}/resolve/{info.sha}/model.pth",
                   "config_url": f"https://huggingface.co/{repo}/resolve/{info.sha}/config.yaml"}
        entries[ref.name] = catalog_entry({"campaign": context}, job, output, receipt,
            card_url=f"https://huggingface.co/{repo}/blob/main/{relative}")
        tags.append({"repo": repo, "revision": ref.name, "commit": info.sha, "card": relative})
    if entries:
        sync_catalog(campaign, repo, entries, files)
    return tags


def sync_workflow(state_path):
    from tools.slurm.queue_experiments import attempt_directory
    state = read_json(state_path)
    cards = []
    for session in workflow_sessions(state):
        manifest = read_json(session / "manifest.json", {})
        for job in manifest.get("jobs", []):
            if not job.get("attempt") or job.get("mode") != "train":
                continue
            output = attempt_directory(manifest["campaign"], job)
            receipt = read_json(output / "publication.json", {})
            if receipt.get("status") != "published":
                continue
            receipt = sync_version_card(manifest, job, output, receipt)
            relative = Path(job["algorithm"]) / job["experiment"] / f"seed-{job['seed']}"
            evidence = Path(manifest["campaign"]["output_root"]) / "evidence" / session.name / relative
            write_json(evidence / "publication.json", receipt)
            (evidence / "model-README.md").write_text((output / "release/README.md").read_text())
            publication = read_json(session / "publication.json", {})
            for row in publication.get("runs", []):
                if row.get("key") == job["key"]:
                    row["huggingface"] = receipt
            if publication:
                write_json(session / "publication.json", publication)
            cards.append({"repo": receipt["repo"], "revision": receipt["revision"],
                          "readme_url": receipt["readme_url"], "readme_sha256": receipt["readme_sha256"]})
    legacy = sync_legacy_tdeed(state["campaign"])
    result = {"versions": cards, "legacy_tags": legacy}
    evidence = Path(state["campaign"]["output_root"]) / "evidence" / Path(state_path).parent.name
    write_json(evidence / "model-cards.json", result)
    return result


def follow_workflow(state_path):
    """Repeat after dynamic reporters until the frozen campaign has finished."""
    from tools.slurm.queue_experiments import active_jobs
    from tools.slurm.experiment_io import now
    state = read_json(state_path)
    jobs = dict(state.get("timeout_supervisors", {}))
    if state.get("collector"):
        jobs["collector"] = state["collector"]
    for session in workflow_sessions(state):
        submission = read_json(session / "gpu_submission.json", {})
        for identifier in ([submission["reporter"]] if submission.get("reporter") else submission.get("arrays", [])):
            jobs[str(session) + identifier] = identifier
    live = active_jobs({name: {"job_id": identifier} for name, identifier in jobs.items()})
    if not live:
        return None
    directory = Path(state_path).parent / "model-cards"
    directory.mkdir(parents=True, exist_ok=True)
    env = state["campaign"]["environment"]
    command = ["bash", str(ROOT / "tools/slurm/experiment_job.sh"), env["conda_sh"], env["conda_env"],
               str(ROOT / "tools/slurm/model_cards.py"), "--workflow", str(state_path), "--follow"]
    args = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", "--job-name=osl-model-cards",
            f"--chdir={ROOT}", f"--output={directory}/cards-%j.out", f"--error={directory}/cards-%j.err",
            "--dependency=afterany:" + ":".join(sorted(live))]
    args += [f"--{k.replace('_', '-')}={v}" for k, v in state["campaign"]["resources"]["control"].items()]
    args += ["--wrap", shlex.join(command)]
    identifier = subprocess.check_output(args, text=True).strip().split(";")[0]
    with locked(directory / ".state.lock"):
        state = read_json(state_path)
        state["model_cards"] = {"next_job": identifier, "source": str(ROOT), "updated_utc": now()}
        write_json(state_path, state)
    return identifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    result = sync_workflow(args.workflow)
    if args.follow:
        result["next_job"] = follow_workflow(args.workflow)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
