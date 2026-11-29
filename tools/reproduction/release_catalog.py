"""Build portable release catalogs and documentation from completed evidence.

Use --workflow only on the operator's cluster. Reading the public catalog and
rendering its documentation require no Slurm connection or Hub credentials.
"""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.reproduction.public_evidence import assert_public, public_run, write_public_training
from tools.slurm.experiment_io import locked, read_json, write_json

CATALOG = Path("reproduction/releases/index.json")
START = "<!-- osl-releases:start -->"
END = "<!-- osl-releases:end -->"
NAMES = {"tdeed": "T-DEED", "e2espot": "E2E-Spot", "netvlad": "NetVLAD / NetRVLAD", "netvladpp": "NetVLAD++ / NetRVLAD++"}


def load_catalog(path=ROOT / CATALOG):
    document = read_json(path, {"schema_version": 1, "models": [], "runs": [], "historical_runs": []})
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported public release catalog schema")
    return assert_public(document)


def merge_releases(document, records):
    document = deepcopy(document)
    rows = {(row.get("key"), row.get("huggingface", {}).get("commit")): row for row in document.get("runs", [])}
    for original in records:
        if original.get("status") != "completed" or not original.get("huggingface", {}).get("commit"):
            continue
        record = public_run(original)
        key = record.get("key"), record["huggingface"]["commit"]
        previous = rows.get(key)
        if previous:
            if previous.get("results", {}).get("metrics") != record.get("results", {}).get("metrics"):
                raise ValueError("Cannot change measured values of an existing immutable release")
            for field in ["model_url", "config_url"]:
                if previous["huggingface"].get(field) != record["huggingface"].get(field):
                    raise ValueError("Cannot replace an existing artifact identity")
            old_prediction = previous["huggingface"].get("predictions", {})
            new_prediction = record["huggingface"].get("predictions", {})
            if old_prediction.get("sha256") and new_prediction.get("sha256") != old_prediction["sha256"]:
                raise ValueError("Cannot replace original prediction values of an immutable release")
            # Enrich evidence links without removing previously recorded facts.
            record = {**previous, **record}
        rows[key] = record
    document["runs"] = sorted(rows.values(), key=lambda row: (row.get("key", ""), row["huggingface"]["commit"]))
    return assert_public(document)


def add_release(path, record, *, initial=None):
    path = Path(path)
    with locked(path.parent / ".catalog.lock"):
        document = merge_releases(load_catalog(path) if path.exists() else (initial or load_catalog(path)), [record])
        receipt = record.get("huggingface", {})
        if receipt.get("repo") and not any(row["repo"] == receipt["repo"] for row in document.get("models", [])):
            method = record.get("method", "localization")
            document.setdefault("models", []).append({"repo": receipt["repo"], "name": NAMES.get(method, method),
                "method": method, "task": record.get("task", "localization"), "artifact_kind": "trained_model",
                "commit": receipt["commit"], "access": receipt.get("access", "public"), "versioned": True,
                "method_page": f"methods/{method}/index.md", "weight_files": [], "config_files": []})
        write_json(path, document)
    return document


def collect_release_catalog(state_path, *, previous=None, evidence_root=None):
    from tools.slurm.dataset_cards import collect_runs
    snapshot = collect_runs(state_path)
    records = []
    for original in snapshot["runs"]:
        if original.get("status") != "completed":
            continue
        record = deepcopy(original)
        if evidence_root and original.get("output"):
            relative = Path(record["method"]) / record["experiment"] / f"seed-{record['seed']}" / record["huggingface"]["commit"]
            written = write_public_training(original["output"], Path(evidence_root) / relative)
            record["evidence"] = {name.removesuffix(".json"): str(Path("reproduction/releases/evidence") / relative / name)
                                  for name in written}
        records.append(record)
    return merge_releases(previous or load_catalog(), records)


def replace_block(text, block):
    if START in text and END in text:
        return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block.rstrip(), text, flags=re.S)
    return text.rstrip() + "\n\n" + block


def model_catalog(document):
    counts = Counter(row["method"] for row in document["runs"])
    lines = [START, "## Released models", "",
             "Choose a method, then an explicit experiment revision. Weights, configs and predictions are linked to immutable commits. "
             "Reported model-card results and measured OpenSportsLib runs remain separate. Restricted repositories require access.", ""]
    for kind, title in [("trained_model", "Trained task models"), ("rule_config", "Config-only methods"), ("component", "Supporting components")]:
        rows = [row for row in document.get("models", []) if row.get("artifact_kind") == kind]
        if not rows:
            continue
        lines += [f"### {title}", "", "| Model / method | Task | Release / access | Documentation |", "|---|---|---|---|"]
        for row in rows:
            repo, method = row["repo"], row["method"]
            count = counts.get(method, 0) if row.get("versioned") else 0
            availability = f"{count} experiment versions" if count else "Pinned artifact"
            if row.get("access") == "restricted":
                availability += "; access required"
            revision = row["commit"]
            page = row.get("method_page", f"methods/{method}/index.md")
            lines.append(f"| [{row.get('name', repo.split('/')[-1])}](https://huggingface.co/{repo}/tree/{revision}) | {row['task']} | "
                         f"{availability} | [Method and usage]({page}) |")
    lines += ["", "A repository's `main` branch may be a version catalog. Load the experiment revision linked by its method page. "
              "A released artifact is not, by itself, proof of exact paper reproduction.", END, ""]
    return "\n".join(lines)


def _entries(records):
    from tools.slurm.model_cards import metric_rows
    entries = {}
    for row in records:
        hf = row["huggingface"]
        revision = hf.get("revision", row["experiment"])
        entry = {"experiment": row["experiment"], "dataset": row["dataset"], "seed": row["seed"],
                 "group": row.get("entry", {}).get("group"), "scope": row.get("recipe_scope", "recorded recipe"),
                 "score_values": dict(metric_rows(row.get("results", {}).get("metrics", {}))),
                 "scores": "; ".join(f"{name}: {value:.4f}%" for name, value in metric_rows(row.get("results", {}).get("metrics", {}))),
                 "card_url": hf.get("readme_url", hf.get("version_url")), "model_url": hf["model_url"], "config_url": hf["config_url"],
                 "legacy_release": row.get("historical", False)}
        if hf.get("predictions", {}).get("url"):
            entry["prediction_url"] = hf["predictions"]["url"]
        if isinstance(row.get("evidence"), dict) and row["evidence"].get("history"):
            entry["history_url"] = "https://github.com/OpenSportsLab/opensportslib/blob/dev/" + row["evidence"]["history"]
        recipe = row.get("recipe", {})
        entry["postprocessor"] = "nms" if recipe.get("DATA", {}).get("common", {}).get("splits", {}).get("test", {}).get("nms_window", 0) else "none"
        entries[revision] = entry
    return entries


def method_releases(method, document):
    from tools.slurm.model_cards import tdeed_catalog, e2espot_catalog
    rows = [row for row in document["runs"] if row["method"] == method]
    rows += [row for row in document.get("historical_runs", []) if row["method"] == method]
    lines = [START, "## Released experiments", "",
             "Each current experiment uses one library seed. Historical releases retain their original seeds and protocols. "
             "W = weights; C = config; P = predictions in OSL JSON; H = structured training history. "
             "Per-version cards and the public evidence files retain full-precision first-epoch baselines.", ""]
    if not rows:
        lines += ["No completed OpenSportsLib experiment is released for this campaign yet. "
                  "Available recipes and unverified reconstructions are listed separately below.", ""]
    elif method == "tdeed":
        lines += tdeed_catalog(_entries(rows))
    elif method == "e2espot":
        lines += e2espot_catalog(_entries(rows))
    elif method in {"netvlad", "netvladpp"}:
        from tools.slurm.dataset_cards import table
        grouped = {}
        for row in rows:
            grouped.setdefault(row["dataset"], []).append(row)
        for dataset, group in sorted(grouped.items()):
            lines += [f"### {dataset}", "", *table(group, "soccer"), ""]
    else:
        from tools.slurm.model_cards import artifact_links
        lines += ["| Experiment | Dataset | Recorded metrics (%) | Artifacts |", "|---|---|---|---|"]
        for entry in _entries(rows).values():
            lines.append(f"| {entry['experiment']} | {entry['dataset']} | {entry['scores'] or '—'} | {artifact_links(entry)} |")
    lines += ["", "[Public release index](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/releases/index.json). "
              "Training completion and first-epoch equality do not establish exact paper reproduction.", END, ""]
    return "\n".join(lines)


def render_docs(document, root=ROOT):
    root = Path(root)
    path = root / "docs/model-zoo.md"
    if path.exists():
        path.write_text(replace_block(path.read_text(), model_catalog(document)))
    methods = {row["method"] for row in document["runs"]} | {"e2espot"}
    for method in methods:
        path = root / f"docs/methods/{method}/index.md"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {NAMES.get(method, method)}\n\n"
                            "Experiment recipes, evaluation protocols and artifacts are recorded in the release index.\n")
        path.write_text(replace_block(path.read_text(), method_releases(method, document)))
    from tools.slurm.dataset_cards import render, update_docs
    import yaml
    specs = yaml.safe_load((root / "reproduction/dataset-cards.yaml").read_text())["datasets"]
    snapshot = {"runs": document["runs"], "historical_runs": document.get("historical_runs", [])}
    for spec in specs.values():
        update_docs(root / spec["documentation"], render(spec, snapshot))


def stage_documentation(campaign):
    """Prepare an incremental docs update outside a developer's working tree."""
    import yaml
    from tools.slurm.dataset_cards import render
    output = Path(campaign["output_root"]) / "public/documentation"
    catalog = Path(campaign["output_root"]) / "public/releases/index.json"
    with locked(output.parent / ".documentation.lock"):
        document = load_catalog(catalog)
        if not (output / "docs").exists():
            shutil.copytree(ROOT / "docs", output / "docs")
        (output / "reproduction").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "reproduction/dataset-cards.yaml", output / "reproduction/dataset-cards.yaml")
        write_json(output / CATALOG, document)
        source_evidence = catalog.parent / "evidence"
        if source_evidence.exists():
            shutil.copytree(source_evidence, output / "reproduction/releases/evidence", dirs_exist_ok=True)
        # Initial evidence comes from the source release; new evidence is appended.
        for row in document["runs"]:
            for relative in row.get("evidence", {}).values():
                destination = output / relative
                if not destination.exists() and (ROOT / relative).is_file():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / relative, destination)
        render_docs(document, output)
        cards = output / "dataset-cards"
        cards.mkdir(exist_ok=True)
        specs = yaml.safe_load((ROOT / "reproduction/dataset-cards.yaml").read_text())["datasets"]
        for key, spec in specs.items():
            (cards / f"{key}.md").write_text(render(spec, document))
    return output, specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / CATALOG)
    parser.add_argument("--workflow", type=Path)
    parser.add_argument("--write-docs", action="store_true")
    parser.add_argument("--docs-root", type=Path, default=ROOT)
    args = parser.parse_args()
    document = load_catalog(args.catalog)
    if args.workflow:
        document = collect_release_catalog(args.workflow, previous=document, evidence_root=args.catalog.parent / "evidence")
        write_json(args.catalog, document)
    if args.write_docs:
        render_docs(document, args.docs_root)
    print(json.dumps({"released_experiments": len(document["runs"]), "models": len(document.get("models", []))}, indent=2))


if __name__ == "__main__":
    main()
