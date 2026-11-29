import importlib.util
import json
from pathlib import Path

import pytest


def queue_module():
    path = Path(__file__).parents[3] / "tools/reproduction/paper_queue.py"
    spec = importlib.util.spec_from_file_location("paper_queue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e2e_waits_for_all_tdeed_seeds_then_still_requires_verification(tmp_path, monkeypatch):
    queue = queue_module()
    (tmp_path / "tdeed.json").write_text(json.dumps({"experiments": [
        {"id": "main", "group": "released-main", "seeds": [1, 2]},
        {"id": "ablation", "group": "controlled-ablation", "seeds": [1]},
    ]}))
    entry = {"id": "e2e", "phase": "main", "seeds": [1], "canonical_config": "model.yaml"}
    (tmp_path / "e2e.json").write_text(json.dumps({"experiments": [entry]}))
    schedule = {
        "predecessor": {"name": "tdeed", "matrix": "tdeed.json",
                        "groups": ["released-main"], "output": "tdeed"},
        "campaign": {"name": "e2e", "matrix": "e2e.json", "phases": ["main"],
                     "output": "e2e", "verification": "verification.json"},
    }
    called = []
    monkeypatch.setattr(queue, "readiness", lambda *a: called.append(True) or {
        "ready": False, "errors": ["verification missing"]})
    for seed in [1, 2]:
        path = tmp_path / "tdeed/main" / f"seed-{seed}/results.json"
        path.parent.mkdir(parents=True)
        # A file without metrics is not a completed experiment.
        path.write_text(json.dumps({"seed": seed, "metrics": {}}))
    state = queue.queue_status(schedule, tmp_path)
    assert state["predecessor"]["completed"] == 0
    assert state["jobs"][0]["status"] == "waiting_for_tdeed_main"
    for seed in [1, 2]:
        path = tmp_path / "tdeed/main" / f"seed-{seed}/results.json"
        path.write_text(json.dumps({"seed": seed, "metrics": {"map": .5}}))
    state = queue.queue_status(schedule, tmp_path)
    assert state["predecessor"]["complete"]
    assert state["jobs"][0]["status"] == "blocked_prerequisites"
    assert called
    monkeypatch.setattr(queue, "readiness", lambda *a: {"ready": True, "errors": []})
    assert queue.queue_status(schedule, tmp_path)["jobs"][0]["status"] == "ready"


def test_main_queue_contains_24_paper_runs_and_four_bas_runs():
    import yaml
    queue = queue_module()
    root = Path(__file__).parents[3]
    schedule = yaml.safe_load((root / "reproduction/main-queue.yaml").read_text())
    jobs = queue.selected_jobs(schedule["campaign"], root)
    assert len(jobs) == 28
    assert sum(e["phase"] == "main" for e, seed in jobs) == 24
    assert sum(e["dataset"] == "soccernetball" for e, seed in jobs) == 4
    assert all((root / e["canonical_config"]).is_file() for e, seed in jobs)


def test_verification_is_invalidated_when_config_or_implementation_changes(tmp_path, monkeypatch):
    queue = queue_module()
    identity = {"config_sha256": "one", "implementation_sha256": {"model": "a"},
                "manifest_sha256": {"train": "b"}}
    monkeypatch.setattr(queue, "identity_and_data", lambda *a: (identity, []))
    entry = {"id": "model", "canonical_config": "model.yaml"}
    spec = {"verification": "verification.json"}
    assert not queue.readiness(entry, spec, tmp_path)["ready"]
    record = {"status": "passed", **identity, "checks": {c: True for c in queue.CHECKS}}
    (tmp_path / "verification.json").write_text(json.dumps({"experiments": {"model": record}}))
    assert queue.readiness(entry, spec, tmp_path)["ready"]
    identity["config_sha256"] = "two"
    assert not queue.readiness(entry, spec, tmp_path)["ready"]


def _recipe_root(tmp_path):
    import shutil

    root = Path(__file__).parents[3]
    shutil.copytree(root / "reproduction/e2espot", tmp_path / "reproduction/e2espot")
    destination = tmp_path / "opensportslib/configs/localization/e2espot"
    destination.mkdir(parents=True)
    for dataset in ["tennis", "fs_comp", "fs_perf", "finediving", "finegym"]:
        name = dataset + "_small_rgb.yaml"
        shutil.copyfile(root / destination.relative_to(tmp_path) / name, destination / name)
    doc = tmp_path / "docs/methods/e2espot/index.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# Manual introduction\n\n### Ablations and additional experiments\n\nOld table.\n\n## Artifact availability\n\nPreserve this.\n")
    return tmp_path


def test_reconstructed_e2e_recipes_are_registered_valid_and_idempotent(tmp_path):
    from opensportslib.apis import Config
    from tools.reproduction.build_e2espot_configs import generate

    root = _recipe_root(tmp_path)
    result = generate(root)
    assert result["recipes"] == 74
    matrix = json.loads((root / "reproduction/e2espot/matrix.json").read_text())
    recipes = [e for e in matrix["experiments"] if e["phase"] == "ablations"]
    assert len(recipes) == 74
    for entry in recipes:
        document = Config.from_file(root / entry["canonical_config"]).get_config()
        assert document["MODEL"]["metadata"]["experiment"] == entry["id"]
        assert entry["status"] == "configured-awaiting-verification"
        assert document["DATA"]["inputs"]["video"]["sampling"]["epoch_num_frames"] == 500000
        assert document["DATA"]["inputs"]["video"]["sampling"]["extract_fps"] == -1
        assert all(s["metric"] == "precise" for s in document["DATA"]["common"]["splits"].values())
        assert document["TRAIN"]["scheduler"]["num_epochs"] == document["TRAIN"]["epochs"]
    audit = json.loads((root / "reproduction/e2espot/config-provenance.json").read_text())
    assert sum(bool(r["unresolved"]) for r in audit["recipes"]) == 5
    assert all(r["verification_required"] == list(queue_module().CHECKS) for r in audit["recipes"])
    assert not (root / "outputs/e2espot/verification.json").exists()
    text = (root / "docs/methods/e2espot/index.md").read_text()
    assert text.startswith("# Manual introduction") and text.endswith("Preserve this.\n")
    assert text.count(" · [YAML]") == 74 and "<details>" not in text
    assert "#### Table 3a" in text and "#### Table 3d" in text
    assert not generate(root, check=True)["changed"]
    changed = root / recipes[0]["canonical_config"]
    changed.write_text(changed.read_text() + "# local change\n")
    result = generate(root, check=True)
    assert recipes[0]["canonical_config"] in result["changed"]
    assert changed.read_text().endswith("# local change\n")


@pytest.mark.parametrize("experiment,length,height,head,nms,epochs,dilation", [
    ("tennis_length_8", 8, 224, "gru", 1, 50, 0),
    ("tennis_length_250", 250, 224, "gru", 0, 50, 0),
    ("finediving_length_50", 50, 256, "gru", 0, 50, 0),
    ("fs_comp_no_gsm_no_gru", 100, 224, "", 1, 50, 1),
    ("finegym_resolution_112", 100, 112, "gru", 1, 100, 0),
    ("fs_perf_head_multiscale_gru", 100, 224, "gru_star", 1, 50, 1),
])
def test_e2e_recipe_translation_preserves_paper_sampling_and_postprocessing(
    experiment, length, height, head, nms, epochs, dilation
):
    from tools.reproduction.build_e2espot_configs import build_recipe

    root = Path(__file__).parents[3]
    matrix = json.loads((root / "reproduction/e2espot/matrix.json").read_text())
    entry = next(e for e in matrix["experiments"] if e["id"] == experiment)
    doc, _ = build_recipe(entry, root)
    video, splits = doc["DATA"]["inputs"]["video"], doc["DATA"]["common"]["splits"]
    assert video["sampling"]["clip_len"] == length
    assert video["transform"]["resize"]["height"] == height
    assert video["params"]["dilate_len"] == dilation
    assert doc["MODEL"]["components"]["task_head"]["params"]["type"] == head
    assert splits["test"]["overlap_len"] == length // 2
    assert splits["test"]["nms_window"] == nms
    assert splits["valid_data_frames"]["overlap_len"] == 0
    assert splits["valid_data_frames"]["dataloader"]["batch_size"] == 4
    assert splits["train"]["dataloader"]["batch_size"] == 8
    assert doc["TRAIN"]["epochs"] == epochs
    assert doc["TRAIN"]["execution"]["start_valid_epoch"] == epochs - 20
    assert doc["TRAIN"]["optimizer"]["lr"] == .001
    assert doc["TRAIN"]["scheduler"]["warm_up_epochs"] == 3


def test_e2e_recipe_builder_rejects_changed_reference_and_unknown_options(tmp_path):
    from tools.reproduction.build_e2espot_configs import build_recipe

    root = _recipe_root(tmp_path)
    matrix = json.loads((root / "reproduction/e2espot/matrix.json").read_text())
    entry = next(e for e in matrix["experiments"] if e["id"] == "tennis_length_25")
    original = dict(entry["changes"])
    entry["changes"]["unreviewed_option"] = True
    with pytest.raises(ValueError, match="Unaudited"):
        build_recipe(entry, root)
    entry["changes"] = {"clip_len": 16}
    with pytest.raises(ValueError, match="disagree with paper"):
        build_recipe(entry, root)
    entry["changes"] = original
    reference = root / entry["source_config"]
    reference.write_text(reference.read_text() + "\n")
    with pytest.raises(ValueError, match="Pinned author config changed"):
        build_recipe(entry, root)
