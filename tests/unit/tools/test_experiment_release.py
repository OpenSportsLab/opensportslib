"""Offline release and artifact-publication contracts."""

import gzip
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.slurm import experiment_release as release
from tools.slurm.experiment_io import ROOT, config_document, digest, read_json, write_json


@pytest.mark.parametrize("state_key", ["model_state_dict", "state_dict"])
def test_portable_model_export_reloads_through_localization_api(tmp_path, state_key):
    import torch
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.models.builder import build_model

    document = config_document(ROOT / "opensportslib/configs/localization/feature-pooling/soccernet_netvlad_resnet_pca512.yaml")
    document["SYSTEM"]["device"] = "cpu"
    model = build_model(dict_to_namespace(document), device=torch.device("cpu"))
    output = tmp_path / "run"
    output.mkdir()
    checkpoint = output / "best.pt"
    torch.save({state_key: model.state_dict(), "optimizer_state_dict": {"private": True}}, checkpoint)
    write_json(output / "recipe.json", document)
    write_json(output / "results.json", {"status": "completed", "checkpoint": str(checkpoint),
                                        "checkpoint_sha256": digest(checkpoint)})
    bundle = tmp_path / "release"
    receipt = release.export_model(output, bundle)
    assert receipt["model_sha256"] == digest(bundle / "model.pth")
    assert set(torch.load(bundle / "model.pth", weights_only=True)) == {"model_state_dict"}
    assert (bundle / "training-config.yaml").is_file()
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum changed"):
        release.export_model(output, bundle)


def test_evidence_archive_keeps_json_and_lossless_logs_without_weights_or_source(tmp_path):
    output, archive = tmp_path / "run", tmp_path / "evidence"
    output.mkdir()
    console = b"epoch 1 training loss=0.123456789\n"
    (output / "training.log").write_bytes(console)
    (output / "best.pt").write_bytes(b"private optimizer state")
    (output / "source.tar.gz").write_bytes(b"unpublished code")
    (output / ".env").write_text("private")
    write_json(output / "first_epoch.json", {"kind": "train", "metrics": {"train_loss": .123456789}})
    logs = release.archive_evidence(output, archive, {"status": "completed"})
    assert read_json(archive / "first_epoch.json")["metrics"]["train_loss"] == .123456789
    assert gzip.decompress((archive / logs["training.log"][0]["path"]).read_bytes()) == console
    assert not any((archive / name).exists() for name in ("best.pt", ".env", "source.tar.gz"))


def test_upload_uses_osl_tool_explicit_allowlist_and_immutable_urls(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "README.md").write_text("# Documented model version\n")
    commands = []
    monkeypatch.setattr(release.subprocess, "run", lambda args, **kwargs: commands.append(args))
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda *args, **kwargs: SimpleNamespace(sha="immutable-commit")))
    receipt = release.upload_bundle(tmp_path, "OpenSportsLab/OSL-loc-NetVLAD", "experiment-seed-1-attempt")
    assert commands[0][1].endswith("tools/upload/upload_model_hf.py")
    assert "source.tar.gz" not in commands[0]
    assert "--allow-pattern" in commands[0]
    assert receipt["model_url"].endswith("/resolve/immutable-commit/model.pth")
    assert receipt["config_url"].endswith("/resolve/immutable-commit/config.yaml")


def test_publication_is_idempotent_and_verifications_never_replace_models(tmp_path, monkeypatch):
    from tools.slurm.queue_experiments import attempt_directory

    campaign = {"output_root": str(tmp_path), "publication": {
        "enabled": True, "repositories": {"netvlad": "OpenSportsLab/OSL-loc-NetVLAD"},
        "github": {"repository": "OpenSportsLab/opensportslib", "mode": "archive"}}}
    job = {"algorithm": "netvlad", "experiment": "example", "seed": 1,
           "attempt": "attempt", "key": "netvlad/example/seed-1", "mode": "train",
           "datasets": ["features"], "entry": {"dataset": "soccernet", "pooling": "NetVLAD", "feature": "resnet_pca512"}}
    session = tmp_path / "session"
    output = attempt_directory(campaign, job)
    write_json(output / "results.json", {"status": "completed", "checkpoint_sha256": "weights", "metrics": {"mAP": .5}})
    write_json(output / "first_epoch.json", {"kind": "train"})
    write_json(output / "experiment.json", {"seed": 1})
    write_json(session / "outcomes/0.json", {"status": "completed"})
    uploads = []

    def export(output, bundle):
        bundle.mkdir(parents=True, exist_ok=True)
        return {"training_checkpoint_sha256": "weights"}

    monkeypatch.setattr(release, "export_model", export)
    monkeypatch.setattr(release, "upload_bundle", lambda *args: uploads.append(args) or {"commit": "published", "repo": "OpenSportsLab/OSL-loc-NetVLAD", "version_url": "https://huggingface.co/example/tree/published", "model_url": "https://huggingface.co/example/resolve/published/model.pth", "config_url": "https://huggingface.co/example/resolve/published/config.yaml"})
    from tools.slurm import model_cards
    from tools.slurm import prediction_exports
    monkeypatch.setattr(model_cards, "sync_version_card", lambda manifest, job, output, receipt: receipt)
    monkeypatch.setattr(prediction_exports, "publish_predictions", lambda job, output, receipt: receipt)
    manifest = {"campaign": campaign, "jobs": [job]}
    result = release.publish_campaign(manifest, session)
    assert len(uploads) == 1 and not result["failures"]
    assert result["github"]["status"] == "pending_chat_publication"
    assert len(release.publish_campaign(manifest, session)["runs"]) == 1 and len(uploads) == 1
    assert not result["runs"][0]["first_epoch_equality_proves_full_run"]
    write_json(session / "outcomes/0.json", {"status": "verification_passed"})
    job["mode"] = "verify"
    release.publish_campaign(manifest, session)
    assert len(uploads) == 1
    assert release.version_for(job) == job["experiment"]
    assert release.version_for(job) != release.version_for({**job, "experiment": "another"})


def test_blocked_campaign_retains_blocked_evidence_without_publishing_weights(tmp_path):
    campaign = {"output_root": str(tmp_path), "publication": {
        "enabled": True, "github": {"repository": "OpenSportsLab/opensportslib", "mode": "archive"}}}
    job = {"algorithm": "tdeed", "experiment": "blocked", "seed": 1, "key": "blocked",
           "datasets": ["finegym"], "entry": {}}
    session = tmp_path / "session"
    write_json(session / "readiness.json", {"ready": False, "failures": {"finegym": "source incompatible"}})
    result = release.publish_campaign({"campaign": campaign, "jobs": [job]}, session)
    assert result["runs"][0]["status"] == "blocked"
    assert "huggingface" not in result["runs"][0]


def test_model_card_uses_recorded_recipe_and_protocol_without_claiming_paper_reproduction(tmp_path):
    from tools.slurm import model_cards
    document = config_document(ROOT / "opensportslib/configs/localization/feature-pooling/soccernet_netvlad_baidu.yaml")
    write_json(tmp_path / "recipe.json", document)
    write_json(tmp_path / "results.json", {"metrics": {"loose": {"a_mAP": .7081117347574467}}})
    write_json(tmp_path / "history.json", [{"epoch": 0}])
    write_json(tmp_path / "first_epoch.json", {"metrics": {"train_loss": .12345678901234567, "valid_loss": .2}})
    write_json(tmp_path / "experiment.json", {"gpu": "evaluation GPU", "completed_training": {
        "experiment": {"gpu": "original training GPU", "packages": {"torch": "recorded-version"}}, "output": "/original"}})
    campaign = {"output_root": str(tmp_path), "publication": {"repositories": {"netvlad": "owner/models"}},
                "datasets": {"features": {"source": {"repo": "owner/data", "revision": "fixed-data-sha"},
                             "feature_dim": 8576, "framerate": 1, "split_counts": {"train": 600}}}}
    job = {"algorithm": "netvlad", "experiment": "baidu", "seed": 1, "attempt": "attempt",
           "datasets": ["features"], "entry": {"pooling": "NetVLAD", "feature": "baidu",
                                                 "recipe_scope": "controlled extension"}}
    card = model_cards.version_card({"campaign": campaign}, job, tmp_path)
    assert "8576 dimensions at 1 Hz" in card
    assert "fixed-data-sha" in card and "70.8112" in card
    assert "original training GPU" in card and "recorded-version" in card
    assert "original training GPU" in card and "evaluation GPU" not in card
    assert "0.12345678901234566" in card
    assert "Exact paper reproduction is not established" in card
    assert "revision='baidu'" in card and "model.update_config(data=" in card
    assert "Raw operational logs are retained by the experiment operator" in card
    assert str(tmp_path) not in card and "/original" not in card
    assert "first_epoch.json" in card and "model.save_predictions" in card


def test_catalog_preserves_manual_content_and_updates_each_version_once():
    from tools.slurm import model_cards
    entry = {"card_url": "https://example/card", "dataset": "data", "seed": 1, "scope": "ablation",
             "scores": "loose: 50%", "model_url": "https://example/weights", "config_url": "https://example/config"}
    original = "---\nlicense: agpl-3.0\n---\n# Maintained overview\n\nCustom citations.\n"
    rendered = model_cards.catalog_card(original, "owner/models", {"version1": entry})
    assert rendered.startswith(original.rstrip()) and "Custom citations." in rendered
    rendered = model_cards.catalog_card(rendered, "owner/models", {"version1": entry, "version2": entry})
    assert rendered.count("[version1]") == 1 and rendered.count("[version2]") == 1
    assert rendered.count(model_cards.START) == 1


def test_e2e_publication_keeps_paper_studies_and_native_postprocessing(tmp_path):
    from tools.slurm import model_cards, dataset_cards
    entries, runs = {}, []
    for suffix, table in [("small_rgb", "2e"), ("big_rgb", "3e"), ("length_8", "3a"), ("no_gru", "3b"), ("resolution_112", "3c"), ("head_mstcn", "3d")]:
        experiment = "tennis_" + suffix
        document = config_document(ROOT / f"opensportslib/configs/localization/e2espot/{experiment}.yaml")
        scores = {"none": {"tolerances": {"1": {"mAP": .5}, "2": {"mAP": .6}}},
                  "nms": {"tolerances": {"1": {"mAP": .7}, "2": {"mAP": .8}}}}
        write_json(tmp_path / "recipe.json", document)
        write_json(tmp_path / "results.json", {"metrics": scores})
        receipt = {"version_url": f"https://example/{experiment}", "model_url": f"https://example/{experiment}/model.pth",
                   "config_url": f"https://example/{experiment}/config.yaml", "predictions": {"url": f"https://example/{experiment}/predictions.json"}}
        job = {"algorithm": "e2espot", "experiment": experiment, "seed": 1, "entry": {"paper_table": table}}
        entries[experiment] = model_cards.catalog_entry({}, job, tmp_path, receipt)
        runs.append({"method": "e2espot", "experiment": experiment, "dataset": "tennis", "seed": 1,
                     "status": "completed", "results": {"metrics": scores}, "recipe": document, "huggingface": receipt})
    rendered = model_cards.catalog_card("# Manual citation\n", "owner/OSL-loc-E2ESpot", entries)
    assert rendered.startswith("# Manual citation")
    assert all(f"Table 3{part}:" in rendered for part in "abcd")
    assert "Spotting Temporally Precise, Fine-Grained Events in Video" in rendered
    assert all(f"({e['model_url']})" in rendered for e in entries.values())
    assert "<details" not in rendered and "<summary" not in rendered
    spec = {"title": "Tennis", "benchmarks": [{"dataset": "tennis", "title": "Tennis", "metrics": "pes"}]}
    text = dataset_cards.render(spec, {"runs": runs})
    assert "Predictions (OSL JSON)" in text and "E2E-Spot Table 3a" in text
    assert "50.00 / 80.00" in text  # Table 2e's raw ±1 / NMS ±2.
    assert "remains blocked" not in text
    assert dataset_cards.paper_values(runs[2], "pes") == [95.8, None]


def test_tdeed_catalog_follows_paper_studies_and_keeps_every_version():
    from tools.slurm import model_cards
    matrix = read_json(ROOT / "reproduction/tdeed/matrix.json")["experiments"]
    entries = {}
    for job in matrix:
        revision = job["id"]
        entries[revision] = {"experiment": revision, "dataset": job["dataset"], "group": job["group"],
                             "seed": 1, "scope": job["recipe_scope"], "scores": "soft_nms mAP, ±1 frames: 12.3456%",
                             "card_url": f"https://example/{revision}/README.md",
                             "model_url": f"https://example/{revision}/model.pth",
                             "config_url": f"https://example/{revision}/config.yaml"}
    for revision, source in (("v1-finediving-small-seed1", "FineDiving_small"),
                             ("unclassified-future-study", "FineDiving_small"),
                             ("fs_comp_plain_gru-seed2", "fs_comp_plain_gru")):
        entries[revision] = {**entries[source], "card_url": f"https://example/{revision}/README.md",
                             "model_url": f"https://example/{revision}/model.pth",
                             "config_url": f"https://example/{revision}/config.yaml"}
    entries["unclassified-future-study"].update(experiment="unclassified", group=None)
    entries["fs_comp_plain_gru-seed2"]["seed"] = 2
    original = "# Maintained text\n\nLicense and attribution.\n"
    rendered = model_cards.catalog_card(original, "owner/OSL-loc-TDEED", entries)
    assert rendered.startswith(original)
    assert rendered.index("Table 1:") < rendered.index("Table 2:") < rendered.index("Table 5(a):")
    assert rendered.index("Table 5(b):") < rendered.index("Table 6(a):") < rendered.index("Table 6(e):")
    assert "| Variant | FS-Comp | FineDiving |" in rendered
    assert all(tag not in rendered for tag in ("<details", "</details", "<summary", "</summary"))
    assert "### Paper references" in rendered and "Artur Xarles, Sergio Escalera" in rendered
    assert "T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting" in rendered
    assert "CVPR Workshops, 2024" in rendered and "extended manuscript [1]" in rendered
    assert "GRU, seed 1" in rendered and "GRU, seed 2" in rendered
    assert "Historical releases" in rendered and "Other published experiments" in rendered
    assert "### Historical releases" in rendered.split("v1-finediving-small-seed1")[0]
    for entry in entries.values():
        assert rendered.count(f"({entry['card_url']})") == 1
        assert rendered.count(f"({entry['model_url']})") == 1
        assert rendered.count(f"({entry['config_url']})") == 1
    assert model_cards.catalog_card(rendered, "owner/OSL-loc-TDEED", entries) == rendered


def test_catalog_records_all_postprocessors_and_uses_the_named_ablation_score(tmp_path):
    from tools.slurm import model_cards
    write_json(tmp_path / "recipe.json", {"DATA": {"common": {"dataset_name": "fs_comp"}}})
    write_json(tmp_path / "results.json", {"metrics": {
        "nms": {"tolerances": {"1": {"mAP": .123456789}}},
        "soft_nms": {"tolerances": {"1": {"mAP": .87654321}}}}})
    job = {"experiment": "fs_comp_nms", "seed": 1, "entry": {"recipe_scope": "controlled-ablation"}}
    receipt = {"version_url": "https://example/card", "model_url": "https://example/weights",
               "config_url": "https://example/config"}
    entry = model_cards.catalog_entry({}, job, tmp_path, receipt)
    assert entry["score_values"]["nms mAP, ±1 frames"] == .123456789 * 100
    rendered = model_cards.catalog_card("", "owner/OSL-loc-TDEED", {"fs_comp_nms": entry})
    assert "| NMS | [12.35]" in rendered
    assert "87.65" not in rendered
    # Older flattened catalogs remain readable without relabeling their Soft-NMS score as NMS.
    entry.pop("score_values")
    rendered = model_cards.catalog_card("", "owner/OSL-loc-TDEED", {"fs_comp_nms": entry})
    assert "| NMS | [—]" in rendered and "87.65" not in rendered


def test_tdeed_catalog_handles_unrecorded_metrics_without_inventing_a_score(tmp_path):
    from tools.slurm import model_cards
    write_json(tmp_path / "results.json", {"metrics": None})
    write_json(tmp_path / "recipe.json", {"DATA": {"common": {"dataset_name": "soccernet"}}})
    job = {"experiment": "SoccerNet_small", "seed": 1, "entry": {}}
    receipt = {"version_url": "https://example/card", "model_url": "https://example/weights",
               "config_url": "https://example/config"}
    entry = model_cards.catalog_entry({}, job, tmp_path, receipt)
    rendered = model_cards.catalog_card("", "owner/OSL-loc-TDEED", {"SoccerNet_small": entry})
    assert "| [200MF (released code), seed 1](https://example/card) | — | — |" in rendered
    assert "numeric value was not recorded" in rendered


def test_readme_refresh_preserves_weight_commit_and_only_uploads_documentation(tmp_path, monkeypatch):
    from tools.slurm import model_cards
    campaign = {"output_root": str(tmp_path), "publication": {"repositories": {"netvlad": "owner/models"}}}
    job = {"algorithm": "netvlad", "experiment": "example", "seed": 1, "entry": {}}
    receipt = {"repo": "owner/models", "revision": "example", "commit": "weight-commit",
               "model_url": "original-weight-url", "config_url": "original-config-url"}
    uploads, indexes = [], []
    monkeypatch.setattr(model_cards, "upload_documents", lambda folder, repo, revision, files:
                        uploads.append((revision, files)) or SimpleNamespace(sha="docs-commit"))
    monkeypatch.setattr(model_cards, "sync_catalog", lambda *args: indexes.append(args))
    updated = model_cards.sync_version_card({"campaign": campaign}, job, tmp_path, receipt)
    assert uploads == [("example", ["README.md"])]
    assert updated["commit"] == "weight-commit" and updated["model_url"] == "original-weight-url"
    assert updated["readme_commit"] == "docs-commit"
    assert read_json(tmp_path / "publication.json") == updated
    assert model_cards.sync_version_card({"campaign": campaign}, job, tmp_path, updated) == updated
    assert len(uploads) == 1 and len(indexes) == 2


def test_legacy_version_card_pins_original_artifacts_and_does_not_link_missing_files(tmp_path):
    from tools.slurm import model_cards
    campaign = {"output_root": str(tmp_path), "publication": {"repositories": {"tdeed": "owner/models"}}}
    job = {"algorithm": "tdeed", "experiment": "FineDiving_small", "seed": 1, "entry": {},
           "legacy_release": True, "hub_revision": "v1-release", "hub_commit": "original-tag-commit"}
    card = model_cards.version_card({"campaign": campaign}, job, tmp_path)
    assert "https://huggingface.co/owner/models/resolve/original-tag-commit/model.pth" in card
    assert "revision='v1-release'" in card
    assert "[training-config.yaml]" not in card and "[first_epoch.json]" not in card
    assert "Complete launch provenance" in card


def test_nested_soccernet_scores_are_preserved_in_model_and_dataset_cards():
    from tools.slurm import dataset_cards, model_cards
    metrics = {"soft_nms": {"tight": {"a_mAP": .1234}, "loose": {"a_mAP": .5678}},
               "nms": {"tight": {"a_mAP": .1}, "loose": {"a_mAP": .5}}}
    rows = dict(model_cards.metric_rows(metrics))
    assert rows["soft_nms tight average-mAP"] == .1234 * 100
    assert model_cards.catalog_score({"score_values": rows}, "tight average-mAP") == "12.34"
    record = {"experiment": "SoccerNet_small", "results": {"metrics": metrics}}
    assert dataset_cards.values(record, "soccer") == [.1234, .5678]
    record["experiment"] = "finediving_nms"
    record["results"]["metrics"] = {"nms": {"tolerances": {"1": {"mAP": .4}}},
                                    "soft_nms": {"tolerances": {"1": {"mAP": .8}}}}
    assert dataset_cards.values(record, "pes") == [.4, None]


def test_dataset_results_keep_published_training_when_latest_attempt_is_verification(tmp_path):
    from tools.slurm import dataset_cards
    root, workflow = tmp_path / "output", tmp_path / "workflow"
    key = "tdeed/FineDiving_small/seed-1"
    row = {"key": key, "method": "tdeed", "experiment": "FineDiving_small", "dataset": "finediving", "seed": 1,
           "status": "awaiting_data_and_preflight"}
    write_json(workflow / "catalog.json", {"experiments": [row]})
    campaigns = {}
    for number, mode, status in ((1, "train", "completed"), (2, "verify", "verification_mismatch")):
        session = tmp_path / f"session-{number}"
        campaigns[str(number)] = str(session)
        job = {"key": key, "algorithm": "tdeed", "experiment": "FineDiving_small", "seed": 1,
               "attempt": str(number), "mode": mode, "entry": {}, "identity": {"seed": 1}}
        write_json(session / "manifest.json", {"created_utc": str(number), "campaign": {"output_root": str(root)}, "jobs": [job]})
        write_json(session / "outcomes/0.json", {"status": status})
        if mode == "train":
            output = root / "runs/tdeed/FineDiving_small/seed-1/attempts/1"
            write_json(output / "results.json", {"status": "completed", "metrics": {"soft_nms": {"tolerances": {"1": {"mAP": .55}}}}})
            write_json(output / "publication.json", {"status": "published", "model_url": "fixed-model-url"})
    state_path = workflow / "state.json"
    write_json(state_path, {"campaign": {"output_root": str(root)}, "campaigns": campaigns})
    result = dataset_cards.collect_runs(state_path, {})
    assert result["counts"] == {"completed": 1}
    assert result["runs"][0]["verification_status"] == "verification_mismatch"
    assert result["runs"][0]["huggingface"]["model_url"] == "fixed-model-url"
    assert dataset_cards.values(result["runs"][0], "pes") == [.55, None]


def test_dataset_tables_keep_paper_and_current_results_distinct_and_preserve_manual_docs(tmp_path):
    from tools.slurm import dataset_cards
    rows = [{"key": "pending", "method": "tdeed", "experiment": "SoccerNet_big", "dataset": "soccernet",
             "seed": 1, "status": "queued", "slurm_job_id": "123_0"},
            {"key": "completed", "method": "netvlad", "experiment": "soccernet_netvlad_resnet_pca512",
             "dataset": "soccernet_resnet_pca512", "seed": 1, "status": "completed",
             "results": {"metrics": {"tight": {"a_mAP": .12}, "loose": {"a_mAP": .45}}},
             "huggingface": {"version_url": "https://example/model", "model_url": "https://example/fixed/model.pth",
                             "config_url": "https://example/fixed/config.yaml",
                             "predictions": {"url": "https://example/prediction-commit/predictions/named.osl.json"}}}]
    spec = {"title": "SoccerNet", "benchmarks": [{"dataset": "soccernet", "title": "RGB", "metrics": "soccer"},
                                                {"dataset": "soccernet_resnet_pca512", "title": "PCA512", "metrics": "soccer"}]}
    block = dataset_cards.render(spec, {"runs": rows})
    assert "63.42 / 74.97" in block and "— / 48.40" in block and "12.00 / 45.00" in block
    assert "(queued)" in block and "Evidence / status" not in block
    assert "Predictions (OSL JSON)" in block and "prediction-commit/predictions/named.osl.json" in block
    assert "fixed/results.json" in block and "five-seed means" in block
    assert "<details" not in block and "<summary" not in block
    path = tmp_path / "index.md"
    path.write_text("# Manual dataset\n\nPinned media and licensing.\n\n## Leaderboard\n\nOutdated table.\n\n"
                    "## Artifact availability\n\nOutdated artifact claim.\n\n## Related classification view\n\nKeep this.\n")
    dataset_cards.update_docs(path, block)
    text = path.read_text()
    assert "Pinned media and licensing." in text and "Keep this." in text
    assert "Outdated" not in text
    dataset_cards.update_docs(path, block)
    assert path.read_text() == text
    assert dataset_cards.replace_block("---\nlicense: original\n---\n# Original card", block).startswith("---\nlicense: original\n---")


@pytest.mark.parametrize("change_media", [False, True])
def test_dataset_readme_commit_preserves_data_and_access(tmp_path, monkeypatch, change_media):
    import huggingface_hub
    from tools.slurm import dataset_cards
    before_file, after_file = tmp_path / "before.md", tmp_path / "after.md"
    before_file.write_text("---\nlicense: original\n---\n# Existing dataset\n")
    old = SimpleNamespace(sha="old", private=False, gated="manual", siblings=[
        SimpleNamespace(rfilename="README.md", blob_id="readme-old", lfs=None),
        SimpleNamespace(rfilename="train.json", blob_id="data-old", lfs=None)])
    new = SimpleNamespace(sha="new", private=False, gated="manual", siblings=[
        SimpleNamespace(rfilename="README.md", blob_id="readme-new", lfs=None),
        SimpleNamespace(rfilename="train.json", blob_id="data-changed" if change_media else "data-old", lfs=None)])
    calls = []

    def commit(**kwargs):
        assert kwargs["parent_commit"] == "old" and kwargs["repo_type"] == "dataset"
        assert len(kwargs["operations"]) == 1 and kwargs["operations"][0].path_in_repo == "README.md"
        after_file.write_text(Path(kwargs["operations"][0].path_or_fileobj).read_text())
        calls.append(kwargs)
        return SimpleNamespace(oid="new")

    api = SimpleNamespace(dataset_info=lambda repo, revision, **kw: old if revision == "main" else new,
                          create_commit=commit)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, revision, **kw:
                        str(before_file if revision == "old" else after_file))
    (tmp_path / "dataset.md").write_text(dataset_cards.START + "\n## Benchmark results\n\nMeasured.\n" + dataset_cards.END + "\n")
    spec = {"dataset": {"repositories": ["OpenSportsLab/example"]}}
    if change_media:
        with pytest.raises(RuntimeError, match="Non-documentation content or access changed"):
            dataset_cards.publish(spec, tmp_path)
    else:
        receipt = dataset_cards.publish(spec, tmp_path)
        assert receipt[0]["data_and_access_unchanged"]
        assert after_file.read_text().startswith(before_file.read_text().rstrip())
    assert len(calls) == 1


def _saved_prediction_run(tmp_path):
    identity = {"seed": 1, "config_sha256": "recipe-sha"}
    job = {"algorithm": "tdeed", "experiment": "fs_comp_length_25", "seed": 1, "mode": "train", "identity": identity,
           "entry": {"dataset": "fs_comp"}, "preflight": {"splits": {"test": {"videos": 1}}}}
    receipt = {"status": "published", "repo": "OpenSportsLab/models", "revision": "fs_comp_length_25", "commit": "weight-commit",
               "training_checkpoint_sha256": "checkpoint-sha", "model_url": "https://example/weight-commit/model.pth",
               "config_url": "https://example/weight-commit/config.yaml"}
    write_json(tmp_path / "experiment.json", {"kind": "train", "identity": identity})
    write_json(tmp_path / "results.json", {"status": "completed", "checkpoint_sha256": "checkpoint-sha", "identity": identity})
    write_json(tmp_path / "recipe.json", {"DATA": {"common": {"dataset_name": "fs_comp", "classes": ["jump"]}},
                                          "TRAIN": {"selection": {"postprocessing": "soft_nms"}}})
    write_json(tmp_path / "publication.json", receipt)
    write_json(tmp_path / "predictions.json", {"version": "2.0", "task": "localization", "data": [
        {"id": "performance", "inputs": [{"type": "video", "path": "test.mkv", "fps": 25}],
         "metadata": {"source_start_frame": 100, "source_stride": 2},
         "events": [{"head": "action", "label": "jump", "position_ms": 80, "confidence": .875}]}]})
    return job, receipt


@pytest.mark.parametrize("task", ["localization", "action_spotting"])
def test_prediction_filename_and_validation_preserve_original_osl_manifest(tmp_path, task):
    from tools.slurm import prediction_exports
    job, _ = _saved_prediction_run(tmp_path)
    document = read_json(tmp_path / "predictions.json")
    document["task"] = task
    write_json(tmp_path / "predictions.json", document)
    before = (tmp_path / "predictions.json").read_bytes()
    result = prediction_exports.descriptor(job, tmp_path)
    assert result["path"] == "predictions/tdeed__fs_comp__fs_comp_length_25__seed-1__test__soft-nms.osl.json"
    assert result["sha256"] == digest(tmp_path / "predictions.json")
    assert result["samples"] == result["events"] == 1
    assert result["task"] == task
    assert (tmp_path / "predictions.json").read_bytes() == before


@pytest.mark.parametrize("invalid", ["version", "duplicate", "count", "confidence", "identity", "verify", "seed"])
def test_prediction_upload_validation_rejects_incomplete_or_mismatched_runs(tmp_path, invalid):
    from tools.slurm import prediction_exports
    job, _ = _saved_prediction_run(tmp_path)
    document = read_json(tmp_path / "predictions.json")
    if invalid == "version":
        document["version"] = "1.0"
    elif invalid == "duplicate":
        document["data"].append(document["data"][0])
    elif invalid == "count":
        job["preflight"]["splits"]["test"]["videos"] = 2
    elif invalid == "confidence":
        document["data"][0]["events"][0]["confidence"] = 1.25
    elif invalid == "identity":
        job["identity"] = {"seed": 2}
    elif invalid == "verify":
        job["mode"] = "verify"
    elif invalid == "seed":
        job["seed"] = 2
    write_json(tmp_path / "predictions.json", document)
    with pytest.raises(ValueError):
        prediction_exports.descriptor(job, tmp_path)


@pytest.mark.parametrize("lfs", [False, True, "wildcard"])
def test_prediction_upload_uses_osl_tool_verifies_remote_bytes_and_is_idempotent(tmp_path, monkeypatch, lfs):
    import huggingface_hub
    from tools.slurm import prediction_exports
    job, receipt = _saved_prediction_run(tmp_path)
    original_bytes = (tmp_path / "predictions.json").read_bytes()
    description = prediction_exports.descriptor(job, tmp_path)
    siblings = [SimpleNamespace(rfilename="model.pth", blob_id="model-blob", lfs=None),
                SimpleNamespace(rfilename="config.yaml", blob_id="config-blob", lfs=None),
                SimpleNamespace(rfilename=".gitattributes", blob_id="attributes-old", lfs=None)]
    original = SimpleNamespace(sha="weight-commit", private=True, siblings=siblings)
    current = [original]
    commands = []
    old_attrs, new_attrs = tmp_path / "old-attributes", tmp_path / "new-attributes"
    old_attrs.write_text("*.pth filter=lfs diff=lfs merge=lfs -text\n")
    pattern = "*.json" if lfs == "wildcard" else description["path"]
    new_attrs.write_text(old_attrs.read_text() + pattern + " filter=lfs diff=lfs merge=lfs -text\n")

    def upload(command, **kwargs):
        assert command[1].endswith("tools/upload/upload_model_hf.py") and command[2] == "file"
        assert command[command.index("--path-in-repo") + 1] == description["path"]
        assert command[command.index("--file-path") + 1] == str(tmp_path / "predictions.json")
        commands.append(command)
        tracked = [*siblings[:2], SimpleNamespace(rfilename=".gitattributes", blob_id="attributes-new", lfs=None)] if lfs else siblings
        current[0] = SimpleNamespace(sha="prediction-commit", private=True, siblings=[*tracked,
            SimpleNamespace(rfilename=description["path"], blob_id=description["git_blob_sha1"],
                            lfs=SimpleNamespace(sha256=description["sha256"]) if lfs else None)])
        return SimpleNamespace(returncode=0, stdout="Uploaded")

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda repo, revision, **kwargs: original if revision == "weight-commit" else current[0]))
    monkeypatch.setattr(prediction_exports.subprocess, "run", upload)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, file, revision:
                        str(old_attrs if revision == "weight-commit" else new_attrs))
    if lfs == "wildcard":
        with pytest.raises(RuntimeError, match="Unexpected LFS tracking changes"):
            prediction_exports.publish_predictions(job, tmp_path, receipt)
        assert "predictions" not in read_json(tmp_path / "publication.json")
        assert (tmp_path / "predictions.json").read_bytes() == original_bytes
        return
    result = prediction_exports.publish_predictions(job, tmp_path, receipt)
    assert result["predictions"]["url"].endswith("/resolve/prediction-commit/" + description["path"])
    assert result["model_url"] == receipt["model_url"] and result["config_url"] == receipt["config_url"]
    assert result["commit"] == "weight-commit"
    current[0].sha = "later-readme-commit"
    again = prediction_exports.publish_predictions(job, tmp_path, result)
    assert again == result and len(commands) == 1
    assert (tmp_path / "predictions.json").read_bytes() == original_bytes


def test_prediction_upload_refuses_a_changed_model_configuration(tmp_path, monkeypatch):
    import huggingface_hub
    from tools.slurm import prediction_exports
    job, receipt = _saved_prediction_run(tmp_path)
    model = SimpleNamespace(rfilename="model.pth", blob_id="model", lfs=None)
    original = SimpleNamespace(siblings=[model, SimpleNamespace(rfilename="config.yaml", blob_id="old", lfs=None)])
    changed = SimpleNamespace(siblings=[model, SimpleNamespace(rfilename="config.yaml", blob_id="different", lfs=None)])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda repo, revision, **kwargs: original if revision == "weight-commit" else changed))
    with pytest.raises(ValueError, match="config.yaml no longer matches"):
        prediction_exports.publish_predictions(job, tmp_path, receipt)
    assert "predictions" not in read_json(tmp_path / "publication.json")


def test_public_evidence_preserves_scientific_values_and_excludes_operational_fields(tmp_path):
    import json
    from tools.reproduction.public_evidence import public_recipe, public_run, write_public_training, assert_public
    recipe = config_document(ROOT / "opensportslib/configs/localization/e2espot/tennis_small_rgb.yaml")
    recipe["SYSTEM"]["paths"]["save_dir"] = "/home/operator/private/run"
    precise = .12345678901234567
    result = {"status": "completed", "seed": 1, "checkpoint": "/home/operator/private/best.pt",
              "checkpoint_sha256": "immutable-weights", "metrics": {"none": {"tolerances": {"1": {"mAP": precise}}}}}
    row = {"key": "e2espot/example/seed-1", "method": "e2espot", "experiment": "example", "dataset": "tennis", "seed": 1,
           "status": "completed", "slurm_job_id": "private-job", "output": "/home/operator/private/run",
           "recipe": recipe, "results": result, "huggingface": {"commit": "immutable", "model_url": "https://example/weights",
           "config_url": "https://example/config", "predictions": {"url": "https://example/predictions", "sha256": "original-json"}}}
    clean = public_run(row)
    assert clean["results"]["metrics"] == result["metrics"]
    assert clean["huggingface"]["predictions"] == row["huggingface"]["predictions"]
    assert "checkpoint" not in clean["results"] and "slurm_job_id" not in clean
    assert "/home/operator" not in json.dumps(clean)
    assert clean["recipe"]["TRAIN"] == recipe["TRAIN"]
    source = tmp_path / "raw"
    write_json(source / "first_epoch.json", {"kind": "train", "metrics": {"train_loss": precise, "valid_loss": .5}, "path": "/private"})
    write_json(source / "history.json", [{"epoch": 0, "train_loss": precise, "valid_loss": .5, "job_id": "private-job"}])
    original = (source / "history.json").read_bytes()
    write_public_training(source, tmp_path / "public")
    assert read_json(tmp_path / "public/history.json")[0]["train_loss"] == precise
    assert (source / "history.json").read_bytes() == original
    with pytest.raises(ValueError, match="Operational field"):
        assert_public({"job_id": "private-job"})
    with pytest.raises(ValueError, match="machine-specific"):
        assert_public({"message": "/home/operator/private"})


def test_release_catalog_appends_methods_without_replacing_immutable_measurements(tmp_path):
    from tools.reproduction.release_catalog import add_release, load_catalog
    def row(method, commit, value):
        return {"key": f"{method}/example/seed-1", "method": method, "task": "classification", "experiment": "example",
                "dataset": "future-dataset", "seed": 1, "status": "completed", "results": {"status": "completed", "metrics": {"accuracy": value}},
                "huggingface": {"repo": f"owner/{method}", "commit": commit, "model_url": f"https://example/{commit}/weights",
                                "config_url": f"https://example/{commit}/config"}}
    path = tmp_path / "index.json"
    first = add_release(path, row("first", "original", .123456789))
    add_release(path, row("next", "second", .8))
    document = load_catalog(path)
    assert len(document["runs"]) == 2 and len(document["models"]) == 2
    assert document["runs"][0] == first["runs"][0]
    with pytest.raises(ValueError, match="measured values"):
        add_release(path, row("first", "original", .9))
    assert load_catalog(path) == document


def test_publication_hold_blocks_direct_uploads_without_touching_training(tmp_path, monkeypatch):
    (tmp_path / '.publication-hold').touch()
    monkeypatch.setattr(release, 'export_model', lambda *args: pytest.fail('Held publication exported weights'))
    result = release.publish_campaign({'campaign': {'output_root': str(tmp_path), 'publication': {'enabled': True}},
                                       'jobs': []}, tmp_path / 'session')
    assert result == {'status': 'held_for_review'}
    assert not (tmp_path / 'evidence').exists()
