"""Public campaign behavior with real files and a stubbed scheduler boundary."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.slurm import queue_experiments as queue
from tools.slurm import experiment_adapters as algorithms
from tools.slurm import experiment_data as datasets
from tools.slurm.experiment_io import digest, read_json, write_json


def test_expanded_workflow_includes_catalog_blockers_and_one_seed(campaign):
    from tools.slurm.reproduce_localization import expanded_campaign

    expanded, inventory = expanded_campaign(campaign)
    jobs = queue.select_jobs(expanded)
    assert len(inventory) == len(jobs) + sum(r["status"] == "blocked" for r in inventory)
    assert {job["seed"] for job in jobs} == {1}
    assert {job["algorithm"] for job in jobs} == set(campaign["algorithms"])
    assert any(job["entry"].get("group") == "controlled-ablation" for job in jobs)
    joint = next(j for j in jobs if j["experiment"] == "SoccerNetBall_challenge1")
    assert "soccernet448" in joint["datasets"]
    assert any("private" in row.get("reason", "") for row in inventory if row["status"] == "blocked")
    assert "soccernet448" in campaign["datasets"]


def test_deferred_workflow_global_download_gate_and_consolidated_report(campaign, tmp_path, monkeypatch):
    from tools.slurm import reproduce_localization as workflow

    state = tmp_path / "workflow/state.json"
    catalog = [{"method": "tdeed", "experiment": "a", "seed": 1,
                "dataset": "finegym", "status": "awaiting_data_and_preflight"}]
    write_json(state.parent / "catalog.json", {"experiments": catalog})
    download = tmp_path / "download"
    write_json(download / "data/finegym.json", {"status": "downloaded", "coverage": {"complete": False}})
    write_json(state, {"campaign": campaign, "dataset_jobs": {
        "finegym": {"job_id": "10", "session": str(download)}}})
    monkeypatch.setattr(workflow, "launch", lambda *args: pytest.fail("Incomplete data must prevent all GPU work"))
    assert workflow.start(state) == 2
    report = read_json(state.parent / "report.json")
    assert report["counts"] == {"blocked": 1}
    assert "finegym" in report["runs"][0]["reason"]


def test_workflow_report_waits_for_gpu_reporters_and_includes_blocked_entries(campaign, tmp_path, monkeypatch):
    from tools.slurm import reproduce_localization as workflow

    state, child = tmp_path / "workflow/state.json", tmp_path / "child"
    rows = [{"method": "netvlad", "experiment": "a", "seed": 1, "dataset": "features",
             "status": "awaiting_data_and_preflight"},
            {"method": "e2espot", "experiment": "b", "seed": 1, "status": "blocked"}]
    write_json(state.parent / "catalog.json", {"experiments": rows})
    write_json(state, {"campaign": campaign, "campaigns": {"netvlad/features": str(child)}})
    write_json(child / "gpu_submission.json", {"reporter": "20"})
    monkeypatch.setattr(workflow, "active_jobs", lambda jobs: {"20"})
    calls = []
    monkeypatch.setattr(workflow, "submit_control", lambda *args: calls.append(args) or "30")
    assert workflow.collect(state) == 0
    assert calls[0][-1] == {"20"} and read_json(state)["final_reporter"] == "30"
    monkeypatch.setattr(workflow, "active_jobs", lambda jobs: set())
    write_json(child / "publication.json", {"archive": "/archive", "runs": [
        {"method": "netvlad", "experiment": "a", "seed": 1, "status": "completed",
         "huggingface": {"commit": "immutable"}}]})
    assert workflow.collect(state, final=True) == 0
    report = read_json(state.parent / "report.json")
    assert report["counts"] == {"blocked": 1, "completed": 1}
    assert report["runs"][0]["huggingface"]["commit"] == "immutable"


def test_workflow_dispatch_tracks_existing_partial_submissions(campaign, tmp_path, monkeypatch):
    from tools.slurm import reproduce_localization as workflow

    state, previous, current = tmp_path / "workflow/state.json", tmp_path / "previous", tmp_path / "current"
    write_json(previous / "submission.json", {"dispatcher": "60"})
    write_json(current / "submission.json", {"dispatcher": "61"})
    write_json(Path(campaign["output_root"]) / "active.json", {
        "netvlad/a": {"job_id": "50", "session": str(previous)}})
    write_json(tmp_path / "download/data/features.json", {"status": "ready"})
    write_json(state, {"campaign": campaign, "dataset_jobs": {
        "features": {"job_id": "10", "session": str(tmp_path / 'download')}}})
    jobs = [{"algorithm": "netvlad", "key": f"netvlad/{name}", "entry": {"dataset": "features"}}
            for name in ("a", "b")]
    monkeypatch.setattr(workflow, "select_jobs", lambda campaign: jobs)
    monkeypatch.setattr(workflow, "active_jobs", lambda records: {r["job_id"] for r in records.values()})
    monkeypatch.setattr(workflow, "launch", lambda *args: current)
    calls = []
    monkeypatch.setattr(workflow, "submit_control", lambda *args: calls.append(args) or "70")
    assert workflow.start(state) == 0
    assert set(read_json(state)["campaigns"].values()) == {str(previous), str(current)}
    assert calls[0][-1] == {"60", "61"}


def test_tdeed_single_seed_keeps_original_protocol_and_withholds_paper_gaps(campaign):
    from tools.slurm.reproduce_localization import expanded_campaign

    expanded, _ = expanded_campaign(campaign)
    job = queue.select_jobs(expanded, ["tdeed"], ["Tennis_small"])[0]
    metrics = {method: {"tolerances": {"1": {"mAP": .9}, "2": {"mAP": .95}}}
               for method in ("none", "nms", "soft_nms")}
    row = algorithms.TDEED().summarize([(job, {"results": {"metrics": metrics}})])[0]
    assert not row["required_seeds_complete"] and not row["comparison_protocol_matches"]
    assert all(item["gap_percentage_points"] is None for item in row["comparison"].values())
    assert row["comparison"]["nms/delta_1"]["mean_percent"] == 90


def test_finegym_clean_sources_keep_strict_geometry_and_consolidate_failures(tmp_path, monkeypatch):
    from tools.convert import prepare_finegym_spotting as converter

    source, output, refs = tmp_path / "raw", tmp_path / "prepared", tmp_path / ".references/tdeed/data/finegym"
    video = source / "train/video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"fixture")
    for split in ("train", "valid", "test"):
        write_json(source / f"annotations-localization-{split}.json", {"data": [] if split != "train" else [
            {"metadata": {"video": "video", "sha256": digest(video)}, "inputs": [{"path": "train/video.mp4"}]}]})
    for split in ("train", "val", "test"):
        write_json(refs / f"{split}.json", [{"video": "video_E_clip"}])
    monkeypatch.setattr(datasets, "reference_root", lambda context: refs.parent)
    monkeypatch.setattr(converter, "prepare_source", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("frame count mismatch")))
    monkeypatch.setattr(converter, "finalize", lambda *args: pytest.fail("Incompatible clips must not finalize"))
    spec = {"source_path": "data/raw", "path": "data/prepared", "source": {"revision": "pin"}}
    with pytest.raises(ValueError, match="cannot reproduce"):
        datasets.FineGymSources().prepare(spec, {"data_root": str(tmp_path)})
    assert read_json(output / "reports/source-preparation.json")["failures"] == {"video": "frame count mismatch"}
    video.unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        datasets.FineGymSources().prepare(spec, {"data_root": str(tmp_path)})


@pytest.fixture
def campaign(tmp_path):
    profile = tmp_path / "empty-profile.yaml"
    profile.write_text("{}")
    document = queue.load_campaign(queue.ROOT / "reproduction/localization.yaml", SimpleNamespace(profile=profile))
    document.update(data_root=str(tmp_path / "data"), output_root=str(tmp_path / "output"),
                    baseline_roots=[], local_reserve_gb=0)
    document["publication"]["enabled"] = False
    return document


def test_initial_campaign_filters_resources_and_dry_run(campaign, tmp_path, monkeypatch):
    jobs = queue.select_jobs(campaign)
    assert len(jobs) == 158 and len({j["key"] for j in jobs}) == 158
    assert {job["seed"] for job in jobs} == {1}
    assert sum(j["algorithm"] == "tdeed" for j in jobs) == 62
    assert sum(j["algorithm"] in {"netvlad", "netvladpp"} for j in jobs) == 8
    assert sum(j["entry"].get("phase") == "main-extension" for j in jobs) == 2
    selected = queue.select_jobs(campaign, ["tdeed"], ["FineDiving_small"], ["FineDiving_small"])
    assert len(selected) == 1 and all(j["profile"] == "long" for j in selected)
    monkeypatch.setattr(queue.subprocess, "check_output",
                        lambda *a, **k: pytest.fail("Dry run must not contact Slurm"))
    queue.launch(campaign, selected, dry_run=True)
    assert not Path(campaign["output_root"]).exists()
    with pytest.raises(ValueError, match="unknown filters"):
        queue.select_jobs(campaign, experiments=["does-not-exist"])


def test_measured_walltimes_survive_a_new_output_root(campaign):
    from tools.slurm.reproduce_localization import expanded_campaign

    expanded, _ = expanded_campaign(campaign)
    jobs = queue.select_jobs(expanded, ["tdeed"])
    measured = campaign["algorithms"]["tdeed"]["profiles"]
    assert len(measured) == 27
    for job in jobs:
        if job["experiment"] in measured:
            assert job["profile"] == measured[job["experiment"]]
    durations = {name: campaign["resources"][profile]["time"] for name, profile in measured.items()}
    assert durations.pop("SoccerNet_big") == "3-00:00:00"
    memory_profile = campaign["resources"][measured["SoccerNet_big"]]
    assert memory_profile["constraint"] == "a100&amd"
    assert memory_profile["gpus"] == 1
    for experiment in ("FigureSkatingComp_big", "FigureSkatingComp_small", "FigureSkatingComp_small_paper"):
        assert durations.pop(experiment) == "4-00:00:00"
    assert durations.pop("finediving_length_25") == "6-00:00:00"
    assert durations.pop("finediving_length_50") == "4-00:00:00"
    assert set(durations.values()) == {"2-00:00:00"}
    assert campaign["resources"]["verify"]["time"] == "04:00:00"


def test_campaign_rejects_unknown_experiment_resource_profile(tmp_path):
    import yaml

    document = yaml.safe_load((queue.ROOT / "reproduction/localization.yaml").read_text())
    document["algorithms"]["tdeed"]["profiles"]["FineDiving_small"] = "missing"
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="Unknown resource profile"):
        queue.load_campaign(path)


def test_resource_override_keeps_slurm_walltime_as_text():
    args = SimpleNamespace(resource=["verify.time=4:00:00", "train.cpus_per_task=8"],
                           from_scratch=True)
    document = queue.load_campaign(queue.ROOT / "reproduction/localization.yaml", args)
    assert document["resources"]["verify"]["time"] == "4:00:00"
    assert document["resources"]["train"]["cpus_per_task"] == 8
    assert document["from_scratch"] is True


def test_campaign_prepares_every_recipe_manifest_including_auxiliary_splits(campaign):
    from tools.slurm.experiment_io import split_specs

    for job in queue.select_jobs(campaign):
        for split in split_specs(queue.config_document(queue.ROOT / job["config"])):
            path = Path(split["annotation_path"])
            assert any(spec.get("path") and path.is_relative_to(spec["path"])
                       for spec in campaign["datasets"].values()), (job["config"], str(path))
            for spec in campaign["datasets"].values():
                if spec.get("manifests") and path.is_relative_to(spec["path"]):
                    assert str(path.relative_to(spec["path"])) in spec["manifests"], (
                        job["config"], str(path))


@pytest.mark.parametrize("algorithm,experiment", [
    ("tdeed", "FineDiving_small"), ("e2espot", "finediving_small_rgb"),
])
def test_verification_changes_existing_epoch_settings_only(campaign, algorithm, experiment):
    job = queue.select_jobs(campaign, [algorithm], [experiment])[0]
    original = queue.config_document(queue.ROOT / job["config"])
    verification = algorithms.verification_document(original)
    assert verification["TRAIN"]["epochs"] == 1
    assert verification["TRAIN"]["scheduler"]["warm_up_epochs"] == original["TRAIN"]["scheduler"]["warm_up_epochs"]
    assert verification["TRAIN"]["execution"] == original["TRAIN"]["execution"]
    if algorithm == "e2espot":
        assert verification["TRAIN"]["scheduler"]["num_epochs"] == original["TRAIN"]["scheduler"]["num_epochs"]
    assert verification["DATA"] == original["DATA"]
    assert verification["MODEL"] == original["MODEL"]
    assert original == queue.config_document(queue.ROOT / job["config"])
    assert set(verification["TRAIN"]) == set(original["TRAIN"])


@pytest.fixture
def stub_scheduler(monkeypatch):
    commands = []
    active = []

    def check_output(command, **kwargs):
        if command[:2] == ["git", "rev-parse"]:
            return "test-revision\n"
        assert command[0] == "sbatch"
        commands.append(command)
        identifier = str(3000 + len(commands))
        active.append(identifier)
        return identifier + ";dragon\n"

    def run(command, **kwargs):
        assert command[0] == "squeue"
        return SimpleNamespace(returncode=0, stderr="", stdout="\n".join(active))

    monkeypatch.setattr(queue.subprocess, "check_output", check_output)
    monkeypatch.setattr(queue.subprocess, "run", run)
    return commands, active


def test_one_command_queues_preparation_dispatch_and_avoids_duplicate(campaign, stub_scheduler):
    commands, active = stub_scheduler
    jobs = queue.select_jobs(campaign, ["tdeed"], ["FineDiving_small"])
    session = queue.launch(campaign, jobs)
    assert all("--gpus=1" not in c for c in commands)
    assert len(commands) == 4  # references, FineDiving, pretrained, dispatcher
    assert "--dependency=afterany:3001:3002:3003" in commands[-1]
    assert read_json(session / "manifest.json")["jobs"] == jobs
    assert queue.launch(campaign, jobs) is None
    assert len(commands) == 4
    active.clear()
    assert queue.launch(campaign, jobs) is not None
    assert len(commands) == 8


def test_dataset_jobs_use_requested_root_without_training_or_duplicate_submissions(
    campaign, stub_scheduler,
):
    commands, active = stub_scheduler
    jobs = queue.select_jobs(campaign)
    session = queue.launch_datasets(campaign, jobs)
    manifest = read_json(session / "manifest.json")
    assert set(manifest["datasets"]) == {
        "references", "finediving", "finegym", "figureskating", "tennis", "soccernet", "soccernetball",
        "soccernet_features_resnet_pca512", "soccernet_features_baidu", "soccernet448"}
    assert len(commands) == 10
    assert all("--gpus=1" not in command for command in commands)
    assert all(any(arg.startswith("--job-name=osl-data-") for arg in command) for command in commands)
    assert manifest["campaign"]["data_root"] == campaign["data_root"]
    reference_job = read_json(session / "submission.json")["preparation"]["references"]
    for command in commands:
        if any(arg.startswith("--job-name=osl-data-") and not arg.endswith(("references", "pca512", "baidu")) for arg in command):
            assert f"--dependency=afterany:{reference_job}" in command
    queue.launch_datasets(campaign, jobs)
    assert len(commands) == 10
    active.clear()
    queue.launch_datasets(campaign, jobs, ["tennis"])
    assert len(commands) == 12  # Only references and Tennis are retried.


def test_pooling_campaign_selects_one_seed_and_preserves_registered_seeds(campaign):
    jobs = queue.select_jobs(campaign, ["netvlad", "netvladpp"])
    assert len(jobs) == 8
    assert {job["seed"] for job in jobs} == {1}
    assert all(job["entry"]["registered_seeds"] == [0, 1, 2, 3, 4] for job in jobs)
    assert {job["entry"]["pooling"] for job in jobs} == {"NetVLAD", "NetRVLAD", "NetVLAD++", "NetRVLAD++"}
    assert set(queue.dataset_order(campaign, jobs)) == {
        "soccernet_features_resnet_pca512", "soccernet_features_baidu"}
    for job in jobs:
        document = queue.config_document(queue.ROOT / job["config"])
        feature = job["entry"]["feature"]
        assert document["DATA"]["inputs"]["video"]["sampling"]["framerate"] == (1 if feature == "baidu" else 2)
        if feature == "baidu":
            assert job["entry"]["paper_target_loose"] is None


def test_feature_result_aggregation_converts_official_fractions_to_percent_once():
    entry = {"paper_target_loose": 48.4}
    jobs = [({"experiment": "pca", "seed": seed, "entry": entry},
             {"results": {"metrics": {"loose": {"a_mAP": score}}}})
            for seed, score in [(0, .48), (1, .50), (2, .49), (3, .49), (4, .49)]]
    row = algorithms.FeaturePooling().summarize(jobs)["experiments"][0]
    assert row["loose_mean_percent"] == 49
    assert row["gap_percentage_points"] == pytest.approx(.6)
    single = algorithms.FeaturePooling().summarize(jobs[:1])["experiments"][0]
    assert single["paper_target_percent"] == 48.4
    assert single["gap_percentage_points"] is None
    assert not single["comparison_protocol_matches"]


def test_feature_validation_rejects_nonfinite_data_wrong_sampling_and_split_leakage(tmp_path):
    import numpy as np
    from tools.slurm.feature_data import Features
    root = tmp_path / "features"
    root.mkdir()
    np.save(root / "half.npy", np.ones((8, 3), dtype=np.float32))
    row = {"id": "match/half1", "inputs": [{"type": "features", "path": "half.npy", "dim": 3, "hop_ms": 500}],
           "events": [{"label": "Goal", "position_ms": 500}]}
    write_json(root / "train.json", {"labels": {"action": {"labels": ["Goal"]}}, "data": [row]})
    document = {"TRAIN": {}, "DATA": {"common": {"classes": ["Goal"], "splits": {
        "train": {"annotation_path": "data/features/train.json", "source_path": "data/features"}}}}}
    spec = {"path": "data/features", "feature_dim": 3, "framerate": 2, "split_counts": {"train": 1}}
    context = {"data_root": str(tmp_path), "documents": [document]}
    assert Features().validate(spec, context)["split_counts"] == {"train": 1}
    with pytest.raises(ValueError, match="sampling metadata"):
        Features().validate({**spec, "framerate": 1}, context)
    np.save(root / "half.npy", np.full((8, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="Nonfinite feature"):
        Features().validate(spec, context)
    np.save(root / "half.npy", np.ones((8, 3), dtype=np.float32))
    write_json(root / "test.json", read_json(root / "train.json"))
    document["DATA"]["common"]["splits"]["test"] = {
        "annotation_path": "data/features/test.json", "source_path": "data/features"}
    with pytest.raises(ValueError, match="Duplicate/missing feature"):
        Features().validate(spec, context)


def test_legacy_feature_acquisition_preserves_timestamps_visibility_and_storage(tmp_path, monkeypatch):
    import numpy as np
    import huggingface_hub
    from tools.slurm import feature_data
    context = {"data_root": str(tmp_path), "dataset": "features"}
    spec = {"path": "data/prepared", "source": {"repo": "example/features", "revision": "fixed"},
            "legacy_prefix": "embeddings", "manifests": {"train.json": "train"},
            "allow_patterns": ["embeddings/train/**"], "feature_name": "embeddings",
            "feature_dim": 3, "framerate": 1}
    monkeypatch.setattr(feature_data, "pinned_source", lambda *args: "pinned-sha")

    def download(repo, **options):
        assert options["revision"] == "pinned-sha"
        assert options["allow_patterns"] == ["embeddings/train/**"]
        source = Path(options["local_dir"]) / "embeddings/train"
        source.mkdir(parents=True)
        np.save(source / "half.npy", np.ones((8, 3), dtype=np.float32))
        write_json(source / "annotations.json", {"labels": ["Goal"], "videos": [{
            "path": "half.npy", "annotations": [{"label": "Goal", "position": 1250,
                "gameTime": "1 - 00:01", "visibility": "not shown", "team": "away"}]}]})

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    feature_data.Features().prepare(spec, context)
    manifest = read_json(tmp_path / "prepared/train.json")
    row = manifest["data"][0]
    assert row["inputs"][0]["type"] == "features" and row["inputs"][0]["hop_ms"] == 1000
    assert row["events"][0]["position_ms"] == 1250
    assert row["events"][0]["visibility"] == "not shown" and row["events"][0]["team"] == "away"
    assert (tmp_path / "prepared" / row["inputs"][0]["path"]).samefile(
        tmp_path / ".acquisition/features/pinned-sha/embeddings/train/half.npy")


def test_dataset_preview_and_invalid_selection_do_not_submit_or_write(campaign, stub_scheduler):
    jobs = queue.select_jobs(campaign)
    queue.launch_datasets(campaign, jobs, ["soccernetball"], dry_run=True)
    assert not Path(campaign["output_root"]).exists()
    assert not stub_scheduler[0]
    with pytest.raises(ValueError, match="Unregistered dataset"):
        queue.launch_datasets(campaign, jobs, ["unregistered-dataset"])
    assert queue.select_jobs(campaign, ["tdeed"], ["SoccerNetBall_challenge1"])


def test_failed_data_gate_submits_no_gpu_jobs(campaign, tmp_path, stub_scheduler):
    session = tmp_path / "session"
    manifest = {"campaign": campaign, "datasets": ["tennis", "soccernet"], "jobs": [{}]}
    write_json(session / "data/tennis.json", {"status": "blocked", "error": "resolution"})
    assert queue.dispatch(manifest, session) == 2
    assert not stub_scheduler[0]
    assert read_json(session / "report.json")["failures"] == {
        "tennis": "resolution", "soccernet": "Preparation job did not finish successfully"}


@pytest.fixture
def prepared_job(campaign, tmp_path):
    job = queue.select_jobs(campaign, ["tdeed"], ["FineDiving_small"])[0]
    document = {
        "MODEL": {}, "TRAIN": {}, "DATA": {"common": {"splits": {
            "train": {"annotation_path": "data/toy/train.json", "source_path": "data/toy"}
        }}},
    }
    root = Path(campaign["data_root"]) / "toy"
    root.mkdir(parents=True)
    (root / "clip.mkv").write_bytes(b"media-bytes")
    write_json(root / "train.json", {"data": [
        {"inputs": [{"type": "video", "path": "clip.mkv"}]}]})
    return job, document


@pytest.mark.parametrize("from_scratch,timeout_pending", [(False, False), (True, False), (False, True)])
def test_dispatch_routes_full_and_verification_jobs(campaign, prepared_job, tmp_path,
                                                   stub_scheduler, monkeypatch, from_scratch, timeout_pending):
    job, document = prepared_job
    # Exercise distinct train/long/verify routing independently of the measured
    # profile now assigned to the FineDiving fixture's real recipe.
    job = {**job, "profile": "train"}
    campaign["from_scratch"] = from_scratch
    session = tmp_path / "session"
    second = {**job, "seed": 2, "key": job["key"].replace("seed-1", "seed-2"), "profile": "long"}
    manifest = {"campaign": campaign, "datasets": [], "jobs": [job, second]}
    monkeypatch.setattr(queue, "config_document", lambda p: document)
    monkeypatch.setattr(queue, "adapter", lambda name: SimpleNamespace(
        preflight=lambda *args: {"ready": True, "errors": []}))
    if timeout_pending:
        identity = {"config_sha256": job["config_sha256"], "seed": job["seed"],
                    "manifest_sha256": {"data/toy/train.json": digest(Path(campaign["data_root"]) / "toy/train.json")}}
        write_json(Path(campaign["output_root"]) / "runtime-overrides.json", {
            job["key"]: {"identity": identity, "pending": True, "time": "3-00:00:00"}})
    def find_baseline(candidate, *args):
        assert not from_scratch, "Fresh training must not inspect historical baselines"
        assert not (timeout_pending and candidate["seed"] == 1), "Timeout recovery requires full training"
        return {"metrics": {"train_loss": 1, "valid_loss": 2}} if candidate["seed"] == 1 else None

    monkeypatch.setattr(algorithms, "find_baseline", find_baseline)
    assert queue.dispatch(manifest, session) == 0
    commands = stub_scheduler[0]
    assert "--partition=batch" in commands[0]
    assert f"--time={'3-00:00:00' if timeout_pending else '1-00:00:00' if from_scratch else '04:00:00'}" in commands[0]
    assert "--gpus=1" in commands[0]
    assert "--array=0" in commands[0]
    assert "--partition=batch" in commands[1] and "--time=2-00:00:00" in commands[1]
    assert "--array=1" in commands[1]
    assert all("%" not in arg for c in commands[:2] for arg in c if arg.startswith("--array"))
    assert any(a.startswith("--dependency=afterany:") for a in commands[-1])
    saved_jobs = read_json(session / "manifest.json")["jobs"]
    assert [j["mode"] for j in saved_jobs] == ["train" if from_scratch or timeout_pending else "verify", "train"]
    if from_scratch:
        assert all(j["baseline"] is None for j in saved_jobs)


def test_local_staging_checks_space_hashes_and_preserves_logical_paths(campaign, prepared_job,
                                                                     tmp_path, monkeypatch):
    job, document = prepared_job
    files = queue.required_files(document, campaign["data_root"])
    job["inventory"] = {name: {"sha256": digest(path), "bytes": path.stat().st_size}
                        for name, path in files.items()}
    for name in ("allocation-1", "allocation-2"):
        workspace = tmp_path / name
        workspace.mkdir()
        queue.stage_data(job, campaign, workspace)
        assert (workspace / "data/toy/train.json").read_bytes() == files["data/toy/train.json"].read_bytes()
    original_disk_usage = queue.shutil.disk_usage
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda p: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="Insufficient node-local"):
        queue.stage_data(job, campaign, tmp_path)
    monkeypatch.setattr(queue.shutil, "disk_usage", original_disk_usage)
    files["data/toy/clip.mkv"].write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed since preflight"):
        queue.stage_data(job, campaign, tmp_path / "allocation-1")


def test_staging_rejects_escape(campaign, tmp_path):
    job = {"inventory": {"data/../outside": {"bytes": 1, "sha256": "x"}}}
    with pytest.raises(ValueError, match="relative below data"):
        queue.stage_data(job, campaign, tmp_path)


def test_first_epoch_baseline_incomplete_logs_and_verification_isolation(
    campaign, prepared_job, tmp_path, monkeypatch,
):
    job, document = prepared_job
    monkeypatch.setattr(algorithms, "config_document", lambda p: document)
    root = tmp_path / "history"
    identity = {"seed": 1, "config_sha256": "recipe", "manifest_sha256": {"train": "hash"}}
    write_json(root / "experiment.json", {"kind": "train", "identity": identity})
    (root / "training.log").write_text("training started\n")
    assert algorithms.find_baseline(job, [str(root)], identity) is None
    write_json(root / "loss.json", [{"epoch": 0, "train": .123456789, "valid": .25}])
    baseline = algorithms.find_baseline(job, [str(root)], identity)
    assert baseline["metrics"]["train_loss"] == .123456789
    assert algorithms.compare_epoch(baseline, {"train_loss": .123456789, "valid_loss": .25})["status"] == "passed"
    assert algorithms.compare_epoch(baseline, {"train_loss": .123456788, "valid_loss": .25})["status"] == "mismatch"
    archived = tmp_path / "docs/reproducibility/runs/published" / job["algorithm"] / job["experiment"] / f"seed-{job['seed']}"
    write_json(archived / "first_epoch.json", {"kind": "train", "identity": identity,
                                              "metrics": baseline["metrics"], "precision": None})
    template = str(tmp_path / "docs/reproducibility/runs/*/{algorithm}/{experiment}/seed-{seed}")
    recovered = algorithms.find_baseline(job, [template], identity)
    assert recovered["metrics"] == baseline["metrics"] and recovered["path"] == str(archived)
    assert algorithms.find_baseline(job, [template], {**identity, "seed": 999}) is None
    write_json(root / "experiment.json", {"kind": "verify", "identity": identity})
    assert algorithms.find_baseline(job, [str(root)], identity) is None
    (root / "loss.json").unlink()
    write_json(root / "experiment.json", {"kind": "train", "identity": identity})
    (root / "training.log").write_text("[Epoch 1/50] Train loss: 0.12346 Valid loss: 0.25000\n")
    baseline = algorithms.find_baseline(job, [str(root)], identity)
    assert baseline["precision"] == 5
    assert algorithms.compare_epoch(baseline, {"train_loss": .123456789, "valid_loss": .25})["status"] == "passed"


def test_existing_usable_data_is_reused_without_acquisition(campaign, tmp_path, monkeypatch):
    calls = []
    campaign["datasets"] = {"local": {"adapter": "fake:Dataset"}}
    session = tmp_path / "session"
    manifest = {"campaign": campaign, "datasets": ["local"], "jobs": []}
    monkeypatch.setattr(queue, "adapter", lambda name: SimpleNamespace(
        validate=lambda *args: {"files": {"manifest": "sha"}},
        prepare=lambda *args: calls.append("download")))
    assert queue.prepare(manifest, session, 0) == 0
    assert read_json(session / "data/local.json")["reused"]
    assert not calls


def test_hub_acquisition_materializes_pinned_local_release(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "master/prepared"
    source.mkdir()
    (source / "clip.mkv").write_bytes(b"original-video")
    write_json(source / "train.json", {"data": [
        {"inputs": [{"type": "video", "path": "clip.mkv"}], "events": [{"frame": 7}]}]})
    import huggingface_hub
    monkeypatch.setattr(datasets, "pinned_source", lambda *args: "pinned-sha")

    def download(*args, **kwargs):
        assert kwargs["revision"] == "pinned-sha"
        shutil_source = Path(kwargs["local_dir"])
        shutil_source.mkdir(parents=True)
        for path in source.iterdir():
            (shutil_source / path.name).write_bytes(path.read_bytes())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    datasets.HubDataset().prepare({
        "source": {"repo": "example/dataset", "revision": "main"},
        "path": "data/prepared", "manifests": {"train.json": "train"}},
        {"data_root": str(tmp_path / "master"), "dataset": "example"})
    assert (destination / "clip.mkv").read_bytes() == b"original-video"
    assert (destination / "clip.mkv").samefile(
        tmp_path / "master/.acquisition/example/pinned-sha/clip.mkv")
    assert read_json(destination / "train.json")["data"][0]["events"] == [{"frame": 7}]


def test_materialization_restores_missing_media_from_cached_shards_with_existing_json(tmp_path):
    from opensportslib.tools import convert_json_to_parquet

    source, destination = tmp_path / "source", tmp_path / "prepared"
    (source / "media").mkdir(parents=True)
    rows = []
    for name in ["missing.mkv", "existing.mkv"]:
        (source / "media" / name).write_bytes(name.encode())
        rows.append({"id": name, "inputs": [{"type": "video", "path": f"media/{name}"}],
                     "events": [{"frame": 7}]})
    write_json(source / "train.json", {"task": "localization", "data": rows})
    convert_json_to_parquet(source / "train.json", source, source / "train")
    existing = source / "media/existing.mkv"
    original_identity = (existing.stat().st_ino, existing.stat().st_mtime_ns)
    (source / "media/missing.mkv").unlink()
    datasets.materialize_release(source, destination, {"train.json": "train"})
    assert (destination / "media/missing.mkv").read_bytes() == b"missing.mkv"
    assert (destination / "media/missing.mkv").samefile(source / "media/missing.mkv")
    assert (existing.stat().st_ino, existing.stat().st_mtime_ns) == original_identity
    assert read_json(destination / "train.json")["data"] == rows


def test_missing_outcome_is_reported_as_incomplete(campaign, tmp_path):
    job = queue.select_jobs(campaign, ["tdeed"], ["FineDiving_small"])[0]
    assert queue.report({"campaign": campaign, "jobs": [job]}, tmp_path) == 1
    assert read_json(tmp_path / "report.json")["counts"] == {"incomplete": 1}


@pytest.mark.parametrize("text,expected", [("1-00:00:00", 86400), ("48:00:00", 172800),
                                         ("2-06", 194400), ("2-06:30", 196200), ("90", 5400)])
def test_timeout_allocation_uses_slurm_time_formats(text, expected):
    from tools.slurm.experiment_retries import seconds, duration
    assert seconds(text) == expected
    assert seconds(duration(expected)) == expected


@pytest.fixture
def timed_attempt(campaign, prepared_job, tmp_path):
    job, document = prepared_job
    session = tmp_path / "original-attempt"
    job = {**job, "mode": "train", "attempt": session.name,
           "identity": {"config_sha256": job["config_sha256"], "seed": job["seed"], "manifest_sha256": {}},
           "resources": campaign["resources"]["train"], "inventory": {}}
    manifest = {"campaign": campaign, "jobs": [job], "datasets": [],
                "runtime_source": "/original/frozen/source", "implementation_sha256": {"model.py": "original"}}
    write_json(session / "gpu_submission.json", {"arrays": ["100"], "reporter": "101"})
    write_json(session / "outcomes/0.json", {"status": "incomplete"})
    output = queue.attempt_directory(campaign, job)
    write_json(output / "recipe.json", {"TRAIN": {"epochs": 50}})
    write_json(output / "first_epoch.json", {"kind": "train", "identity": job["identity"],
                                            "metrics": {"train_loss": .5, "valid_loss": .6}})
    return manifest, session, output


@pytest.mark.parametrize("completed,expected_days", [(0, 2), (46, 2), (20, 4)])
def test_full_timeout_retries_preserve_recipe_and_frozen_source_and_are_idempotent(
    timed_attempt, stub_scheduler, monkeypatch, completed, expected_days,
):
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    if completed:
        write_json(output / "history.json", [{"epoch": completed - 1, "train_loss": .5, "valid_loss": .6}])
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {
        "100_0": {"state": "TIMEOUT", "limit_seconds": 86400, "elapsed_seconds": 86400}})
    baseline = (output / "first_epoch.json").read_bytes()
    result = retries.recover(manifest, session)
    assert result["status"] == "queued"
    child = Path(result["retry_session"])
    saved = read_json(child / "manifest.json")
    job = saved["jobs"][0]
    assert job["mode"] == "train" and job["baseline"] is None
    assert job["resources"]["time"] == f"{expected_days}-00:00:00"
    assert saved["implementation_sha256"] == manifest["implementation_sha256"]
    assert saved["runtime_source"] == manifest["runtime_source"]
    assert job["identity"] == manifest["jobs"][0]["identity"]
    assert (output / "first_epoch.json").read_bytes() == baseline
    assert read_json(session / "outcomes/0.json")["status"] == "timed_out"
    assert read_json(output / "timeout.json")["next_seconds"] == expected_days * 86400
    assert "--chdir=/original/frozen/source" in stub_scheduler[0][0]
    assert "--partition=batch" in stub_scheduler[0][0]
    assert len(stub_scheduler[0]) == 2
    assert retries.recover(manifest, session) == result
    assert len(stub_scheduler[0]) == 2
    learned = retries.learned_allocation(manifest["campaign"], job, job["identity"])
    assert learned["pending"] and learned["time"] == job["resources"]["time"]
    assert retries.learned_allocation(manifest["campaign"], job, {"different": True}) == {}


@pytest.mark.parametrize("descendant,identity_matches", [(False, True), (True, True), (False, False)])
def test_group_report_does_not_repeat_an_earlier_timeout_retry(
    timed_attempt, stub_scheduler, monkeypatch, tmp_path, descendant, identity_matches,
):
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    job = manifest["jobs"][0]
    child = tmp_path / "already-retried"
    write_json(child / "manifest.json", {"jobs": [{**job,
        "identity": job["identity"] if identity_matches else {},
        "timeout_retry": {"job": "100_0", "session": str(session)}}]})
    latest = child
    if descendant:
        latest = tmp_path / "second-retry"
        write_json(latest / "manifest.json", {"jobs": [{**job,
            "timeout_retry": {"job": "200_0", "session": str(child)}}]})
    write_json(Path(manifest["campaign"]["output_root"]) / "active.json", {
        job["key"]: {"job_id": "300_0", "session": str(latest)}})
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {
        "100_0": {"state": "TIMEOUT", "limit_seconds": 86400, "elapsed_seconds": 86400}})
    result = retries.recover(manifest, session)
    if identity_matches:
        assert result["related_sessions"] == [str(latest)]
        assert result["timeouts"][job["key"]]["handled_session"] == str(latest)
        assert not stub_scheduler[0]
        assert read_json(Path(manifest["campaign"]["output_root"]) / "runtime-overrides.json") == {}
    else:
        assert result.get("retry_session")
        assert len(stub_scheduler[0]) == 2
    assert read_json(session / "outcomes/0.json")["status"] == "timed_out"


@pytest.mark.parametrize("state,mode,status", [("FAILED", "train", "failed"),
                                             ("OUT_OF_MEMORY", "train", "failed"),
                                             ("CANCELLED", "train", "failed"),
                                             ("TIMEOUT", "verify", "incomplete")])
def test_timeout_recovery_does_not_retry_other_failures_or_extend_verification(
    timed_attempt, stub_scheduler, monkeypatch, state, mode, status,
):
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    manifest["jobs"][0]["mode"] = mode
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {
        "100_0": {"state": state, "limit_seconds": 86400, "elapsed_seconds": 86400}})
    result = retries.recover(manifest, session)
    assert result["status"] == "no_training_timeouts"
    assert not stub_scheduler[0]
    assert read_json(session / "outcomes/0.json")["status"] == status
    assert not read_json(Path(manifest["campaign"]["output_root"]) / "runtime-overrides.json", {})


def test_timeout_recovery_caps_allocation_and_keeps_uncertain_submissions_from_duplicating(
    timed_attempt, stub_scheduler, monkeypatch,
):
    import subprocess
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    manifest["campaign"]["timeout_retries"]["max_hours"] = 48
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {
        "100_0": {"state": "TIMEOUT", "limit_seconds": 172800, "elapsed_seconds": 172800}})
    assert retries.recover(manifest, session)["status"] == "allocation_limit_reached"
    assert not stub_scheduler[0]
    (session / "timeout-retries.json").unlink()
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {
        "100_0": {"state": "TIMEOUT", "limit_seconds": 86400, "elapsed_seconds": 86400}})
    calls = []
    def failure(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(queue.subprocess, "check_output", failure)
    result = retries.recover(manifest, session)
    assert result["status"] == "submission_uncertain" and result["error"]
    assert retries.recover(manifest, session) == result and len(calls) == 1


def test_timeout_accounting_delays_retry_reporting_without_restarting_training(
    timed_attempt, stub_scheduler, monkeypatch,
):
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    monkeypatch.setattr(retries, "accounting", lambda identifiers: {})
    result = retries.recover(manifest, session)
    assert result["status"] == "accounting_unavailable"
    assert "--begin=now+2minutes" in stub_scheduler[0][0]
    assert "--gpus=1" not in stub_scheduler[0][0]
    assert read_json(session / "gpu_submission.json")["reporter"] == result["deferred_reporter"]


def test_timeout_accounting_parses_array_ids_and_completed_recovery_clears_pending(
    timed_attempt, monkeypatch,
):
    from tools.slurm import experiment_retries as retries
    manifest, session, output = timed_attempt
    monkeypatch.setattr(retries.subprocess, "check_output", lambda *args, **kwargs:
                        "100_0|COMPLETED|1440|100\n100_1|TIMEOUT|1440|86400\n")
    assert retries.accounting({"100_0"}) == {
        "100_0": {"state": "COMPLETED", "limit_seconds": 86400, "elapsed_seconds": 100}}
    job = manifest["jobs"][0]
    path = Path(manifest["campaign"]["output_root"]) / "runtime-overrides.json"
    write_json(path, {job["key"]: {"identity": job["identity"], "pending": True, "time": "2-00:00:00"}})
    write_json(session / "outcomes/0.json", {"status": "completed"})
    assert retries.recover(manifest, session)["status"] == "no_training_timeouts"
    assert not read_json(path)[job["key"]]["pending"]


def test_timeout_allocation_ignores_a_truncated_epoch_history(timed_attempt):
    from tools.slurm.experiment_retries import next_allocation
    manifest, session, output = timed_attempt
    (output / "history.json").write_text("[{unfinished")
    value = next_allocation(manifest["jobs"][0], output,
                            {"limit_seconds": 86400, "elapsed_seconds": 86400},
                            manifest["campaign"]["timeout_retries"])
    assert value["next_seconds"] == 172800 and value["completed_epochs"] == 0


def test_final_workflow_report_waits_for_timeout_descendants(campaign, tmp_path, monkeypatch):
    from tools.slurm import reproduce_localization as workflow
    state, original, child = tmp_path / "workflow/state.json", tmp_path / "first", tmp_path / "retry"
    write_json(state, {"campaign": campaign, "campaigns": {"tdeed/data": str(original)}})
    write_json(state.parent / "catalog.json", {"experiments": [
        {"method": "tdeed", "experiment": "example", "seed": 1, "status": "awaiting_data_and_preflight"}]})
    write_json(original / "timeout-retries.json", {"status": "queued", "retry_session": str(child)})
    write_json(child / "gpu_submission.json", {"reporter": "50"})
    monkeypatch.setattr(workflow, "active_jobs", lambda records: {"50"})
    calls = []
    monkeypatch.setattr(workflow, "submit_control", lambda *args: calls.append(args) or "60")
    assert workflow.collect(state, final=True) == 0 and calls[0][-1] == {"50"}
    for path, status in ((original, "timed_out"), (child, "completed")):
        write_json(path / "publication.json", {"archive": str(path), "runs": [
            {"method": "tdeed", "experiment": "example", "seed": 1, "status": status}]})
    monkeypatch.setattr(workflow, "active_jobs", lambda records: set())
    assert workflow.collect(state, final=True) == 0
    report = read_json(state.parent / "report.json")
    assert report["counts"] == {"completed": 1}
    assert [a["status"] for a in report["runs"][0]["attempts"]] == ["timed_out", "completed"]


def test_media_validation_checks_decoded_frames_resolution_and_hashes(tmp_path):
    from tests.helpers.video_pose import write_video

    root = tmp_path / "toy"
    root.mkdir()
    write_video(root / "clip.mp4", count=3)
    manifest = root / "train.json"
    row = {"inputs": [{"type": "video", "path": "clip.mp4", "fps": 25}],
           "metadata": {"num_frames": 3}}
    write_json(manifest, {"data": [row]})
    context = {"data_root": str(tmp_path), "documents": [{
        "TRAIN": {}, "DATA": {"common": {"splits": {
            "train": {"annotation_path": "data/toy/train.json", "source_path": "data/toy"}
        }}},
    }]}
    spec = {"path": "data/toy", "exact_frames": True, "min_width": 100, "min_height": 80}
    evidence = datasets.validate_media(spec, context)
    assert evidence["media"]["data/toy/clip.mp4"]["frames"] == 3
    with pytest.raises(ValueError, match="below required resolution"):
        datasets.validate_media({**spec, "min_width": 120}, context)
    row["metadata"]["num_frames"] = 4
    write_json(manifest, {"data": [row]})
    with pytest.raises(ValueError, match="Short media"):
        datasets.validate_media(spec, context)
    row["metadata"].update(num_frames=3, sha256="wrong")
    write_json(manifest, {"data": [row]})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        datasets.validate_media(spec, context)


@pytest.mark.parametrize("decoded", [3, 7])
@pytest.mark.parametrize("fps,declared_fps", [(25, 25), (12.5, 12.5), (25, 12.5)])
def test_available_soccer_frames_update_windows_preserve_annotations_and_pass_preflight(
    tmp_path, monkeypatch, decoded, fps, declared_fps,
):
    from fractions import Fraction
    from tests.helpers.video_pose import write_video
    from tools.reproduction import tdeed
    from opensportslib.datasets.tdeed import load_videos
    from opensportslib.core.utils.load_annotations import annotationstoe2eformat

    root, references = tmp_path / "soccer", tmp_path / "references/soccernet"
    root.mkdir()
    references.mkdir(parents=True)
    (references / "class.txt").write_text("Goal\n")
    splits = {}
    # Keep late annotations as scoring ground truth, as the normalizer already
    # does for events after the reference window. Never clamp their timestamps.
    events = [{"label": "Goal", "frame": int(frame * declared_fps / 25), "position_ms": frame * 40,
               **({"benchmark_frame": frame} if declared_fps != 25 else {})}
              for frame in (1, 3, 5)]
    reference_frames = round(4 * fps / 25)
    for split, native in (("train", "train"), ("valid", "val"), ("test", "test")):
        video = write_video(root / f"{split}.mp4", count=decoded, rate=Fraction(str(fps)))
        write_json(root / f"{split}.json", {"labels": {
            "action": {"labels": ["Goal"]}}, "data": [{
            "id": split, "inputs": [{"type": "video", "path": video.name, "fps": declared_fps}],
            "metadata": {"video": split, "num_frames": round(4 * declared_fps / 25),
                         **({"frame_rate_policy": "source", "benchmark_fps": 25,
                             "benchmark_num_frames": 4} if declared_fps != 25 else {}),
                         "allow_events_beyond_reference_frames": True},
            "events": events,
        }]})
        write_json(references / f"{native}.json", [{"video": split, "num_frames": 4}])
        splits[split] = {"annotation_path": f"data/soccer/{split}.json",
                         "source_path": "data/soccer"}
    document = {"TRAIN": {}, "DATA": {"common": {
        "dataset_name": "soccernet", "classes": ["Goal"], "splits": splits}}}
    spec = {"path": "data/soccer", "frame_count_policy": "available"}
    context = {"data_root": str(tmp_path), "documents": [document]}
    evidence = datasets.validate_media(spec, context)
    assert evidence["frame_counts"]["data/soccer/train.mp4"] == {
        "reference": reference_frames, "decoded": decoded, "effective": min(reference_frames, decoded),
        "difference": min(reference_frames, decoded) - reference_frames}
    manifest = root / "train.json"
    payload = read_json(manifest)
    meta = payload["data"][0]["metadata"]
    assert meta["num_frames"] == min(reference_frames, decoded)
    assert meta["decoded_num_frames"] == decoded and meta["reference_num_frames"] == reference_frames
    assert meta["sha256"] == digest(root / "train.mp4")
    expected_records = [{**event, "frame": int(event["position_ms"] / 1000 * fps)} for event in events]
    assert payload["data"][0]["events"] == expected_records
    if declared_fps != 25:
        assert meta["source_manifest_fps"] == declared_fps
        assert meta["fps_raw"] == meta["decoder_fps"] == fps
    assert evidence["manifest_sha256"]["data/soccer/train.json"] == digest(manifest)
    assert datasets.validate_media(spec, context) == evidence
    assert read_json(manifest) == payload
    assert load_videos(manifest)[0].frames == min(reference_frames, decoded)
    expected_events = [e["frame"] for e in expected_records]
    assert [e["frame"] for e in load_videos(manifest)[0].events] == expected_events
    e2e, _ = annotationstoe2eformat(str(manifest), str(root), 25, 25, dali=False)
    assert e2e[0]["num_frames_base"] == min(reference_frames, decoded)
    assert e2e[0]["num_frames"] == min(reference_frames, decoded)
    assert e2e[0]["source_start_frame"] == 0
    assert e2e[0]["source_end_frame"] == min(reference_frames, decoded)
    # The existing E2E reader assigns events in its first frame to index one.
    assert [e["frame"] for e in e2e[0]["events"]] == [max(1, f) for f in expected_events]

    write_json(tmp_path / "reproduction/tdeed/reference-files.sha256.json", {
        "soccernet/" + path.name: digest(path) for path in references.iterdir()})
    monkeypatch.setattr(tdeed, "ROOT", tmp_path)
    for split in splits.values():
        split["annotation_path"] = str(root / Path(split["annotation_path"]).name)
        split["source_path"] = str(root)
    assert tdeed.preflight(document, references.parent, verify_hashes=True)["ready"]
    if decoded < reference_frames:
        meta.pop("frame_count_policy")
        write_json(manifest, payload)
        assert not tdeed.preflight(document, references.parent)["ready"]


def test_missing_data_is_acquired_once_then_reused(campaign, tmp_path, monkeypatch):
    marker = tmp_path / "downloaded"
    calls = []

    class Dataset:
        def validate(self, spec, context):
            assert marker.read_bytes() == b"asset"
            return {"sha256": digest(marker)}

        def prepare(self, spec, context):
            calls.append("download")
            marker.write_bytes(b"asset")

    campaign["datasets"] = {"example": {"adapter": "example:Dataset"}}
    manifest = {"campaign": campaign, "datasets": ["example"], "jobs": []}
    monkeypatch.setattr(queue, "adapter", lambda name: Dataset())
    assert queue.prepare(manifest, tmp_path / "first", 0) == 0
    assert queue.prepare(manifest, tmp_path / "second", 0) == 0
    assert calls == ["download"]


@pytest.mark.parametrize("width,height,acquired,accepted", [
    (1920, 1080, True, True), (1922, 1080, False, True), (398, 224, False, True),
    (256, 144, False, False), (396, 224, False, False), (398, 222, False, False),
])
def test_tennis_native_resolution_in_preparation_and_both_algorithm_gates(
    campaign, tmp_path, monkeypatch, width, height, acquired, accepted,
):
    from tests.helpers.video_pose import write_video
    from tools.reproduction import paper_queue, tdeed

    spec = campaign["datasets"]["tennis"]
    assert spec["manifests"] == {"train.json": "train", "validation.json": "validation",
                                 "test.json": "test"}
    job = next(j for j in queue.select_jobs(campaign, ["tdeed"])
               if j["entry"]["dataset"] == "tennis")
    document = queue.config_document(queue.ROOT / job["config"])
    assert document["DATA"]["inputs"]["video"]["transform"]["resize"] == {"height": 224, "width": 398}
    assert document["MODEL"]["components"]["video_encoder"]["params"]["crop_dim"] == 224
    common = document["DATA"]["common"]
    references = tmp_path / "references/tennis"
    references.mkdir(parents=True)
    (references / "class.txt").write_text("\n".join(common["classes"]) + "\n")
    root = tmp_path / "data/spotting-cleanup/Tennis/prepared"
    root.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        filename = "validation" if split == "valid" else split
        logical = f"data/spotting-cleanup/Tennis/prepared/{filename}.json"
        video = write_video(root / f"{split}.mp4", count=3, width=width, height=height)
        write_json(tmp_path / logical, {"data": [{
            "id": split, "inputs": [{"type": "video", "path": video.name, "fps": 25}],
            "metadata": {"video": split, "num_frames": 3, "width": width, "height": height},
            "events": [{"label": common["classes"][0], "frame": 1, "position_ms": 40}],
        }]})
        native = "val" if split == "valid" else split
        write_json(references / f"{native}.json", [{"video": split, "num_frames": 3,
                                                    "events": [{"label": common["classes"][0], "frame": 1}]}])
        common["splits"][split].update(annotation_path=logical,
                                        source_path="data/spotting-cleanup/Tennis/prepared")
    context = {"data_root": str(tmp_path / "data"), "documents": [document]}
    before = {p.name: p.read_bytes() for p in root.glob("*.json")}
    if acquired:
        assert len(datasets.validate_media(spec, context)["media"]) == 3
    else:
        with pytest.raises(ValueError, match="below required resolution|dimensions differ from source release"):
            datasets.validate_media(spec, context)

    assert {p.name: p.read_bytes() for p in root.glob("*.json")} == before
    assert spec["source"]["revision"] == "194b68107bafaf30760aacbe82d9a1e356e18681"
    assert document["DATA"]["inputs"]["video"]["source"]["revision"] == spec["source"]["revision"]

    e2e = next(j for j in queue.select_jobs(campaign, ["e2espot"])
               if j["entry"]["dataset"] == "tennis")
    _, errors = paper_queue.identity_and_data(e2e["entry"], data_root=tmp_path)
    assert (not errors) == accepted
    assert all("resolution" in error for error in errors)

    write_json(tmp_path / "reproduction/tdeed/reference-files.sha256.json", {
        "tennis/" + path.name: digest(path) for path in references.iterdir()})
    monkeypatch.setattr(tdeed, "ROOT", tmp_path)
    for split in common["splits"].values():
        for key in ("annotation_path", "source_path"):
            split[key] = str(tmp_path / split[key])
    report = tdeed.preflight(document, references.parent)
    assert report["ready"] == accepted
    assert all("source below required resolution (398x224)" in error
               for error in report["errors"])


def test_soccer_downloads_json_and_media_from_official_pinned_versions(
    campaign, tmp_path, monkeypatch,
):
    import opensportslib.tools.hf_transfer as transfer
    from tools.reproduction.prepare_tdeed_soccer import OFFICIAL_REPO, OFFICIAL_REVISIONS

    spec = campaign["datasets"]["soccernet"]
    assert spec["annotation_repo"] == OFFICIAL_REPO
    expected = [OFFICIAL_REVISIONS["videos-224p"]]
    assert spec["annotation_revisions"] == expected
    context = {**campaign, "dataset": "soccernet"}
    references = datasets.reference_root(context) / "soccernet"
    references.mkdir(parents=True)
    for split, native in [("train", "train"), ("valid", "val"), ("test", "test")]:
        write_json(references / f"{native}.json", [
            {"video": f"league/{split}/half1", "num_frames": 10}])
    calls = []

    def pin(source, receipt):
        assert source["repo"] == OFFICIAL_REPO and source["revision"] in expected
        return source["revision"]

    def download(repo, revision, split, output_dir, *, download_format, annotations_only):
        assert repo == OFFICIAL_REPO
        assert download_format == "json" and annotations_only is True
        calls.append((revision, split))
        suffix = "224p" if revision == OFFICIAL_REVISIONS["videos-224p"] else "720p"
        path = Path(output_dir) / f"source-{split}.json"
        write_json(path, {"task": "localization", "data": [{
            "id": f"league/{split}/1_{suffix}.mkv",
            "inputs": [{"type": "video", "path": f"league/{split}/1_{suffix}.mkv", "fps": 25}],
            "events": [{"label": "Goal", "position_ms": 41}],
        }]})
        return {"json_path": str(path)}

    commands = []
    monkeypatch.setattr(datasets, "pinned_source", pin)
    monkeypatch.setattr(transfer, "download_dataset_split_from_hf", download)
    monkeypatch.setattr(datasets.subprocess, "run", lambda command, **kwargs: commands.append(command))
    datasets.SoccerDataset().prepare(spec, context)
    assert calls == [(revision, split) for revision in expected for split in ("train", "valid", "test")]
    output = Path(campaign["data_root"]) / "spotting-cleanup/SoccerNet"
    row = read_json(output / "train.json")["data"][0]
    assert row["metadata"]["media_repo_id"] == OFFICIAL_REPO
    assert row["metadata"]["media_revision"] == OFFICIAL_REVISIONS[spec["media_branch"]]
    assert row["metadata"]["frame_rate_policy"] == "source"
    assert row["inputs"][0]["path"].startswith(f"official/{spec['media_branch']}/")
    assert row["events"][0]["frame"] == 1
    assert "--download-media" in commands[0]
    assert "--existing-manifests" in commands[0]
    # An old mixed-resolution preparation cannot satisfy a new 224p-only request.
    row["inputs"][0]["path"] = row["inputs"][0]["path"].replace("videos-224p", "videos-720p")
    write_json(output / "train.json", {"data": [row]})
    with pytest.raises(ValueError, match="source-only policy"):
        datasets.validate_media(spec, {**context, "documents": [{
            "TRAIN": {}, "DATA": {"common": {"splits": {"train": {
                "annotation_path": "data/spotting-cleanup/SoccerNet/train.json",
                "source_path": "data/spotting-cleanup/SoccerNet",
            }}}},
        }]})


def test_preparation_keeps_original_download_error(campaign, tmp_path, monkeypatch):
    class Dataset:
        def validate(self, spec, context):
            raise FileNotFoundError("missing train.json")

        def prepare(self, spec, context):
            raise OSError("annotation source returned HTTP 404")

    campaign["datasets"] = {"example": {"adapter": "example:Dataset"}}
    manifest = {"campaign": campaign, "datasets": ["example"], "jobs": []}
    monkeypatch.setattr(queue, "adapter", lambda name: Dataset())
    assert queue.prepare(manifest, tmp_path, 0) == 2
    result = read_json(tmp_path / "data/example.json")
    assert result["error"] == "OSError: annotation source returned HTTP 404"


def test_implementation_checks_are_tracked_without_duplicate_or_retry_loop(campaign, tmp_path, stub_scheduler, monkeypatch):
    job = queue.select_jobs(campaign, ['e2espot'], ['tennis_small_rgb'])[0]
    session = tmp_path / 'proof-session'
    manifest = {'campaign': campaign, 'datasets': [], 'jobs': [job]}
    checker = SimpleNamespace(
        preflight=lambda *args: {'ready': False, 'errors': ['missing numerical check']},
        prepare_verification=lambda *args: {'identity': {'seed': 1}, 'reference': 'fixture'})
    monkeypatch.setattr(queue, 'adapter', lambda name: checker)
    assert queue.dispatch(manifest, session) == 0
    commands, active = stub_scheduler
    assert len(commands) == 2
    assert '--gpus=1' in commands[0] and '--time=04:00:00' in commands[0]
    assert '--dependency=afterany:3001' in commands[1]
    assert read_json(session / 'gpu_submission.json')['reporter'] == '3002'
    assert read_json(Path(campaign['output_root']) / 'active.json')[job['key']]['job_id'] == '3002'
    # A failed/incomplete proof is a blocker, never a self-resubmitting GPU loop.
    active.clear()
    assert queue.dispatch(manifest, session) == 2
    assert len(commands) == 2
    assert 'incomplete' in read_json(session / 'readiness.json')['failures'][job['key']]


def test_profile_and_yaml_extension_share_the_one_command_workflow(tmp_path, monkeypatch):
    import yaml
    from copy import deepcopy
    from tools.slurm.reproduce_localization import queue_campaign
    raw = yaml.safe_load((queue.ROOT / 'reproduction/localization.yaml').read_text())
    raw['algorithms']['future_method'] = deepcopy(raw['algorithms']['netvlad'])
    path, profile = tmp_path / 'campaign.yaml', tmp_path / 'campaign.local.yaml'
    path.write_text(yaml.safe_dump(raw))
    profile.write_text(yaml.safe_dump({'data_root': str(tmp_path / 'media'), 'output_root': str(tmp_path / 'runs'),
                                     'resources': {'train': {'time': '2-00:00:00'}}}))
    monkeypatch.delenv('OSL_CLUSTER_PROFILE', raising=False)
    loaded = queue.load_campaign(path)
    jobs = queue.select_jobs(loaded, ['future_method'])
    assert len(jobs) == 4 and {j['seed'] for j in jobs} == {1}
    assert loaded['resources']['train']['time'] == '2-00:00:00'
    monkeypatch.setattr(queue.subprocess, 'check_output', lambda *a, **k: pytest.fail('Dry run contacted Slurm'))
    queue_campaign(loaded, jobs, dry_run=True)
    assert not Path(loaded['output_root']).exists()


def test_source_freezing_keeps_the_source_commit_without_creating_one(tmp_path, monkeypatch):
    from tools.slurm import reproduce_localization as workflow
    source, destination = tmp_path / 'checkout', tmp_path / 'frozen/source'
    for name in ['opensportslib', 'tools', 'reproduction', 'docs']:
        (source / name).mkdir(parents=True)
        (source / name / 'fixture.txt').write_text(name)
    (source / 'reproduction/localization.local.yaml').write_text('private: execution-profile')
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        if command[1] == 'clone':
            (destination / '.git').mkdir(parents=True)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(workflow, 'ROOT', source)
    monkeypatch.setattr(workflow.subprocess, 'run', run)
    monkeypatch.setattr(workflow.subprocess, 'check_output', lambda *args, **kwargs: 'existing-head\n')
    record = workflow.freeze_source(destination)
    assert record['original_git_head'] == record['snapshot_git_head'] == 'existing-head'
    assert not any('commit' in command for command in commands)
    assert not (destination / 'reproduction/localization.local.yaml').exists()
    import tarfile
    with tarfile.open(record['archive']) as archive:
        assert all('.git/' not in name and not name.endswith('.local.yaml') for name in archive.getnames())
