from pathlib import Path
import pytest

from opensportslib.apis.localization import LocalizationModel
from tests.helpers.pipeline_stubs import install_localization_pipeline_stub


def _exercise(assets, monkeypatch, tmp_path, explicit_paths):
    install_localization_pipeline_stub(monkeypatch, tmp_path)
    monkeypatch.setenv("OSL_PRETRAINED_WEIGHTS", "0")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    api = LocalizationModel(config=assets["config"])
    kwargs = {"train_set": assets["train"], "valid_set": assets["valid"]} if explicit_paths else {}
    checkpoint = api.train(use_wandb=False, **kwargs)
    assert checkpoint and Path(checkpoint).exists()
    infer_kwargs = {"test_set": assets["test"]} if explicit_paths else {}
    assert api.infer(weights=checkpoint, use_wandb=False, **infer_kwargs)["task"] == "localization"
    assert isinstance(api.evaluate(use_wandb=False, **infer_kwargs), dict)


def test_localization_synthetic_subset_pipeline(localization_integration_assets, monkeypatch, tmp_path):
    _exercise(localization_integration_assets, monkeypatch, tmp_path, True)


def test_localization_public_format_pipeline(localization_public_dataset_assets, monkeypatch, tmp_path):
    _exercise(localization_public_dataset_assets, monkeypatch, tmp_path, False)


@pytest.mark.parametrize("pool", ["NetVLAD", "NetRVLAD", "NetVLAD++", "NetRVLAD++"])
@pytest.mark.parametrize("test_batch_size", [None, 1, 2])
def test_feature_pooling_trains_selected_checkpoint_and_keeps_inference_in_memory(tmp_path, monkeypatch, pool, test_batch_size):
    import json
    import numpy as np
    from opensportslib.apis import Config
    from opensportslib.datasets.localization_dataset import FeatureClipsfromJSON

    monkeypatch.setenv("WANDB_MODE", "disabled")
    recipe = {"NetVLAD": "netvlad", "NetRVLAD": "netrvlad", "NetVLAD++": "netvladpp", "NetRVLAD++": "netrvladpp"}[pool]
    document = Config.from_file(
        f"opensportslib/configs/localization/feature-pooling/soccernet_{recipe}_resnet_pca512.yaml").get_config()
    common = document["DATA"]["common"]
    common["classes"] = ["Goal"]
    common["data_root"] = str(tmp_path)
    for split, spec in common["splits"].items():
        name = split + ".npy"
        np.save(tmp_path / name, np.linspace(-1, 1, 32 * 8, dtype=np.float32).reshape(32, 8))
        path = tmp_path / (split + ".json")
        rows = [{"id": split, "inputs": [{"type": "features", "path": name, "dim": 8, "hop_ms": 500}],
                 "events": [{"head": "action", "label": "Goal", "position_ms": 5000}]}]
        if split == "test":
            # Real manifests use multi-character paths; an unbatched filename
            # must not become its first character. Also cover a single window.
            rows = []
            for half in range(2):
                frames = 2 if half == 1 and test_batch_size != 2 else 32
                feature = f"baidu_half{half}.npy"
                np.save(tmp_path / feature, np.linspace(-1, 1, frames * 8, dtype=np.float32).reshape(frames, 8))
                rows.append({"id": f"test{half}", "inputs": [{"type": "features", "path": feature, "dim": 8, "hop_ms": 500}],
                             "events": [{"head": "action", "label": "Goal", "position_ms": 500}]})
        path.write_text(json.dumps({"task": "localization", "labels": {"action": {"labels": ["Goal"]}}, "data": rows}))
        spec.update(annotation_path=str(path), source_path=str(tmp_path))
        spec["dataloader"].update(batch_size=test_batch_size if split == "test" else 2, num_workers=0, pin_memory=False)
    encoder = document["MODEL"]["components"]["video_encoder"]["params"]
    encoder.update(feature_dim=8, output_dim=8)
    adapter = document["MODEL"]["components"]["video_adapter"]
    adapter["source"]["name"] = pool
    adapter["params"].update(input_dim=8, output_dim=32, vocab_size=4)
    document["MODEL"]["components"]["task_head"]["params"].update(input_dim=32, num_classes=1)
    document["TRAIN"]["epochs"] = 1
    document["SYSTEM"].update(device="cpu", gpu={"count": 0, "id": 0})
    document["SYSTEM"]["paths"] = {"save_dir": str(tmp_path / "run"), "work_dir": str(tmp_path / "run"), "log_dir": str(tmp_path / "run/logs")}
    eager = FeatureClipsfromJSON(str(tmp_path / "train.json"), str(tmp_path), ["Goal"])
    lazy = FeatureClipsfromJSON(str(tmp_path / "train.json"), str(tmp_path), ["Goal"], lazy=True)
    assert len(eager) == len(lazy)
    for index in range(len(eager)):
        np.testing.assert_array_equal(eager[index][0], lazy[index][0])
        np.testing.assert_array_equal(eager[index][1], lazy[index][1])
    import copy
    from tools.slurm import experiment_adapters as algorithms
    from tools.slurm.experiment_io import digest, read_json, write_json

    output = tmp_path / "attempt"
    identity = {"seed": 1, "config_sha256": "fixture", "manifest_sha256": {}}
    write_json(output / "experiment.json", {"kind": "train", "identity": identity, "gpu": "original CPU"})
    monkeypatch.setattr(algorithms, "config_document", lambda path: copy.deepcopy(document))
    job = {"config": "fixture.yaml", "mode": "train", "seed": 1, "identity": identity, "entry": {}}
    result = algorithms.FeaturePooling().train(job, output)
    checkpoint = result["checkpoint"]
    assert Path(checkpoint).is_file()
    nested = read_json(Path(checkpoint).parent / "history.json")
    assert read_json(output / "history.json") == nested and len(nested) == 1
    baseline = read_json(output / "first_epoch.json")
    assert baseline["metrics"] == {"train_loss": nested[0]["train_loss"], "valid_loss": nested[0]["valid_loss"]}
    api = LocalizationModel(Config(document))
    api.load_weights(weights=checkpoint)
    before = set(tmp_path.rglob("*.json"))
    predictions = api.infer(weights=checkpoint, use_wandb=False)
    assert [row["id"] for row in predictions["data"]] == ["test0", "test1"]
    assert [row["inputs"][0]["path"] for row in predictions["data"]] == ["baidu_half0.npy", "baidu_half1.npy"]
    assert all(row["events"] for row in predictions["data"])
    assert set(tmp_path.rglob("*.json")) == before
    # Test the actual DataLoader contracts on identical loaded weights: batching
    # changes neither predictions nor metadata, including a one-window video.
    from torch.utils.data import DataLoader
    test_data = FeatureClipsfromJSON(str(tmp_path / "test.json"), str(tmp_path), ["Goal"], train=False)
    unbatched = api.model.predict_manifest(test_data, DataLoader(test_data, batch_size=None))
    batched = api.model.predict_manifest(test_data, DataLoader(test_data, batch_size=1))
    assert unbatched == batched == predictions
    scores = api.evaluate(predictions=predictions, use_wandb=False)
    assert 0 <= scores["a_mAP"] <= 1
    from tools.slurm.experiment_adapters import FeaturePooling
    report = FeaturePooling().evaluate(api, checkpoint, predictions)
    assert report["scale"] == "0..1" and not report["visibility_available"]
    assert report["loose"]["a_mAP"] >= report["tight"]["a_mAP"]
    assert report["loose"]["a_mAP_visible"] is None
    assert api.config.DATA.common.splits.test.metric == "loose"
    api.save_predictions(str(tmp_path / "saved.json"), predictions)
    assert json.loads((tmp_path / "saved.json").read_text()) == predictions
    if pool == "NetVLAD":
        # Recover the completed checkpoint/history in a new attempt. No training
        # is allowed, and the original hardware remains the baseline hardware.
        source = {"output": str(output)}
        for name, path in {"checkpoint": Path(checkpoint), "history": output / "history.json",
                           "recipe": output / "recipe.json"}.items():
            source[name] = str(path)
            source[name + "_sha256"] = digest(path)
        recovered = tmp_path / "recovered"
        write_json(recovered / "experiment.json", {"kind": "train", "identity": identity, "gpu": "recovery CPU"})
        monkeypatch.setattr(LocalizationModel, "train", lambda *a, **k: pytest.fail("Recovery must reuse training"))
        recovered_job = {**job, "completed_training": source}
        restored = algorithms.FeaturePooling().recover_training(recovered_job, recovered)
        assert restored["metrics"] == result["metrics"]
        assert read_json(recovered / "first_epoch.json") == baseline
        assert read_json(output / "first_epoch.json") == baseline
        assert read_json(recovered / "timings.json")["training_reused"] is True
        with pytest.raises(ValueError, match="identity"):
            algorithms.FeaturePooling().recover_training({**recovered_job, "identity": {}}, recovered)
        with pytest.raises(ValueError, match="checksum"):
            algorithms.FeaturePooling().recover_training({**job, "completed_training": {
                **source, "checkpoint_sha256": "changed"}}, recovered)



def test_skeleton_spotting_stream_cache_model_equivalence(tmp_path):
    import numpy as np
    import torch
    from opensportslib.core.config.editable import Config
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.models.builder import build_model
    from opensportslib.preprocessing import SkeletonFrame, SkeletonCache
    from opensportslib.preprocessing.cache import write_cache
    from opensportslib.preprocessing.windows import iter_windows, sequence_batch
    from opensportslib.apis._streaming import spotting_events, EventFinalizer
    from opensportslib.metrics.localization_metric import non_maximum_supression, frame_score_events

    frames=[]
    for i in range(11):
        f=SkeletonFrame.empty(2,timestamp=i/25,sample_time=i/25,frame_index=i,
                              pts=i,time_base=(1,25),shot_id=int(i>=7),image_size=(100,80))
        if i%3:
            f.player_valid[0]=True;f.track_ids[0]=int(i>=7)
            f.boxes[0]=[10,10,30,60];f.joints[0]=20
            f.joint_valid[0]=True;f.confidence[0]=1
        frames.append(f)
    write_cache(tmp_path/'pose',frames,{'test':True},3)
    payload=Config.from_file('examples/tennis/localization_skeleton.yaml').get_config()
    payload['SYSTEM']['device']='cpu'
    payload['DATA']['inputs']['video']['sampling']['clip_len']=4
    payload['DATA']['common']['splits']['test']['overlap_len']=2
    payload['MODEL']['components']['tracking_encoder']['params']['num_layers']=1
    config=dict_to_namespace(payload)
    model=build_model(config,'cpu')
    live=list(spotting_events(model,config,iter(frames)))
    cached=list(spotting_events(model,config,iter(SkeletonCache(tmp_path/'pose'))))
    assert live==cached
    num_outputs=len(payload['DATA']['common']['classes'])+1
    for window in iter_windows(frames,4,2):
        _, a=model.predict(sequence_batch(window),use_amp=False)
        assert a.shape==(1,4,num_outputs)
        assert np.isfinite(a).all()
    # Temporal padding cannot influence bidirectional states.
    short=list(iter_windows(frames[:2],4,2))[0]
    b=sequence_batch(short);model._model.eval()
    padded=model._model(b)
    b.x[4:]=1000
    torch.testing.assert_close(padded,model._model(b))
    # Existing NMS compares all original neighbors and preserves ties.
    scores=np.array([[.1,.8],[.1,.9],[.1,.9],[.1,.2],[.1,.7]])
    classes=['swing'];raw=[];got=[]
    finalizer=EventFinalizer(classes,25,2)
    for f,row in zip(frames,scores):
        raw.extend(frame_score_events(row,classes,int(f.timestamp*1000),int(f.timestamp*25)))
        got.extend(finalizer.push(f,row))
    got.extend(finalizer.finish())
    expected=non_maximum_supression([{'events':raw}],2)[0]['events']
    assert got==expected


def test_video_frontend_spotting_wrapper_and_masked_training(tmp_path,monkeypatch):
    import math
    import torch
    from tests.helpers.video_pose import pose_config,PoseBackend
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.builder import build_model
    monkeypatch.setattr('opensportslib.preprocessing.backend.RTMLibBackend',PoseBackend)
    config=dict_to_namespace(pose_config('localization',tmp_path,count=3))
    wrapper=build_dataset(config,split='train')
    dataset=wrapper.building_dataset(wrapper.cfg,gpu=0,default_args=wrapper.default_args)
    assert type(dataset).__name__=='ActionSpotDataset'
    loader=wrapper.building_dataloader(dataset,wrapper.cfg.dataloader,gpu=0,dali=False)
    model=build_model(config,'cpu')
    output_bias=model._model.head._pred_fine._fc_out._fc_out.bias
    before=output_bias.detach().clone()
    graph_weight=model._model.backbone.encoder.node_encoder.weight
    graph_before=graph_weight.detach().clone()
    loss=model.epoch(loader,False,optimizer=torch.optim.SGD(model._model.parameters(),lr=.01),fg_weight=1)
    assert math.isfinite(loss)
    assert not torch.equal(before,output_bias.detach())
    assert not torch.equal(graph_before,graph_weight.detach())


def test_fixed_spotting_windows_reuse_cached_graph_inputs_without_pose_backend(tmp_path, monkeypatch):
    import torch
    from tests.helpers.video_pose import pose_config, PoseBackend
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.builder import build_model

    monkeypatch.setattr("opensportslib.preprocessing.backend.RTMLibBackend", PoseBackend)
    payload = pose_config("localization", tmp_path, count=40)
    payload["DATA"]["inputs"]["video"]["sampling"]["epoch_num_frames"] = 16
    payload["DATA"]["common"]["splits"]["train"]["dataloader"]["shuffle"] = False
    payload["TRAIN"]["execution"]["training_seed"] = 42
    cache = payload["MODEL"]["components"]["pose_tracking"]["params"]["cache"]
    cache.update(mode="read_write", path=str(tmp_path / "pose-cache"))
    config = dict_to_namespace(payload)
    wrapper = build_dataset(config, split="train")
    dataset = wrapper.building_dataset(wrapper.cfg, default_args=wrapper.default_args)
    loader = wrapper.building_dataloader(dataset, wrapper.cfg.dataloader, gpu=0, dali=False)
    live = build_model(config, "cpu")
    live._model.eval()
    expected = []
    for batch in loader:
        graphs = live.preprocessor(batch)
        with torch.no_grad():
            logits = live._model(graphs)
        expected.append((graphs.x.clone(), graphs.node_mask.clone(), graphs.time_mask.clone(), logits))
    assert live.preprocessor.backend.calls > 0
    manifests = list((tmp_path / "pose-cache").glob("*/manifest.json"))
    assert manifests

    def forbidden_backend(*args, **kwargs):
        raise AssertionError("Cached fixed training windows must not construct a pose backend")

    monkeypatch.setattr("opensportslib.preprocessing.backend.RTMLibBackend", forbidden_backend)
    # A fresh model can reuse the same records without depending on the previous
    # model's loaded backend, weights or in-memory association state.
    cache["mode"] = "read"
    cached = build_model(dict_to_namespace(payload), "cpu")
    cached._model.load_state_dict(live._model.state_dict())
    cached._model.eval()
    for batch, (features, valid, time_mask, expected_logits) in zip(loader, expected):
        graphs = cached.preprocessor(batch)
        torch.testing.assert_close(graphs.x, features, atol=0, rtol=0)
        assert torch.equal(graphs.node_mask, valid) and torch.equal(graphs.time_mask, time_mask)
        logits = cached._model(graphs)
        torch.testing.assert_close(logits, expected_logits, atol=1e-5, rtol=1e-4)
    assert not cached.preprocessor._backends
    # Cached preprocessing leaves the action encoder and spotting head trainable.
    torch.nn.functional.cross_entropy(logits.reshape(-1, 3), batch["label"].flatten()).backward()
    assert cached._model.backbone.encoder.node_encoder.weight.grad is not None
    assert cached._model.head._pred_fine._fc_out._fc_out.weight.grad is not None
    assert set((tmp_path / "pose-cache").glob("*/manifest.json")) == set(manifests)


@pytest.mark.parametrize("route", ["video", "skeleton"])
def test_native_spotting_trains_selects_and_predicts_with_validation_stopping(tmp_path, monkeypatch, route):
    import json
    import torch
    import yaml
    from tests.helpers.video_pose import pose_config, PoseBackend

    monkeypatch.setenv("OSL_PRETRAINED_WEIGHTS", "0")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr("opensportslib.preprocessing.backend.RTMLibBackend", PoseBackend)
    payload = pose_config("localization", tmp_path, count=7)
    payload["DATA"]["inputs"]["video"]["sampling"]["epoch_num_frames"] = 16
    payload["TRAIN"]["epochs"] = 1
    payload["TRAIN"]["execution"].update(criterion_valid="loss", validation_seed=42)
    payload["TRAIN"]["selection"].update(patience=10, min_delta=1e-4)
    payload["TRAIN"]["scheduler"].update(num_epochs=1, warm_up_epochs=0)
    if route == "video":
        components = payload["MODEL"]["components"]
        components.pop("pose_tracking")
        components.pop("tracking_encoder")
        components["video_encoder"] = {"kind": "encoder", "source": {
            "provider": "opensportslib", "registry": "backbone", "name": "rny002_gsm"}, "params": {}}
        payload["MODEL"]["topology"] = [{"from": "video_encoder", "to": "task_head"}]
        payload["IO"]["inputs"]["video"] = "video_encoder"
        payload["DATA"]["inputs"]["video"]["transform"] = {
            "resize": {"height": 32, "width": 40},
            "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]}}
    for spec in payload["DATA"]["common"]["splits"].values():
        spec["results"] = None
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        api = LocalizationModel(config=str(config_path))
        checkpoint = api.train(use_wandb=False)
        selected = torch.load(checkpoint, weights_only=False, map_location="cpu")
        assert selected["epoch"] == 0 and selected["optimizer_state_dict"]["state"]
        summary = json.loads((Path(checkpoint).parent / "training_summary.json").read_text())
        assert summary["epochs_completed"] == summary["selected_epoch"] == 1
        assert summary["stop_reason"] == "max_epochs"
        api.load_weights(checkpoint)
        existing = set(tmp_path.rglob("*.json"))
        predictions = api.infer(weights=checkpoint, use_wandb=False)
        assert predictions["task"] == "localization" and len(predictions["data"]) == 1
        assert set(tmp_path.rglob("*.json")) == existing
    finally:
        torch.set_num_threads(threads)


def test_pose_head_isolates_cuts_and_both_sides_of_padding(tmp_path):
    import torch
    from tests.helpers.video_pose import pose_config,write_video,inject_backend
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.datasets.video_raw import read_raw_clip
    from opensportslib.models.builder import build_model
    from opensportslib.models.preprocessors import graph_sequences
    config=dict_to_namespace(pose_config('localization',tmp_path,count=4))
    write_video(tmp_path/'clip.mp4',4,cut=2)
    model=build_model(config,'cpu')
    inject_backend(model.preprocessor)
    frames,meta=read_raw_clip(tmp_path/'clip.mp4',[-1,0,1,2,3,-1])
    rows=model.preprocessor.observations(frames,meta)
    batch=graph_sequences([rows],'cpu')
    model._model.eval()
    with torch.no_grad():
        before=model._model(batch)
        batch.x[6:10]=1000
        batch.x[:2]=1000
        batch.x[10:]=1000
        after=model._model(batch)
    torch.testing.assert_close(before[:,1:3],after[:,1:3],atol=1e-5,rtol=1e-4)
    assert not before[:,0].any() and not before[:,-1].any()


def test_dali_spotting_route_uses_video_dataset_and_raw_metadata(tmp_path,monkeypatch):
    from tests.helpers.video_pose import pose_config,PoseBackend
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.datasets.video_raw import read_raw_clip
    from opensportslib.models.builder import build_model
    payload=pose_config('localization',tmp_path)
    payload['DATA']['common']['runtime']['loader_backend']='dali'
    for split in payload['DATA']['common']['splits'].values():
        split['type']=split['type'].replace('Opencv','Dali')
    config=dict_to_namespace(payload)
    def fake_decode(path,indices,clocks,info,device_id):
        frames,_=read_raw_clip(path,indices)
        return {i:f.permute(1,2,0).numpy() for i,f in zip(indices,frames)}
    monkeypatch.setattr('opensportslib.datasets.video_dali.decode_selected',fake_decode)
    monkeypatch.setattr('opensportslib.preprocessing.backend.RTMLibBackend',PoseBackend)
    wrapper=build_dataset(config,split='train')
    dataset=wrapper.building_dataset(wrapper.cfg,gpu=0,default_args=wrapper.default_args)
    assert type(dataset.dataset).__name__=='ActionSpotDataset'
    loader=wrapper.building_dataloader(dataset,wrapper.cfg.dataloader,gpu=0,dali=True)
    batch=next(iter(loader))
    model=build_model(config,'cpu')
    _,probabilities=model.predict(batch,use_amp=False)
    assert probabilities.shape==(1,4,3)
    assert loader.num_workers==0 and batch['video_meta']


def test_localization_video_inspection_preserves_cuts_timing_and_predictions(tmp_path, monkeypatch):
    import av
    import json
    import numpy as np
    import torch
    import yaml
    from tests.helpers.video_pose import pose_config, PoseBackend, write_video, inspection_tool
    from opensportslib.core.config.runtime_adapter import dict_to_namespace
    from opensportslib.models.builder import build_model
    from opensportslib.apis.localization import LocalizationModel

    monkeypatch.setattr('opensportslib.preprocessing.backend.RTMLibBackend', PoseBackend)
    payload = pose_config('localization', tmp_path, count=7)
    write_video(tmp_path / 'clip.mp4', 7, cut=4)
    model = build_model(dict_to_namespace(payload), 'cpu')
    checkpoint = tmp_path / 'weights.pt'
    torch.save({'model_state_dict': model._model.state_dict()}, checkpoint)
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(payload))
    output = tmp_path / 'inspection'
    tool = inspection_tool()
    report = tool.run('localization', tmp_path / 'clip.mp4', checkpoint, output, device='cpu')
    assert report['status'] == 'complete' and report['observations'] == 7
    rows = [json.loads(line)['skeleton'] for line in (output / 'poses.jsonl').read_text().splitlines()]
    assert [row['frame_index'] for row in rows] == list(range(7))
    assert [row['shot_id'] for row in rows] == [0] * 4 + [1] * 3
    assert rows[4]['track_ids'][0] != rows[3]['track_ids'][0]
    assert report['render']['source_frames'] == report['render']['sampled_source_frames'] == 7
    with av.open(str(tmp_path / 'clip.mp4')) as movie:
        source = [float(frame.pts * frame.time_base) for frame in movie.decode(video=0)]
    with av.open(str(output / 'annotated.mp4')) as movie:
        actual = [float(frame.pts * frame.time_base) for frame in movie.decode(video=0)]
    np.testing.assert_allclose(actual, np.array(source) - source[0], atol=1e-6)
    predictions = json.loads((output / 'predictions.json').read_text())
    # Export/overlay leaves the established spotting event contract unchanged.
    api = LocalizationModel(config=str(tmp_path / 'config.yaml'), weights=str(checkpoint))
    expected = api.infer(video_path=str(tmp_path / 'clip.mp4'), use_wandb=False)
    assert predictions == expected
