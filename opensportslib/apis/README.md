# OpenSportsLib APIs

Localization manifests may explicitly use `metadata.frame_count_policy:
available` with `reference_num_frames`, `decoded_num_frames` and an effective
`num_frames` equal to their minimum. E2E's OpenCV loader honors that window;
T-DEED reads the same effective count. The SoccerNet campaign prepares this
metadata automatically. See the [dataset contract](../../docs/datasets/index.md).

The campaign's SoccerNet `frame_rate_policy: source` retains original 224p files
without transcoding. Validation retains `source_manifest_fps` and `decoder_fps`
and uses the decoder's clock for frame-indexed readers. It preserves millisecond timestamps, converts event indices and
reference bounds to the source clock, and records `benchmark_fps`,
`benchmark_num_frames` and event `benchmark_frame` for provenance. This source
variant does not establish equivalence to uniform-25-FPS paper results.

`LocalizationModel` supports `MODEL.metadata.family: TDEED` through the existing
`train`, `infer`, `evaluate` and explicit `save_predictions` methods. See the
[T-DEED guide](../../docs/methods/tdeed/index.md) for raw RGB inputs, displacement targets,
checkpoint compatibility and experiment recipes. Its evaluation reports raw,
NMS and Soft-NMS metrics separately; supplied predictions are scored directly.
The reproduction CLI supports `--stage main --skip-blocked` and ordered
`--priority` experiments to complete main results before ablation studies.

E2E localization also supports the `gru_star` temporal head reconstructed from
the original paper's supplement A.2. Its scales are 4 and 16; assumptions about
unreleased dimensions/dropout are documented with the
[74 paper-derived E2E recipes](../../reproduction/e2espot/README.md).
The existing task API is unchanged. Recipe availability does not bypass the
campaign's data, model/metric parity or repeatability checks.

The precise E2E recipes use the existing `extract_fps: -1` convention to retain
native frames and explicit event frame indices, including frame zero. Their
split `metric: precise` scores supplied OSL manifests at ±1/2/4 frames, reporting
raw and one-frame NMS separately. Validation uses the author's 0/1/2/4-frame
tolerances. Other E2E evaluation protocols retain their existing time units.

## Configuration From Hugging Face

For a checkpoint repository, download and load matching config/weights together:

```python
model = LocalizationModel.from_pretrained(
    "OpenSportsLab/OSL-loc-TDEED",
    revision="v1-finediving-small-seed1",
    device="cpu",
)
```

This shared task classmethod requires an explicit Hub tag, branch or commit SHA.
It loads `config.yaml` and `model.pth` from one cached snapshot. Use
`weights_filename="model.pt"` for a different checkpoint filename. `cache_dir`,
`token` and `local_files_only` are forwarded to the Hub download. A missing file
raises an error without falling back to another revision. Existing constructors
and `load_weights` signatures are unchanged.

The public `Config` class composes bundled configuration layers and keeps
interpolation links until user changes have been applied:

```python
from opensportslib.apis import Config, LocalizationModel

config = Config.from_file("opensportslib/configs/localization/video_ocv.yaml")
config.update(
    data={"data_root": "/datasets/soccernet"},
    training={"epochs": 20},
    overrides={"TRAIN.scheduler.warm_up_epochs": 2},
)
model = LocalizationModel(config=config)
```

Use `config.options()` for friendly task/backend settings and
`config.get_config()` to inspect valid canonical dotted paths. Updates are
transactional: unsupported names, unknown paths, invalid types, collisions, and
ineffective variant-controlled settings leave the configuration unchanged.
An explicit `train_set`, `valid_set`, or `test_set` method argument applies only
to that call. Remote inference accepts advertised friendly inference settings;
remote dotted overrides, worker counts, device changes, and training are rejected.

When `weights` is a Hugging Face model ID, `config` may be omitted if the
repository contains a compatible OpenSportsLib `config.yaml`:

```python
from opensportslib.apis import ClassificationModel

model = ClassificationModel(weights="OpenSportsLab/OSL-cls-action-mvitv2")
```

This also applies to localization and VQA wrappers. Local checkpoints and
repositories containing only a Transformers `config.json` still require an
explicit OpenSportsLib config. Explicit configs retain existing merge behavior.
Provide your own input data when running inference; published dataset paths may
refer to the machine used for training.

## Direct Video Inference

Classification and localization can infer one video without a JSON manifest:

```python
classification_predictions = classification_model.infer(video_path="/path/to/clip.mp4")
localization_predictions = localization_model.infer(video_path="/path/to/full-match.mp4")
```

The result is the regular one-item OSL prediction document. Classification uses
the configured sampling policy for one sample; localization returns events on
the complete video timeline. Use `test_set=` for batch inference or evaluation.


This folder contains the high-level task wrappers used by users of OpenSportsLib.

## Public Entry Points

Use task model classes from `opensportslib.apis`:

- `Config.from_file(...)` / `Config.from_pretrained(...)`
- `ClassificationModel(...)`
- `LocalizationModel(...)`
- `VQAModel(...)`

## Shared Base Wrapper

All task wrappers inherit from `BaseTaskModel`, which provides the shared method contract:

- `load_weights(...)`
- `train(...)`
- `infer(...)`
- `evaluate(...)`
- `save_predictions(...)`

## Standard Task Model Methods

Each task model exposes:

- `load_weights(...)`
- `train(...)`
- `infer(...)` (predictions-focused)
- `evaluate(...)` (metrics-focused)

Current behavior:

| Method | Main inputs | Returns | Notes |
| --- | --- | --- | --- |
| `load_weights(weights=...)` | Local checkpoint path or Hugging Face model ID | `None` | Loads weights into the task wrapper. |
| `train(train_set=..., valid_set=...)` | OSL JSON train/validation files | Best checkpoint path or `None` | Split paths can also come from the YAML config. |
| `infer(test_set=...)` | OSL JSON test/inference file | In-memory OSL JSON-style prediction dict | The public API does not require an output path. Use `save_predictions(...)` for explicit persistence. |
| `evaluate(test_set=...)` | OSL JSON test file | Metrics dict | Runs inference first when `predictions` is not provided. |
| `evaluate(test_set=..., predictions=...)` | OSL JSON test file plus prediction dict/path | Metrics dict | Skips inference and evaluates the provided predictions. |
| `save_predictions(output_path=..., predictions=...)` | Prediction dict returned by `infer()` | Saved file path | Explicitly writes an OSL JSON prediction payload to disk. |

Additional weight behavior:

- `ClassificationModel(config=..., weights=...)` uses constructor weights as the default for later `train()` / `infer()` calls.
- `LocalizationModel(config=..., weights=...)` stores constructor weights lazily and loads them on the first `train()` / `infer()` call that needs them.

Annotation and prediction payloads follow the OSL JSON data model. For the full
schema, see the docs page `docs/data/osl-json-format.md`.

For SN-GAR tracking, `examples/sngar/sngar_tracking_hf.yaml` configures `ClassificationModel`
to stage annotations and every referenced TAR shard before loading each split.
Call `train()`, `infer()`, and `evaluate()` without split path arguments; this
backend uses the train, valid, and test splits named in its Hub source and does
not accept `train_set`, `valid_set`, or `test_set` overrides. Install the
the library and authenticate with `hf auth login` first. The `datasets` package
is included in the standard installation.

For E2E video spotting, `examples/sngar/sngar_spotting_video_hf.yaml` configures
`LocalizationModel` with `DATA.inputs.video.source.format: hf_json`. The loader
pins the configured Hub branch to a commit, downloads the selected OSL JSON
manifest and all referenced MP4s for each requested split, then uses the
standard OpenCV spotting dataset. The SN-GAR example uses the `multimodal`
branch and selects only `video` inputs; tracking files are not downloaded.
Staging checks the selected media again on later runs and repairs missing files.
For E2E tracking spotting, `examples/sngar/sngar_spotting_tracking_hf.yaml` uses the same
`hf_json` source with `input_type: tracking_parquet`. It stages only the
referenced whole-game Parquet files and routes them through
`TrackingActionSpotDataset` and `TrackingActionSpotVideoDataset`. The staged
manifest preserves the selected input type; it never rewrites tracking to
`video`.
Set `source.repo_id`, `source.revision`,
`source.annotation_pattern`, `source.input_type`, and `source.cache_dir` for
another compatible dataset. Manifest paths must be relative to the repository
root and start with the split name. Explicit `train_set`, `valid_set`, or
`test_set` paths bypass Hub staging; their media paths must be absolute or
resolve under the configured split `source_path`. Authenticate with
`hf auth login` before loading gated datasets.

With the OpenCV E2E loader, `TRAIN.execution.acc_grad_iter` accumulates across
successive DataLoader batches; it does not need to divide the batch size. DALI
uses the configured batch size to form microbatches and requires divisibility.
For 29.97-fps MP4s, `extract_fps: 5` samples every sixth source frame (about
4.995 fps), so the 300-frame SN-GAR clip spans about 60 seconds. Restart a
training run to apply changes to the sampling rate or annotation timing.

## Minimal Usage

```python
from opensportslib.apis import ClassificationModel

m = ClassificationModel(
    config="/path/to/classification.yaml",
    weights=None,  # optional: path or Hugging Face model ID
)

best_ckpt = m.train(
    train_set="/path/to/train.json",
    valid_set="/path/to/valid.json",
)

predictions = m.infer(
    test_set="/path/to/test.json",
)

saved_predictions = m.save_predictions(
    output_path="/path/to/predictions.json",
    predictions=predictions,
)

metrics = m.evaluate(
    test_set="/path/to/test.json",
)
```

## Evaluate Existing Predictions

```python
metrics = m.evaluate(
    test_set="/path/to/test.json",
    predictions="/path/to/predictions.json",
)
```

## Remote Inference

The complete HTTP reference, including equivalent curl commands, model
registration/unregistration, job polling, sessions, and single-video,
full-test-set, and per-sample modes is in the [Inference Server guide](../../docs/server/inference-server.md).

For Docker deployments, put the optional private `OSL_API_KEY` in
`server/.env`, not only in `.env.example`, recreate the containers after
changing it, and pass the exact same value as `api_key`. Keep the real
token out of documentation and source control. A 401 usually means the
container is using an older/different `.env`, the client is connecting to a
different host, or the request is missing the `Bearer ` prefix.

Pass `remote` to send inference to an `opensportslib-server` worker. Local
training and evaluation are unchanged. For a test-set call, OpenSportsLib
packages the JSON manifest and every local media path it references into one
ZIP upload, waits for the server job, and returns predictions like local inference.

Remote wrappers do not require local `config` or `weights`; the registered
server model owns its configuration and checkpoint:

```python
from opensportslib.apis import VQAModel

vqa = VQAModel(
    remote="http://server-ip:8000",
    remote_model_id="OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora",
)
```

Each direct remote request stores the returned session ID on the wrapper as
`last_remote_session_id`. VQA follow-ups reuse it automatically; classification
and localization calls without new input reuse the latest cached session result;
providing a new video starts a new session automatically.
Call `clear_remote_session()` to start a new conversation/workflow. Explicit
`session_id=` arguments remain supported.

Models must be registered before inference. One method handles Hugging Face
and server-local sources:

Hugging Face repositories can provide learned checkpoints or a supported
configuration-only runner. The server resolves this source mode automatically;
the registration call is the same for both types. Canonical rule-runner configs
(such as Skeleton header spotting) load without weights. Legacy runner configs
and `.pth.tar` checkpoints are also supported.

```python
from opensportslib import RemoteModelRegistry

registry = RemoteModelRegistry("http://server-ip:8000", api_key="<optional-api-key>")
operation = registry.register_model(
    task_type="classification",
    huggingface_model_id="OpenSportsLab/OSL-cls-action-mvitv2",
    hf_token="<optional-request-token>",
)
registry.wait_for_operation(operation["operation_id"])
```

For local registration, pass `weights_path`, optional `config_path`, and an
optional custom `model_id`. If the ID is omitted, use the generated ID returned
by `register_model()`.

```python
model = ClassificationModel(
    config="/path/to/classification.yaml",
    remote="http://server-ip:8000",
    remote_model_id="OpenSportsLab/OSL-cls-action-mvitv2",  # optional server registry ID
)

predictions = model.infer(test_set="/path/to/test.json")
```

Use `submit_inference(...)`, `get_remote_job(job_id)`, and
`get_remote_result(job_id)` only when your application needs manual asynchronous
job control. `remote_task_options={...}` passes task-specific options through
to the server. Direct VQA calls upload one video; the wrapper stores the
returned `session_id` as `last_remote_session_id` and automatically reuses it
for a follow-up question. Pass `session_id=` explicitly when restoring a known
session.

For long test sets, process each sample as a separate remote job while
preserving all media referenced by that sample:

```python
predictions = model.infer(test_set="/path/to/test.json", remote_mode="per_sample")
failures = model.last_remote_failures
```

`remote_mode="full_test_set"` is the default. Per-sample submission continues
after individual upload failures; successful predictions are returned and failed
samples are available through `model.last_remote_failures`.

The registry client also provides `list_models()`, `get_model()`,
`get_operation()`, `wait_for_operation()`, `set_default()`, and
`unregister_model()`, and `reconcile_runtime(dry_run=True)`. Administrative failures raise `RemoteRegistryError` with
the HTTP status and structured server detail.

## Localization Usage

```python
from opensportslib.apis import LocalizationModel

m = LocalizationModel(
    config="/path/to/localization_video_dali.yaml",
    weights=None,  # optional: path or Hugging Face model ID
)

best_ckpt = m.train(
    train_set="/path/to/train.json",
    valid_set="/path/to/valid.json",
)

predictions = m.infer(
    test_set="/path/to/test_annotations.json",
)

saved_predictions = m.save_predictions(
    output_path="/path/to/predictions.json",
    predictions=predictions,
)

metrics = m.evaluate(
    test_set="/path/to/test_annotations.json",
)
```

### E2ESpot test-time adaptation

Use `opensportslib/configs/localization/e2e_spotta.yaml` to enable the SpoTTA
adapter for an E2ESpot checkpoint. Replace the example class, test annotation,
and source paths, then pass the source checkpoint through `weights` as usual:

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel(
    config="opensportslib/configs/localization/e2e_spotta.yaml",
    weights="/path/to/best_checkpoint.pt",
)
predictions = model.infer(test_set="/path/to/target-test.json")
```

Treat each `infer()` call as one target-set adaptation session. SpoTTA remains
continuous across the batches produced by OpenSportsLib's ordinary test
dataloader, then starts fresh from the loaded source checkpoint on the next
call. `confidence_gate.action_class_index` selects the model output class used
to admit clips into adaptation memory. The current implementation requires a
`VideoGameWithOpencvVideo` test split with `shuffle: false`. Disable it with
`MODEL.policies.test_time_adaptation.enabled: false`; ordinary E2ESpot
prediction is then unchanged.

## VQA Usage

```python
from opensportslib.apis import VQAModel

m = VQAModel(
    config="opensportslib/configs/vqa/qwen.yaml",
    weights=None,  # optional: path or Hugging Face model ID
)

predictions = m.infer(
    test_set="/path/to/test_annotations.json",
)

single_prediction = m.infer(
    video_path="/path/to/video.mp4",
    question="What card would you give? Why?",
)

metrics = m.evaluate(
    test_set="/path/to/test_annotations.json",
    predictions=predictions,
)
```

Use `opensportslib/configs/vqa/xvars.yaml` with `opensportslib setup --vqa_xvars`
for the X-VARS backend. OpenSportsLib supports three VQA options:

- `opensportslib/configs/vqa/xvars.yaml`
  Original X-VARS / Video-ChatGPT path.
- CLIP features + Qwen
  Use `opensportslib/configs/vqa/qwen.yaml` for inference and
  `opensportslib/configs/vqa/qwen_lora.yaml` for LoRA training.
- `opensportslib/configs/vqa/qwen3_vl_native.yaml`
  Full end-to-end native QwenVL path.

Use `opensportslib setup --vqa_qwen` for the CLIP+Qwen and native QwenVL
paths. `qwen.yaml` and `qwen_lora.yaml` support
`Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen3.5-9B-Base`. The single canonical
QwenVL config is `qwen3_vl_native.yaml`; change
`MODEL.components.llm_decoder.params.repo_id` there to switch supported QwenVL
model IDs:

- `Qwen/Qwen3-VL-8B-Instruct`
- `Qwen/Qwen2.5-VL-7B-Instruct`

### X-VARS Backends

Use `MODEL.metadata.backend: xvars_videochatgpt` with
`TRAIN.execution.training_backend: xvars_videochatgpt_lora` for the
X-VARS-compatible multimodal path. This backend preserves
`video_spatio_temporal_features` during training and injects them into
`<vid_patch>` token positions at inference. In OpenSportsLib, X-VARS parity is
claimed through training, inference, and X-VARS-style prediction export; VQA
evaluation remains OpenSportsLib-native.

For headless parity with the original X-VARS demo, configure the encoder with
`feature_source: indexed_or_raw_clip` and set its `load.weights_path` to
`14_model.pth.tar`. Indexed 300-token features are preferred when available;
otherwise `infer()` can extract CLIP features from raw video on the fly and add
the visual classifier's action/offence/card prior. Supplying `weights=`
optionally applies a PEFT/LoRA adapter over the configured base
`base_model_videoChatGPT` model bundle. For the full X-VARS weight download,
feature extraction, and index-building workflow, see the
[`docs/tools/vqa.md`](../../docs/tools/vqa.md) VQA setup guide.

For upstream-style inference JSON, save VQA predictions with:

```python
m.save_predictions("xvars_predictions.json", predictions, output_format="xvars")
```

### Native Qwen VL Backends

Use `MODEL.metadata.backend: qwen_vl_native_infer` with
`TRAIN.execution.training_backend: qwen_vl_native_lora` for the native
end-to-end multimodal path. This backend does not use
`video_spatio_temporal_features` or the X-VARS projector contract. Instead, it
feeds sampled video frames directly into a Hugging Face Qwen VL processor/model
pair.

The initial shared input contract is frame-based. Set
`TRAIN.execution.native_vl.visual_input_mode` to:

- `frames` for deterministic frame sampling from `video_path`
- `video_with_frames_fallback` to attempt native video input first and fall back
  to sampled frames if the model/runtime path rejects direct video

Supported native model configs include:

- `Qwen/Qwen3-VL-8B-Instruct`
- `Qwen/Qwen2.5-VL-7B-Instruct`

The AWQ variant is treated as inference-only by the training backend and will
raise a clear error if used for `qwen_vl_native_lora`.


### Raw TRACAB tracking

`tracking_tracab` is supported by classification and localization tracking loaders
for local OSL JSON, Hugging Face JSON and indexed WebDataset sources. Set the
input modality to `tracking_tracab`; reference the original metadata JSON with
`metadata_path` and retain UTC period calibration and team codes in each input. `params.annotation_head` selects a head such as
`action` or `headers`. See [the DAT contract and loading guide](../../docs/tracking_tracab.md) for the
schema, configuration, caching and backward-compatible Parquet behavior.

## Skeleton video inputs

`ClassificationModel.infer(video_path=...)` accepts a stroke clip with a
`video/raw` config with `MODEL.components.pose_tracking`. `LocalizationModel.infer_stream(video_path=...)` yields
finalized OSL event batches from shot-local bidirectional windows; close the
iterator when stopping early. Training keeps ordinary video inputs, supports
multiview classification, and optionally caches exact clip extraction inside the
model. `warm-cache` explicitly prepares caches; old skeleton dataset types are removed.
Inference returns predictions in memory; use `save_predictions(...)` explicitly.
See the [extraction, caching, timing, and installation guide](../../docs/preprocessing/video-to-skeleton.md).
For an explicit pose trace and annotated prediction video from a trained
checkpoint, use the [single-video inspection script](../../tools/inference/README.md).
An already loaded `model.preprocessor.observe(callback)` context receives the
actual `(records, video_meta)` before graph conversion, including cache hits and
continuous sessions. Callbacks must not mutate records; the observer is removed
on context exit. Ordinary inference gains no implicit persistence.

The [Dallas pilot](../../docs/preprocessing/tennis-dallas.md) trains this graph
classifier and an RGB VideoMAEv2 baseline on the same match-disjoint clips.
For frame-array classification, configure AMP and mixup through
`TRAIN.execution.use_amp` and `TRAIN.execution.mixup_alpha`; legacy `TRAIN`
fields remain accepted. VideoMAEv2 selective unfreezing reaches the nested
encoder blocks in OpenGVLab's published model layout.
Native classification trainers use `TRAIN.selection.patience` (zero disables
validation early stopping) and `TRAIN.selection.min_delta` (default zero, absolute
metric units). They save the strict best validation checkpoint independently of
the stopping threshold and write `training_summary.json` alongside the checkpoint
directories. The guide includes a paired training script with an epoch cap and
validation-based stopping; test evaluation follows checkpoint selection.
The Dallas guide also provides video/graph action-spotting scripts using
`LocalizationModel`. E2E spotting honors `TRAIN.selection.patience` and `min_delta`
(both default zero); in mAP mode only scheduled measurements consume patience.
Set `TRAIN.execution.validation_seed` for fixed OpenCV validation windows. E2E
datasets also accept `TRAIN.execution.training_seed` for a repeatable training
pool indexed independently of shuffle order, allowing exact-clip pose-cache reuse.
Omitting the training seed preserves random requests. Dallas spotting scripts
default to a fixed pool and `read_write` caching, with explicit random/off options.
E2E inference accepts `DATA.common.splits.test.results: null` to return predictions
without writing prediction files; `save_predictions(...)` remains explicit.

## Feature pooling localization

`LocalizationModel` supports the NetVLAD/NetRVLAD and “++” reproduction recipes in
`opensportslib/configs/localization/feature-pooling/`. JSON feature inference
returns predictions for every half in memory; call `save_predictions(...)` to
persist them. Feature inputs use their sampling clock (2 Hz PCA512 or 1 Hz
Baidu). Whole-half feature records are supported; interval rebasing still
requires video inputs.

Feature pooling inference accepts batched and unbatched feature loaders,
preserves complete filenames and sample metadata, and processes every video in
each batch. A video with one feature window retains its time dimension.

Feature split configs may set `return_metrics: true` to obtain numeric
`a_mAP` and per-class arrays from `evaluate(...)`, on the official 0–1 scale.
The existing formatted-table default is retained when this flag is absent.
`DATA.inputs.video.params.lazy: true` opts into memory-mapped feature clips;
its indexing and replicated edges match the eager loader. The Lightning trainer
honors `TRAIN.epochs` and records completed epoch losses in `history.json`.

The localization campaign can override `TRAIN.epochs` to one for regression
checks while retaining the full scheduler horizon and warmup. T-DEED's scheduler
uses `TRAIN.scheduler.num_epochs` when present and otherwise the training epoch
count. The canonical configs and `train()` signature remain unchanged. See the
[Ibex workflow](../../docs/reproducibility/ibex/training.md) for publication and logs.

See the NetVLAD and NetVLAD++ method pages in `docs/reproductions/action-localization/`
for source revisions, paper target scope and the Slurm commands.

### First-epoch regression checks

For localization, set the existing `TRAIN.epochs` to `1` while retaining the
original `TRAIN.scheduler.num_epochs`, data, sampling and validation cadence.
A run bounded by the original scheduler horizon returns the latest checkpoint
and skips final evaluation. Validation that the recipe normally performs in the
first epoch is retained. The campaign launcher performs this override when a
usable baseline exists; no extra epoch-limit parameter is needed.

[Campaign workflow](../../docs/reproducibility/ibex/training.md).
