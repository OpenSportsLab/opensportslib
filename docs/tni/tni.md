# Training, Inference, and Evaluation

Research catalogs by task:
[Classification datasets](../datasets/classification/index.md) / [methods](../methods/classification/index.md),
[Localization datasets](../datasets/localization/index.md) / [methods](../methods/localization/index.md),
and [VQA datasets](../datasets/vqa/index.md) / [methods](../methods/vqa/index.md).

The Ibex SoccerNet campaign accepts shorter decoded sources and retains reference
limits for longer videos. Its recorded `metadata.frame_count_policy: available`
window applies consistently to E2E and T-DEED; labels keep their timestamps.
See the [dataset inventory](../datasets/index.md).

SoccerNet preparation now uses only the pinned 224p files without transcoding.
Validation records the original manifest FPS and the decoder FPS separately;
frame-indexed readers use the latter.
`frame_rate_policy: source` maps unchanged timestamps and benchmark durations to
each video's clock; original benchmark indices are retained in metadata. No
high-resolution fallback or source transcoding is performed. Uniform-25-FPS
paper equivalence remains unverified for this source variant.

For the T-DEED localization family, see [development and reproduction](../methods/tdeed/index.md):
canonical YAML recipes, frame-indexed data, deterministic checkpoints, evaluation
protocols and the local experiment campaign.

E2E-Spot's [paper-derived recipes](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/README.md) reuse the
existing localization lifecycle. The `gru_star` head adds the supplement's
multiscale GRU reconstruction; its unreleased settings and verification
requirements are recorded explicitly. Configs alone do not establish parity.
For precise E2E recipes, `extract_fps: -1` preserves native frames and explicit
event indices; `metric: precise` evaluates raw and NMS predictions in frame
units. Supply predictions to `evaluate(...)`, and save them separately through
`save_predictions(...)`.

Cluster dataset preparation, training and test execution are described in the
[Ibex reproducibility guide](../reproducibility/ibex/index.md).

This page covers the common lifecycle for the three implemented task wrappers. It uses real Python APIs; the `tools/training/` scripts provide equivalent command-line entry points.

For published checkpoint/config bundles, task wrappers also expose
`from_pretrained(repo_id, revision=..., device=...)`. The explicit revision keeps
`config.yaml` and `model.pth` together in one Hub snapshot. For example:

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel.from_pretrained(
    "OpenSportsLab/OSL-loc-TDEED", revision="v1-finediving-small-seed1",
    device="cpu",
)
```

## Before running

- Install the dependency profile required by your config. DALI requires an NVIDIA GPU; graph/tracking paths may require `--pyg`; X-VARS and Qwen VQA require separate dependency profiles.
- Use a canonical YAML under `opensportslib/configs/` or a compatible copy.
- Supply OSL JSON manifests and the media they reference. The package does not include a training dataset.
- Review [configuration](../config/configuration-guide.md) and [OSL JSON](../data/osl-json-format.md).

## Common lifecycle

```python
from opensportslib.apis import ClassificationModel

model = ClassificationModel(config="/path/to/config.yaml", weights=None)
checkpoint = model.train(train_set="/path/to/train.json", valid_set="/path/to/valid.json")
predictions = model.infer(test_set="/path/to/test.json", weights=checkpoint)
metrics = model.evaluate(test_set="/path/to/test.json", predictions=predictions)
model.save_predictions("/path/to/predictions.json", predictions)
```

Split arguments override the corresponding configured annotation path for that call. `infer()` does not implicitly save its returned payload. Pass a payload or saved path to `evaluate()` to avoid a second inference run.

For feature pooling localization, inference handles both batched and unbatched
loaders, including videos with one feature window. It retains complete filenames
and metadata and returns predictions for every video in the batch.

## Task routes

### Classification

For tennis stroke classification with online frozen skeleton extraction and the
existing graph classifier, see the
[dataset conversion and training launcher](../tools/tennis-classification.md).

Use `ClassificationModel` with `opensportslib/configs/classification/video.yaml`, `sngar_frames.yaml`, or `sngar_tracking.yaml` as the starting point matching your input modality. The script route is:

```bash
python tools/training/classification.py --config /path/to/classification.yaml \
  --train-set /path/to/train.json --valid-set /path/to/valid.json --test-set /path/to/test.json
```

### Localization / action spotting

Use `LocalizationModel`. The canonical configs include OpenCV and DALI video routes, feature-based CALF/NetVLAD routes, tracking action spotting, E2E SpoTTA, and selected HDF5 header spotters. Loader selection is not merely a preference: non-video modalities and CPU execution fall back to OpenCV where applicable.

```bash
python tools/training/localization.py --config /path/to/localization.yaml \
  --train-set /path/to/train.json --valid-set /path/to/valid.json --test-set /path/to/test.json
```

See [tracking action spotting](../spotting/tracking-action-spotting.md) and the [headers guide](../headers/README.md) for specialist routes.

For public tennis with model-owned pose/tracking, the localization examples use
[`OpenSportsLab/OSL-loc-tennis-public`](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-tennis-public)
at revision `swing-data`, configured for the local `tennis_action` annotations:
six classes covering near/far court bounces, serves, and swings. Both examples
select checkpoints by validation loss and run full spotting evaluation after
training. Follow the
[download and training commands](../preprocessing/video-to-skeleton.md#public-tennis-localization-training)
for the OpenCV or DALI example.

### VQA

Use `VQAModel` and first install either `opensportslib setup --vqa_xvars` or `opensportslib setup --vqa_qwen`. VQA training can resume a Hugging Face Trainer checkpoint.

```bash
python tools/training/vqa.py --config /path/to/vqa.yaml \
  --train-set /path/to/train.json --valid-set /path/to/valid.json \
  --resume-from-checkpoint /path/to/checkpoint
```

`--skip-infer` makes the script train only; `--use-wandb` opts into Weights & Biases logging. See the [VQA setup guide](../tools/vqa.md) for backend-specific data and feature requirements.

## Checkpoints and pretrained models

Pass a local checkpoint path or a Hugging Face model ID through `weights`. If no explicit config is supplied, a Hub model ID must provide a compatible OpenSportsLib `config.yaml`; a Transformers-only `config.json` is insufficient. The [model zoo](../model-zoo.md) links model cards and their recommended configurations.

## Multi-GPU and remote inference

Task behavior is controlled by canonical `SYSTEM` and `TRAIN.execution` settings; use the configuration reference rather than shell launchers not provided by this repository. SLURM wrappers are documented in the [SLURM guide](../reproducibility/ibex/allocations.md).

For remote prediction, construct a wrapper with `remote=...` and use its normal inference methods. The server owns model loading and accepts only inference; see [inference server](../server/inference-server.md). Hugging Face registration supports canonical and legacy rule-runner configs without weights, as well as learned checkpoints including `.pth.tar` files.

## Frozen skeleton action inputs

The existing graph classification and E2E spotting models also accept frozen
model-owned video-to-skeleton preprocessing with ordinary video annotations/loaders.
Training extracts clips live with optional exact-clip caching; inference can extract directly from a video. Windowed streaming retains
bidirectional lookahead and returns finalized event batches. See the
[video-to-skeleton guide](../preprocessing/video-to-skeleton.md) for installation,
examples, limitations, and the public-tennis benchmark procedure.
After training, the [single-video inspection script](https://github.com/OpenSportsLab/opensportslib/blob/112df33e44c093d51203f149290bca75d420622e/tools/inference/README.md)
exports actual model boxes/poses and overlays them with clip classifications or
timestamped localization events. It uses the checkpoint's saved configuration
and explicitly writes predictions, a pose trace and an annotated MP4.

For Dallas broadcasts, see the [binary classification pilot](../preprocessing/tennis-dallas.md):
three training games, one validation game, one test game, timestamp-preserving
swing/background clips, and paired RGB/graph training scripts.
The guide includes retraining until validation plateaus. Native classification
trainers honor `TRAIN.selection.patience` and `min_delta`, retaining the strict best
checkpoint while stopping on insufficient validation improvement. The epoch cap,
validation curve and stopping reason are recorded in `training_summary.json`.
For action spotting, use `tools/train/train_tennis_dallas_spotting_until_convergence.sh`.
It uses the original broadcast annotations, RegNetY-GSM/GRU versus pose/GIN/GRU,
fixed OpenCV validation windows (`TRAIN.execution.validation_seed`), and E2E
validation stopping (`TRAIN.selection.patience`/`min_delta`).
The spotting launcher repeats fixed training windows and reuses skeleton caches
by default. Set `TRAINING_SAMPLING=random` for fresh windows; Python exposes
`--training-sampling`, `--sampling-seed` and `--cache-mode`. The dataset-level
fixed-pool setting is `TRAIN.execution.training_seed`.

## Feature-based reproduction jobs

The [NetVLAD](../methods/netvlad/index.md) and
[NetVLAD++](../methods/netvladpp/index.md) pages register
NetVLAD/NetRVLAD and both “++” variants on the verified PCA512 and Baidu feature
releases. Each recipe has seeds 0–4. These jobs depend only on the corresponding
feature preparation, with separate dimension, clock, class and split checks.

See the [Ibex training guide](../reproducibility/ibex/training.md).

Remove `--dry-run` to submit. Add `--experiment ID` to select a recipe.
Feature JSON inference returns all halves in memory; saving remains explicit.
The new configs set `DATA.common.splits.test.return_metrics: true` for numeric
metrics (fractions), while paper comparisons use percentages. Existing configs
retain their formatted evaluation result when the flag is absent. Feature clips
can opt into `DATA.inputs.video.params.lazy: true` to avoid loading a whole large
feature release into RAM. The Lightning trainer honors `TRAIN.epochs`, keeps
an epoch history and evaluates the validation-selected checkpoint.

The full-catalog [Ibex workflow](../reproducibility/ibex/training.md) uses one seed
per experiment. One-epoch regression checks override `TRAIN.epochs` while
preserving the original scheduler horizon and warmup; T-DEED accepts the existing
`TRAIN.scheduler.num_epochs` horizon setting, defaulting to the training epoch
count. No separate stopping parameter is added to `train()` or canonical configs.

## One-epoch localization regression

The campaign launcher overrides `TRAIN.epochs` to `1` and retains the original
scheduler horizon in `TRAIN.scheduler.num_epochs`. Data sampling and ordinary
validation cadence remain unchanged. Bounded execution returns the latest
checkpoint and skips final test evaluation. A baseline requires completed train
and validation loss; incomplete histories cause full training. Exact equality
at the original recorded precision does not prove identical full training.

[Run or extend a campaign](../reproducibility/ibex/training.md).
