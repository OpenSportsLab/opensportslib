# Trained models

Find a released model, its matching configuration and the dataset/evaluation
protocol it supports. The catalog includes trained task models, config-only
methods and supporting components in separate sections.

Localization releases cover T-DEED, NetVLAD/NetRVLAD and NetVLAD++/NetRVLAD++.
The generated catalog below shows current experiment counts. Historical releases
retain their original identities. New paper experiments appear after evaluation
and publication; existing Tennis, BAS and header artifacts retain their scopes.

[Choose a dataset](datasets/index.md) · [Choose a method](methods/index.md) ·
[Reproduce an experiment](reproductions/index.md)

<!-- osl-releases:start -->
## Released models

Choose a method, then an explicit experiment revision. Weights, configs and predictions are linked to immutable commits. Reported model-card results and measured OpenSportsLib runs remain separate. Restricted repositories require access.

### Trained task models

| Model / method | Task | Release / access | Documentation |
|---|---|---|---|
| [NetVLAD / NetRVLAD](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/tree/1a63f5052c1007c9dc1693a0267e186b1c467741) | localization | 4 experiment versions | [Method and usage](methods/netvlad/index.md) |
| [NetVLAD++ / NetRVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/e2750d63aad1a617ca10230957e95ce6fcf16841) | localization | 4 experiment versions | [Method and usage](methods/netvladpp/index.md) |
| [MViTv2 / VARS](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2/tree/2fe70be591dc26267af4067b72bde1a5aa8f3212) | classification | Pinned artifact | [Method and usage](methods/vars/index.md) |
| [OSL-loc-snbas-2023-e2e](https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2023-e2e/tree/42dd642fd2342d18e9089595d704c93ed3943e82) | localization | Pinned artifact | [Method and usage](methods/e2espot/index.md) |
| [OSL-loc-snbas-2025-e2e](https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2025-e2e/tree/54e24a663a5a0ed057ef12cf16d9460d270ddc6e) | localization | Pinned artifact | [Method and usage](methods/e2espot/index.md) |
| [OSL-VQA-XFOUL-XVARS-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora/tree/52d5c6cb7890afa4cdd7a052345db25cf2d91bc0) | vqa | Pinned artifact | [Method and usage](methods/xvars/index.md) |
| [OSL-VQA-XFOUL-qwen3-8B-VL-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora/tree/8c7721ff5fd74a1ad27f64203aa3218c5f9f5db1) | vqa | Pinned artifact | [Method and usage](methods/qwen-vl/index.md) |
| [OSL-VQA-XFOUL-qwen2.5-7B-VL-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora/tree/d985a735fce0914839dba32f9408d46a3ab39f36) | vqa | Pinned artifact | [Method and usage](methods/qwen-vl/index.md) |
| [OSL-loc-tennis-public](https://huggingface.co/OpenSportsLab/OSL-loc-tennis-public/tree/a00b8454db0fd6b1f0d039274de8ecb541833b9b) | localization | Pinned artifact | [Method and usage](methods/e2espot/index.md) |
| [OSL-loc-e2e-Header-Spotting-FWWC19](https://huggingface.co/OpenSportsLab/OSL-loc-e2e-Header-Spotting-FWWC19/tree/17bd2defd06b5f7e219c01231a5cfc5c194cbdb4) | localization | Pinned artifact | [Method and usage](methods/e2espot/index.md) |
| [OSL-loc-e2e-spotta-Header-Spotting-FWWC19](https://huggingface.co/OpenSportsLab/OSL-loc-e2e-spotta-Header-Spotting-FWWC19/tree/d50fe40e5e79389bc491a55b08563a8222754de2) | localization | Pinned artifact | [Method and usage](methods/spotta/index.md) |
| [T-DEED](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/2aed0d477333aba347d49656039361fc95f3bfa8) | localization | 56 experiment versions; access required | [Method and usage](methods/tdeed/index.md) |
### Config-only methods

| Model / method | Task | Release / access | Documentation |
|---|---|---|---|
| [skeleton-header-max-recall](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall/tree/fdfa1273808618cc08890211cce523b7eb3d5577) | localization | Pinned artifact | [Method and usage](methods/header-rules/index.md) |
### Supporting components

| Model / method | Task | Release / access | Documentation |
|---|---|---|---|
| [base_model_videoChatGPT](https://huggingface.co/OpenSportsLab/base_model_videoChatGPT/tree/dc98504c5ccf52356c0de32c7c47b7a52a836681) | vqa | Pinned artifact | [Method and usage](methods/xvars/index.md) |
| [trained-clip-vit-large-patch14](https://huggingface.co/OpenSportsLab/trained-clip-vit-large-patch14/tree/e3b77541e0cfeeea8c56bd43f676fe41d78a3e3b) | vqa | Pinned artifact | [Method and usage](methods/xvars/index.md) |

A repository's `main` branch may be a version catalog. Load the experiment revision linked by its method page. A released artifact is not, by itself, proof of exact paper reproduction.
<!-- osl-releases:end -->

## Use a public checkpoint

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel.from_pretrained(
    "OpenSportsLab/OSL-loc-tennis-public",
    revision="a00b8454db0fd6b1f0d039274de8ecb541833b9b",
    device="cpu",
)
predictions = model.infer(video_path="clip.mp4", use_wandb=False)
model.save_predictions("predictions.json", predictions)
```

The Tennis checkpoint is an earlier swing model, distinct from the six-class
E2E-Spot paper benchmark. Use your own video and select the appropriate model
for your labels. Some releases require authorized access. Each method page links
experiment-specific weights, configs, predictions and available training history.


## Artifact notes

Reported scores below come from the original artifact cards; they are not new paper reproductions.

## OSL-cls-action-mvitv2

**Intended use:** video-based soccer action / event classification.

**Dataset/training source:** SoccerNet - MVFouls classification subset, using
video clips.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| Accuracy | 0.57 |
| Balanced Accuracy | 0.40 |
| Top-2 | 0.78 |

**Hugging Face:** [OpenSportsLab/OSL-cls-action-mvitv2](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-cls-action-mvitv2")
```

## OSL-loc-snbas-2023-e2e

**Intended use:** video-based soccer action spotting / localization.

**Dataset/training source:** SoccerNet - Ball Action Spotting 2023, using video
clips at 224p resolution. The model card reports two classes: `PASS` and
`DRIVE`.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| tight mAP | 71.48 |
| loose mAP | 85.62 |

**Hugging Face:** [OpenSportsLab/OSL-loc-snbas-2023-e2e](https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2023-e2e)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-loc-snbas-2023-e2e")
```

## OSL-loc-snbas-2025-e2e

**Intended use:** video-based soccer action spotting / localization.

**Dataset/training source:** SoccerNet - Ball Action Spotting 2025, using video
clips at 224p resolution. The model card reports twelve classes: `PASS`,
`DRIVE`, `HEADER`, `HIGH PASS`, `OUT`, `CROSS`, `THROW IN`, `SHOT`,
`BALL PLAYER BLOCK`, `PLAYER SUCCESSFUL TACKLE`, `FREE KICK`, and `GOAL`.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| tight mAP | 47.98 |
| loose mAP | 58.35 |

**Hugging Face:** [OpenSportsLab/OSL-loc-snbas-2025-e2e](https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2025-e2e)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-loc-snbas-2025-e2e")
```

## OSL-VQA-XFOUL-XVARS-lora

**Intended use:** soccer visual question answering focused on foul analysis and
referee-style explanations.

**Dataset/training source:** OSL-XFoul, using video clips and VQA supervision.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| Accuracy | 72.24% |
| Balanced Accuracy | 50.00% |

**Hugging Face:** [OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora")
```

Recommended config:

```python
config="opensportslib/configs/vqa/xvars.yaml"
```

## OSL-VQA-XFOUL-qwen2.5-7B-VL-lora

**Intended use:** native end-to-end soccer visual question answering with Qwen
VL.

**Dataset/training source:** OSL-XFoul, using video clips and VQA supervision.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| Accuracy | 65.77% |
| Balanced Accuracy | 36.59% |

**Hugging Face:** [OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora")
```

Recommended config:

```python
config="opensportslib/configs/vqa/qwen3_vl_native.yaml"
```

## OSL-VQA-XFOUL-qwen3-8B-VL-lora

**Intended use:** native end-to-end soccer visual question answering with Qwen
VL.

**Dataset/training source:** OSL-XFoul, using video clips and VQA supervision.

**Reported metrics:**

| Metric | Score |
| --- | --- |
| Accuracy | 69.96% |
| Balanced Accuracy | 48.33% |

**Hugging Face:** [OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora)

```python
myModel.load_weights(weights="OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora")
```

Recommended config:

```python
config="opensportslib/configs/vqa/qwen3_vl_native.yaml"
```


## skeleton-header-max-recall

The config-only repository is manually gated. Its verified release is
[`fdfa1273808618cc08890211cce523b7eb3d5577`](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall/blob/fdfa1273808618cc08890211cce523b7eb3d5577/config.yaml); an authorized Hub account is required.

**Hugging Face:** [OpenSportsLab/skeleton-header-max-recall](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall)

This inference-only, rule-based algorithm detects headers from player-joint and
ball HDF5 tracking inputs on CPU. The published config selects
`h5_header_skeleton_max_recall` and the label `header`. It contains no learned
checkpoint and does not support training. **Reported scores: Not reported.**

The repository is gated. Request access on its Hugging Face page and, once
approved, authenticate your local Hugging Face client before downloading. Use an
OSL manifest referencing your own player-joint and ball HDF5 files; see the
[HDF5 header spotting guide](headers/README.md) for the input format.

Download only the config and replace its machine-specific data paths:

```python
from huggingface_hub import hf_hub_download
from opensportslib.apis import Config, LocalizationModel

config_path = hf_hub_download(
    repo_id="OpenSportsLab/skeleton-header-max-recall",
    filename="config.yaml",
)
config = Config.from_file(config_path)
config.update(
    data={
        "data_root": "/path/to/tracking",
        "test_set": "/path/to/header_manifest.json",
    },
    runtime={"device": "cpu"},
)
model = LocalizationModel(config=config, weights=None)
predictions = model.infer(use_wandb=False)
model.save_predictions(output_path="header_predictions.json", predictions=predictions)
```

Use `Config.from_file` for this downloaded config: `Config.from_pretrained`
remembers the repository as a weight source, whereas this algorithm has no
weights to load.

**Server loading:** Register this repository as a localization model. The server
recognizes its canonical `MODEL.metadata.runner` and loads it with `weights=None`.
Gated access still requires an approved Hugging Face token. Existing deployments
must include the config-only loading fix before using this registration path;
see [model registration](server/inference-server.md#register-models).

## OSL-loc-tennis-public

**Hugging Face:** [OpenSportsLab/OSL-loc-tennis-public](https://huggingface.co/OpenSportsLab/OSL-loc-tennis-public)

The repository contains `config.yaml` and `model.pt` for E2E tennis spotting.
The published config specifies the `rny002_gsm` backbone, a GRU head, the labels
`no_swing` and `swing`, and a DALI video loader. Its sampling uses an 11-frame
clip at an extraction rate of 2 fps. The current config loader migrates the
published legacy config when loading it.

**Training source: Not reported. Reported scores: Not reported.** The repository
has no model card; the architecture and labels above come from its config.

Set local annotations and the root used to resolve their video paths before
constructing the model. `Config.from_pretrained` downloads the config and
remembers the repository ID; constructing `LocalizationModel` then loads the
checkpoint.

```python
from opensportslib.apis import Config, LocalizationModel

config = Config.from_pretrained("OpenSportsLab/OSL-loc-tennis-public")
config.update(
    data={
        "data_root": "/path/to/tennis/videos",
        "test_set": "/path/to/tennis/test.json",
    },
    runtime={"device": "cpu"},
)
model = LocalizationModel(config=config)
predictions = model.infer(use_wandb=False)
model.save_predictions(output_path="tennis_predictions.json", predictions=predictions)
```

The CPU example uses the library's OpenCV fallback. To use the published DALI
route, install GPU support and DALI with `opensportslib setup --dali`, and select
`device="cuda"`. Provide an [OSL JSON](data/osl-json-format.md) test manifest
whose video paths resolve under your chosen data root.

## base_model_videoChatGPT

**Hugging Face:** [OpenSportsLab/base_model_videoChatGPT](https://huggingface.co/OpenSportsLab/base_model_videoChatGPT)

This is the decoder and tokenizer bundle used by the X-VARS VQA backend. The
repository contains `config.json`, sharded safetensors weights, their index, and
tokenizer files. **Training source: Not reported. Reported scores: Not reported.**

The canonical `opensportslib/configs/vqa/xvars.yaml` already selects this
repository. The relevant component setting is:

```yaml
MODEL:
  components:
    llm_decoder:
      params:
        repo_id: OpenSportsLab/base_model_videoChatGPT
```

This is a fragment to apply to the X-VARS config, not a complete task config.
The decoder works with the configured visual encoder, projector, and task
adapter. See [X-VARS setup and artifact flow](tools/vqa.md) for the workflow and
[OSL-VQA-XFOUL-XVARS-lora](#osl-vqa-xfoul-xvars-lora) for the task adapter.

## trained-clip-vit-large-patch14

**Hugging Face:** [OpenSportsLab/trained-clip-vit-large-patch14](https://huggingface.co/OpenSportsLab/trained-clip-vit-large-patch14)

This repository supplies `model.pth.tar` for the CLIP ViT-L/14 visual encoder
used by the X-VARS configuration. **Training source: Not reported. Reported
scores: Not reported.**

The canonical `opensportslib/configs/vqa/xvars.yaml` selects the checkpoint and
its corresponding architecture through these component settings:

```yaml
MODEL:
  components:
    video_encoder:
      load:
        weights_path: OpenSportsLab/trained-clip-vit-large-patch14
      params:
        vision_tower: openai/clip-vit-large-patch14
```

Apply this fragment to the X-VARS config. Its visual-checkpoint resolver downloads
`model.pth.tar` from the repository; `vision_tower` identifies the architecture
and image processor used with those weights. The encoder supplies video features
to the VQA pipeline. See [X-VARS setup and artifact flow](tools/vqa.md) for feature
extraction and index preparation.

## Research provenance by method

- [VARS and MViTv2 multi-view classifier](methods/vars/index.md)
- [X-VARS](methods/xvars/index.md) and [native Qwen-VL](methods/qwen-vl/index.md)
- [Tracking GAR](methods/tracking-gar/index.md) and [video classifiers](methods/video-classification/index.md)
- [Skeleton baselines](methods/skeleton-classification/index.md), [header rules](methods/header-rules/index.md), and [SpoTTA](methods/spotta/index.md)

The method pages distinguish original-paper scores from the artifact-card reports
listed here. Dataset pages state whether those reports use a matching release.
