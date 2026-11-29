# Native Qwen-VL sports VQA

**Original model credit:** Shuai Bai, Keqin Chen, Xuejing Liu and collaborators,
*Qwen2.5-VL Technical Report*, 2025
([full authors/citation](https://arxiv.org/abs/2502.13923)); Shuai Bai, Yuxuan Cai,
Ruizhe Chen and collaborators, *Qwen3-VL Technical Report*, 2025
([full authors/citation](https://arxiv.org/abs/2511.21631)).
[Author implementation](https://github.com/QwenLM/Qwen3-VL).
These sports LoRA adaptations have no separate original method paper.

## Method and experiments

OSL's native `VQAModel` route consumes raw videos/frames through the checkpoint's
processor. It supports native supervised fine-tuning/LoRA and inference, with
model-specific frame/pixel/token limits. Do not route native Qwen-VL through the
X-VARS feature cache. Recipe:
[opensportslib/configs/vqa/qwen3_vl_native.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen3_vl_native.yaml);
[opensportslib/configs/vqa/qwen_sngar_frames.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen_sngar_frames.yaml) selects GAR frame
arrays for configured VQA. Its existence is not a published GAR VQA benchmark.

| Experiment / evidence | Dataset and variant | Original sports-paper target | Card accuracy / BA (%) | Measured OSL |
| --- | --- | --- | --- | --- |
| XFoul LoRA | Qwen2.5-VL-7B | Not reported | 65.77 / 36.59 | Not measured |
| XFoul LoRA | Qwen3-VL-8B | Not reported | 69.96 / 48.33 | Not measured |
| GAR frame-array VQA | Native Qwen3-VL processor | N/A: configured extension | Unreported | Not measured |

These card figures are not Qwen technical-report benchmark results. Exact task
head/question subset, media pin, split, sampling, seed count and aggregation are
not established for a paper-matched comparison. Keep 224p/720p source and processor
working resolution explicit. Relevant general-model tables remain in the linked
technical reports; they are not targets on XFoul.

## Artifacts

[Qwen2.5 sports LoRA](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora) ·
[Qwen3 sports LoRA](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora).
Load the paired config/adapter from the same pinned revision as described in the
[Model Zoo](../../model-zoo.md). Stable GitHub run logs, independent measured
reproduction scores and seed aggregates are unavailable for these card reports.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import VQAModel

model = VQAModel(config="opensportslib/configs/vqa/qwen3_vl_native.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.


## Pinned artifact availability

The following file paths and commits were checked on 2026-10-28 without downloading
weights. These public artifacts retain their **model-card-reported** scores; file
availability does not add an independently measured reproduction or a run log.

| Artifact | Weights (HF) | Matching inference config (HF) | GitHub run log |
| --- | --- | --- | --- |
| `OSL-VQA-XFOUL-qwen2.5-7B-VL-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora/blob/d985a735fce0914839dba32f9408d46a3ab39f36/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora/blob/d985a735fce0914839dba32f9408d46a3ab39f36/config.yaml) | Not published |
| `OSL-VQA-XFOUL-qwen3-8B-VL-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora/blob/8c7721ff5fd74a1ad27f64203aa3218c5f9f5db1/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora/blob/8c7721ff5fd74a1ad27f64203aa3218c5f9f5db1/config.yaml) | Not published |

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Visual question answering](../../reproductions/vqa/qwen-vl/index.md).
