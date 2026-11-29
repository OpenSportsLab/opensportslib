# X-VARS

**Authors:** Jan Held, Hani Itani, Anthony Cioppa, Silvio Giancola, Bernard Ghanem
and Marc Van Droogenbroeck. *X-VARS: Introducing Explainability in Football
Refereeing with Multi-Modal Large Language Model*, CVPR Workshops 2024.
[Original paper/citation](https://arxiv.org/abs/2404.06332) ·
[Paper HTML and result tables](https://arxiv.org/html/2404.06332v1).
Dataset: [SoccerNet-XFoul](../../datasets/vqa/xfoul/index.md).

## Method and implemented recipe

Fine-tuned CLIP-L/14 supplies spatio-temporal features and foul/severity prediction
priors to a Video-ChatGPT projection/decoder, then LoRA fine-tuning adapts answer
generation. OSL's recipe is [opensportslib/configs/vqa/xvars.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/xvars.yaml)
with `VQAModel`. Strict X-VARS features/prediction priors and sampled raw-video
Qwen-VL inputs are different routes. Original stage one fine-tunes CLIP on foul
classification; stage two freezes its weights while training projection/LLM
adaptation. The published inference artifact does not imply both stages have
been independently rerun with matching data.

## Original-paper comparisons

| Source experiment | Protocol / unit | Original result | Measured OSL |
| --- | --- | --- | --- |
| X-VARS explanation human study, Table 3 | 20 referees, 20 random clips each, 1–5 rating | Mean 3.8 (human explanations 4.0) | Not repeated |
| X-VARS severity, Table 4 | Single-view MVFouls test, accuracy / balanced accuracy (fractions) | 0.62 / 0.35 | Not measured |
| Fine-tuned CLIP-L/14 severity, Table 4 | Same classification head/test | 0.52 / 0.35 | Not measured |
| Fine-tuned CLIP-L/14 foul type, Table 4 | Eight-class foul type, accuracy / BA | 0.51 / 0.39 | Not measured |

The paper uses 16 frames around contact at 224p; no event tolerance applies to
these classification results. Seed/aggregation details are not established for a
matched OSL run. Prediction-prior versus no-prior explanation ablations are in
section 5.4; no separate registered OSL measurement is available. Human ratings,
classification accuracy and free-text QA are distinct metrics.

## Artifact-card reports and releases

[OSL-VQA-XFOUL-XVARS-lora](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora)
reports **72.24% accuracy / 50.00% balanced accuracy**. These are card claims,
not the paper's Table 3/4 values or newly measured OSL results. Its matching config
and supporting visual/decoder components are described in the
[Model Zoo](../../model-zoo.md#osl-vqa-xfoul-xvars-lora).
An immutable reviewed run bundle, complete independent seed ledger and GitHub log
for a matched reproduction are unavailable. Pin the config and adapter to the
same resolved commit when loading; a repository URL alone does not freeze it.

Component credit: Muhammad Maaz, Hanoona Rasheed, Salman Khan and Fahad Shahbaz
Khan, *Video-ChatGPT: Towards Detailed Video Understanding via Large Vision and
Language Models*, 2023 preprint ([paper/citation](https://arxiv.org/abs/2306.05424),
[code](https://github.com/mbzuai-oryx/Video-ChatGPT)); Alec Radford and collaborators,
CLIP ([full authors/paper](https://arxiv.org/abs/2103.00020)).
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import VQAModel

model = VQAModel(config="opensportslib/configs/vqa/xvars.yaml")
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
| `OSL-VQA-XFOUL-XVARS-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora/blob/52d5c6cb7890afa4cdd7a052345db25cf2d91bc0/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora/blob/52d5c6cb7890afa4cdd7a052345db25cf2d91bc0/config.yaml) | Not published |

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Visual question answering](../../reproductions/vqa/xvars/index.md).
