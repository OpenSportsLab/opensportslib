# VARS: multi-view foul classification

**Authors:** Jan Held, Anthony Cioppa, Silvio Giancola, Abdullah Hamdi, Bernard
Ghanem and Marc Van Droogenbroeck. *VARS: Video Assistant Referee System for
Automated Soccer Decision Making From Multiple Views*, CVPR Workshops 2023.
[Paper and BibTeX](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/html/Held_VARS_Video_Assistant_Referee_System_for_Automated_Soccer_Decision_Making_CVPRW_2023_paper.html) ·
[Author code](https://github.com/SoccerNet/VARS).
Dataset: [SoccerNet-MVFouls](../../datasets/classification/mvfouls/index.md).

## Method and supported recipe

Encode synchronized camera views, aggregate view features, classify foul type
and/or severity. OSL's [opensportslib/configs/classification/video.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/classification/video.yaml)
uses MViTv2-S, max aggregation and an eight-way action head. The original paper
compares ResNet, R(2+1)D and MViT encoders, mean/max pooling, single/multi-task
heads and live/replay combinations. OSL's chosen encoder/head is a configuration
of that family; a published OSL checkpoint is not evidence for every paper ablation.

## Original-paper results

Paper held-out test, RGB clips, reported accuracy / balanced accuracy as fractions.
These are **multi-task, max-pooling** entries from Tables 4–5, not the separate
three-view inference-only analysis in Table 6. Preserve paper frame sampling,
view selection and 8-class versus 4-class head definitions. Source seeds and
aggregation are not established in the OSL artifact record.

| Paper experiment | Foul type accuracy / BA | Severity accuracy / BA | Measured OSL |
| --- | --- | --- | --- |
| MViT + max, multi-task | 0.45 / 0.39 | 0.43 / 0.34 | Not measured |
| MViT + mean, multi-task | 0.44 / 0.40 | 0.38 / 0.31 | Not measured |

See original Tables 2–6 for all encoders, single-task heads and view ablations.
The current eight-way recipe does not by itself implement the full multi-task
reproduction protocol; the manifest also carries Unknown/ambiguous labels which
require the configured filtering policy.

## Artifact-card report

[OSL-cls-action-mvitv2](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2)
reports **0.57 accuracy / 0.40 balanced accuracy / 0.78 top-2** on its described
MVFouls action subset. Those are card-reported fractions; complete seed, input
revision, and matching paper-table provenance are unavailable. They are not
assigned to either original table row above. The artifact provides its config;
a stable matched GitHub run log and new measured reproduction are unavailable.

Component credit: Yanghao Li, Chao-Yuan Wu, Haoqi Fan, Karttikeya Mangalam, Bo
Xiong, Jitendra Malik and Christoph Feichtenhofer, *MViTv2: Improved Multiscale
Vision Transformers for Classification and Detection*, CVPR 2022
([paper/citation](https://openaccess.thecvf.com/content/CVPR2022/html/Li_MViTv2_Improved_Multiscale_Vision_Transformers_for_Classification_and_Detection_CVPR_2022_paper.html)).
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import ClassificationModel

model = ClassificationModel(config="opensportslib/configs/classification/video.yaml")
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
| `OSL-cls-action-mvitv2` | [weights](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2/blob/2fe70be591dc26267af4067b72bde1a5aa8f3212/model.pth.tar) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2/blob/2fe70be591dc26267af4067b72bde1a5aa8f3212/config.yaml) | Not published |

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Classification](../../reproductions/classification/vars/index.md).
