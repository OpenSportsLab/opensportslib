# Method catalog

Methods are grouped by their prediction task. A shared method family can appear
in several task groups while retaining one authoritative page. Each page credits
the original method and links supported dataset protocols,
training recipes, paper comparisons and available inference artifacts. Shared
components receive credit within the user-facing method that uses them.

## Classification

[Browse classification methods](classification/index.md).

| Method | Task / input | Evidence status |
| --- | --- | --- |
| [VARS](vars/index.md) | Multi-view foul classification | Original-paper results and separate OSL artifact reports |
| [Tracking GAR](tracking-gar/index.md) | Graph-based group-activity classification | Five-run paper targets; one-seed OSL example |
| [Video classification baselines](video-classification/index.md) | Single-view RGB classification | VideoMAE/v2, CLIP and DINOv3 component credit |
| [Skeleton / graph baselines](skeleton-classification/index.md#supported-experiments) | Classification of derived player poses | Unpublished OSL Tennis/Dallas adaptations |

## Localization and spotting

[Browse localization and spotting methods](localization/index.md).

| Method | Task / input | Evidence status |
| --- | --- | --- |
| [T-DEED](tdeed/index.md) | RGB precise event spotting | Released experiments and separate historical FineDiving runs |
| [E2E-Spot](e2espot/index.md) | RGB event spotting | Original-paper recipes; BAS is a library extension |
| [NetVLAD / NetRVLAD](netvlad/index.md) | Feature-based action spotting | PCA target and controlled feature variants |
| [NetVLAD++ / NetRVLAD++](netvladpp/index.md) | Temporally aware feature pooling | Explicit feature and residual-free variants |
| [CALF](calf/index.md) | Context-aware feature spotting | Original v1 targets and distinct packaged v2 recipe |
| [SpoTTA](spotta/index.md) | Test-time adaptation of E2E-Spot | Implemented route; verified publication target unavailable |
| [Header rules](header-rules/index.md) | 3D skeletal/ball header spotting | Seven single-game diagnostics; config-only artifact |
| [Skeleton / graph baselines](skeleton-classification/index.md#supported-experiments) | Configured framewise swing localization | Shared family with classification; unpublished adaptation |

## Visual question answering

[Browse visual question answering methods](vqa/index.md).

| Method | Task / input | Evidence status |
| --- | --- | --- |
| [X-VARS](xvars/index.md) | Refereeing VQA with CLIP/Video-ChatGPT features | Original human/classification studies and separate artifact report |
| [Native Qwen-VL](qwen-vl/index.md) | Raw video/frame VQA | Model-family attribution and sports LoRA artifact reports |
| [Qwen + X-VARS features](qwen-xvars/index.md) | Cached-feature VQA | Unpublished OSL composition |

Paper results, model-card reports and measured library runs are distinct.
Unknown scores or artifacts remain explicit. See [datasets](../datasets/index.md),
[Model Zoo](../model-zoo.md), [Ibex execution/testing](../reproducibility/ibex/index.md)
and the [method-card contribution template](template.md).
