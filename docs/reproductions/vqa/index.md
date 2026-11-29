# Visual question answering reproductions

Question answering and explanation with native visual inputs or cached features.
Each method has a task-owned guide under `docs/reproductions/vqa/<method>/index.md`.
Method cards retain original author/paper credit, numerical targets and available
artifact links; these guides describe the matching experiment scope and evidence.

| Reproduction guide | Dataset / input scope | Evidence status |
| --- | --- | --- |
| [X-VARS](xvars/index.md) | xfoul | Original paper comparisons and public pinned LoRA/config artifacts exist. A matched new measured reproduction with complete independent-seed logs is not recorded. |
| [Native Qwen-VL](qwen-vl/index.md) | xfoul | Public pinned sports LoRA/config artifacts and card reports are documented; matched measured reproduction logs are unavailable. |
| [Qwen with X-VARS features](qwen-xvars/index.md) | xfoul | Inference and LoRA recipes exist; the composition is unpublished and has no recorded verified reproduction artifact bundle. |

## Comparing a reproduced run

Pin the task-specific data view and recipe, preserve the source evaluation
protocol, select checkpoints using validation and report independent seed results
and aggregation. Original-paper scores, artifact-card reports, measured OSL
reproductions and unpublished baselines retain separate labels.

[Datasets](../../datasets/vqa/index.md) · [Methods](../../methods/vqa/index.md) · [All reproductions](../index.md) · [Ibex execution and testing](../../reproducibility/ibex/index.md).
