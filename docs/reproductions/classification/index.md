# Classification reproductions

Clip, incident and group-activity classification with RGB, multi-view or tracking inputs.
Each method has a task-owned guide under `docs/reproductions/classification/<method>/index.md`.
Method cards retain original author/paper credit, numerical targets and available
artifact links; these guides describe the matching experiment scope and evidence.

| Reproduction guide | Dataset / input scope | Evidence status |
| --- | --- | --- |
| [VARS](vars/index.md) | mvfouls | Original-paper results and a separately reported OSL model card are available. A matched independently measured reproduction and GitHub run log remain unavailable. |
| [Tracking-based GAR](tracking-gar/index.md) | soccernet-gar | Runnable baseline recipes and paper targets are available. A new measured five-run OSL reproduction, paired release and per-run GitHub logs are not recorded. |
| [Video classification baselines](video-classification/index.md) | soccernet-gar, tennis-dallas | The GAR paper provides a relevant VideoMAEv2 comparison. No independent OSL reproduction bundle is recorded for these baselines. |
| [Skeleton and graph classification](skeleton-classification/index.md) | tennis, tennis-dallas | These are library baseline experiments without a separate published method target or measured reproduction release. |

## Comparing a reproduced run

Pin the task-specific data view and recipe, preserve the source evaluation
protocol, select checkpoints using validation and report independent seed results
and aggregation. Original-paper scores, artifact-card reports, measured OSL
reproductions and unpublished baselines retain separate labels.

[Datasets](../../datasets/classification/index.md) · [Methods](../../methods/classification/index.md) · [All reproductions](../index.md) · [Ibex execution and testing](../../reproducibility/ibex/index.md).
