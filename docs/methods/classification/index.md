# Classification methods

Methods predict clip/incident labels or group activities. RGB, multi-view
video and tracking graphs are alternative input modalities within this task.

| Method | Task / input | Availability / evidence |
| --- | --- | --- |
| [VARS](../vars/index.md) | Multi-view foul classification | Original-paper results and separate OSL artifact reports |
| [Tracking GAR](../tracking-gar/index.md) | Graph-based group-activity classification | Five-run paper targets; one-seed OSL example |
| [Video classification baselines](../video-classification/index.md) | Single-view RGB classification | VideoMAE/v2, CLIP and DINOv3 component credit |
| [Skeleton / graph baselines](../skeleton-classification/index.md#supported-experiments) | Classification of derived player poses | Unpublished OSL Tennis/Dallas adaptations |

Use the corresponding [classification dataset view](../../datasets/classification/index.md).
A tracking-input classifier is not a trajectory-tracking method.

[All methods](../index.md) · [Corresponding datasets](../../datasets/classification/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/classification/index.md).
