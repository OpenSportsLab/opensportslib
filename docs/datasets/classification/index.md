# Classification datasets

Clip, incident and group-activity classification. Each row identifies the
classification view of a dataset; localization labels and splits are separate
protocols even when they originate from the same collection.

| Dataset view | Task / input | Availability / evidence |
| --- | --- | --- |
| [SoccerNet-MVFouls](mvfouls/index.md) | Single-view / multi-view foul incidents | Gated legacy OSL JSON |
| [SoccerNet-XFoul](xfoul/index.md#collection-samples-and-tasks) | Foul-property labels accompanying the QA data | 224p / 720p; retain unknown/ambiguous-label policy |
| [SoccerNet-GAR](soccernet-gar/index.md) | Ten-class group activity; RGB or player/ball tracking | Four gated representations |
| [Public Tennis](tennis/index.md#four-class-classification-derivative) | Four-class serve/swing clips | Separate earlier derivative; not the 1080p spotting release |
| [Dallas Tennis](tennis-dallas/index.md#collection-and-protocols) | Binary swing/background clips | Gated; inferred background is weak supervision |

Tracking is an input modality for GAR and skeleton classifiers. Their
prediction task is activity classification, not player/ball trajectory estimation.
Use the [classification methods](../../methods/classification/index.md) with the
matching label head and release.

[All datasets](../index.md) · [Corresponding methods](../../methods/classification/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/classification/index.md).
