# Localization and spotting datasets

Timestamped events in sports videos or tracking streams. Preserve the
source clock, split, label space and matching tolerance listed on each card.

Dataset leaderboards pair paper references with recorded OpenSportsLib results,
trained weights/configs and first-epoch evidence. Main recipes, controlled
ablations and historical releases are separate. The same result tables are
published in the corresponding OpenSportsLab Hugging Face dataset READMEs.
Queued or blocked runs remain explicit, and current training logs are identified
as archived on Ibex until their GitHub publication. Refresh instructions are in
the [dataset result-table guide](../../reproducibility/ibex/training.md#dataset-result-tables).

| Dataset view | Task / input | Availability / evidence |
| --- | --- | --- |
| [FineDiving](finediving/index.md) | Four-class precise spotting | Gated converted RGB clips |
| [FineGym](finegym/index.md) | FG-Full / FG-Start spotting | Incomplete; original-source recovery required |
| [FigureSkating](figureskating/index.md) | FS-Comp / FS-Perf | Gated shared-broadcast release |
| [Public Tennis](tennis/index.md#collection-samples-and-protocol) | Six-class precise spotting | Validated pinned 1080p source |
| [SoccerNet](soccernet/index.md) | Seventeen-class action spotting | 224p RGB / PCA512 / legacy Baidu features |
| [SoccerNet Ball Action Spotting](soccernetball/index.md) | Year-specific dense ball events | Gated 2024 view; paper annotation discrepancy |
| [SN-GAR spotting derivatives](sngar-spotting/index.md) | Whole-match video / tracking event spotting | Gated paired views; distinct from GAR classification |
| [Dallas Tennis](tennis-dallas/index.md#collection-and-protocols) | Single-class swing timestamps | Gated five-game localization view |
| [Private header tracking](header-tracking/index.md) | Header events from 3D joints and ball states | Private HDF5 inputs; public scoring annotations |

Video, precomputed features, and tracking remain separate input settings.
The [localization methods](../../methods/localization/index.md) identify the
implemented recipes and protocol-specific paper comparisons.

[All datasets](../index.md) · [Corresponding methods](../../methods/localization/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/localization/index.md).
