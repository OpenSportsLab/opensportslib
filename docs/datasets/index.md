# Dataset catalog

Choose a task, then a dataset view, representation and split protocol. A family
used by several tasks has a card under each task folder, with links between its
related views. Dataset cards live at `docs/datasets/<task>/<dataset>/index.md`.
Cards identify the original authors/paper, converted release, sample/event counts,
media and clocks, access terms and supported OpenSportsLib retrieval. Counts and
availability refer to the immutable metadata revisions and audit scopes on each
card. Live download progress stays in the operator reports.

## Classification

[Browse classification datasets](classification/index.md).

| Dataset view | Task / input | Availability |
| --- | --- | --- |
| [SoccerNet-MVFouls](classification/mvfouls/index.md) | Single-view / multi-view foul incidents | Gated legacy OSL JSON |
| [SoccerNet-XFoul](classification/xfoul/index.md#collection-samples-and-tasks) | Foul-property labels accompanying the QA data | 224p / 720p; retain unknown/ambiguous-label policy |
| [SoccerNet-GAR](classification/soccernet-gar/index.md) | Ten-class group activity; RGB or player/ball tracking | Four gated representations |
| [Public Tennis](classification/tennis/index.md#four-class-classification-derivative) | Four-class serve/swing clips | Separate earlier derivative; not the 1080p spotting release |
| [Dallas Tennis](classification/tennis-dallas/index.md#collection-and-protocols) | Binary swing/background clips | Gated; inferred background is weak supervision |

## Localization and spotting

[Browse localization and spotting datasets](localization/index.md).

| Dataset view | Task / input | Availability |
| --- | --- | --- |
| [FineDiving](localization/finediving/index.md) | Four-class precise spotting | Gated converted RGB clips |
| [FineGym](localization/finegym/index.md) | FG-Full / FG-Start spotting | Incomplete; original-source recovery required |
| [FigureSkating](localization/figureskating/index.md) | FS-Comp / FS-Perf | Gated shared-broadcast release |
| [Public Tennis](localization/tennis/index.md#collection-samples-and-protocol) | Six-class precise spotting | Validated pinned 1080p source |
| [SoccerNet](localization/soccernet/index.md) | Seventeen-class action spotting | 224p RGB / PCA512 / legacy Baidu features |
| [SoccerNet Ball Action Spotting](localization/soccernetball/index.md) | Year-specific dense ball events | Gated 2024 view; paper annotation discrepancy |
| [SN-GAR spotting derivatives](localization/sngar-spotting/index.md) | Whole-match video / tracking event spotting | Gated paired views; distinct from GAR classification |
| [Dallas Tennis](localization/tennis-dallas/index.md#collection-and-protocols) | Single-class swing timestamps | Gated five-game localization view |
| [Private header tracking](localization/header-tracking/index.md) | Header events from 3D joints and ball states | Private HDF5 inputs; public scoring annotations |

## Visual question answering

[Browse visual question answering datasets](vqa/index.md).

| Dataset view | Task / input | Availability |
| --- | --- | --- |
| [SoccerNet-XFoul](vqa/xfoul/index.md) | Refereeing questions, answers and explanations | 224p / 720p Parquet and video shards |

## Shared sources

[Raw source collections](sources/index.md), including [PFF FC](sources/pff-fc/index.md),
are listed separately from task-ready benchmarks.

## Reading results fairly

Dataset leaderboards separate **original-paper scores**, **artifact-card reports**
and **measured OSL runs**. They cover relevant supported comparisons rather than
claiming an exhaustive global ranking. A paper's result requires its exact
labels, splits, input version, preprocessing, metric/tolerance and seed aggregation.
Logical intervals, event-window clips, whole broadcasts and TAR shards are
different counting units. RGB and features with additional training data remain
separate settings.

**Not measured**, **Not released**, **Not published**, **Not reported** and
**N/A for an unpublished extension** have distinct meanings. No absent checkpoint,
config or GitHub log is represented by a speculative release URL. Historical
FineDiving runs have immutable evidence but precede the clean dataset restart.

## Portable downloads

Use each card's pinned public `download_dataset_split_from_hf` example. Return
values `json_path` and `output_dir` identify the real local manifest and media
root. JSON downloads follow manifest inputs; Parquet downloads restore shard
contents. Metadata-only downloads do not make media available. Raw/legacy/private
sources require the conversion or access step stated on their card.

See the [HF transfer API/workflow](../tools/hf-dataset-transfer.md),
[OSL JSON format](../data/osl-json-format.md), [method catalog](../methods/index.md)
and [Ibex preparation, training and tests](../reproducibility/ibex/index.md).
[Dataset-card template and contribution requirements](template.md).

The checked metadata hashes/counts are retained in the
[metadata audit](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/catalog/dataset-metadata.json).
The audit reads annotations only and does not certify media decoding or paper reproduction.
