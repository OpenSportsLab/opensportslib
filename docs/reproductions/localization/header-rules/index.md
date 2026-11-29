# Rule-based 3D header spotting: localization reproduction

[Method, original authors/papers and results](../../../methods/header-rules/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Provide authorized player-joint and ball HDF5 measurements, their coordinate/missing-value conventions and UTC-to-video alignment. Use the exact millisecond scoring annotations and named rule variant. These rules have no training stage.

**Dataset views:** [header-tracking](../../../datasets/localization/header-tracking/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/h5_header_distance.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/h5_header_distance.yaml)
- [opensportslib/configs/localization/h5_header_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/h5_header_skeleton.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/header-rules/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Retain the documented header matching tolerance and tight-average schedule. The single-game diagnostics include tuned thresholds and do not establish held-out generalization.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Variant diagnostics are recorded on the method card. The Hub artifact is config-only and gated; raw tracking and a standalone paper target are unavailable.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
