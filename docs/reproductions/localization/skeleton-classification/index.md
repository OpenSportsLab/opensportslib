# Skeleton and graph localization: localization reproduction

[Method, original authors/papers and results](../../../methods/skeleton-classification/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Configure the skeleton/graph sequence recipe for timestamped swing labels, source bounds and native frame sampling. The shared family also supports clip classification, which uses a different output and target protocol.

**Dataset views:** [tennis-dallas](../../../datasets/localization/tennis-dallas/index.md).

## Recipes and inputs

- [examples/tennis/localization_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/tennis/localization_skeleton.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/skeleton-classification/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Report event-position metrics with the chosen tolerance, dataset revision, preprocessing and checkpoint selection. Classification accuracy from the companion clips is not localization performance.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

This is an unpublished library localization baseline without a recorded paper target or measured reproduction release.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
