# Skeleton and graph classification: classification reproduction

[Method, original authors/papers and results](../../../methods/skeleton-classification/index.md) ·
[Classification reproduction catalog](../index.md)

## Experiment scope

Use the classification clips and their match-disjoint splits. Freeze and identify the pose/detection artifacts, tennis player selection and graph normalization. Exact-clip cache identity must include the actual media and pose weights.

**Dataset views:** [tennis](../../../datasets/classification/tennis/index.md) · [tennis-dallas](../../../datasets/classification/tennis-dallas/index.md).

## Recipes and inputs

- [examples/tennis/classification_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/tennis/classification_skeleton.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/skeleton-classification/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Compare classification scores for the four-class public Tennis or binary Dallas label head. Do not compare them with timestamped localization mAP.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

These are library baseline experiments without a separate published method target or measured reproduction release.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/classification/index.md) ·
[Method catalog](../../../methods/classification/index.md).
