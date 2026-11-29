# VARS: classification reproduction

[Method, original authors/papers and results](../../../methods/vars/index.md) ·
[Classification reproduction catalog](../index.md)

## Experiment scope

Reproduce foul-type and offence/severity experiments separately. Preserve incident-level splits, synchronized views, label filtering and mean/max view aggregation. The configured MViTv2-S action head is not the entire original multi-task ablation matrix.

**Dataset views:** [mvfouls](../../../datasets/classification/mvfouls/index.md).

## Recipes and inputs

- [opensportslib/configs/classification/video.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/classification/video.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/vars/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Report accuracy, balanced accuracy and top-k only for the stated head. Keep fractions versus percentages explicit and record the original seed/aggregation limitations.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Original-paper results and a separately reported OSL model card are available. A matched independently measured reproduction and GitHub run log remain unavailable.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/classification/index.md) ·
[Method catalog](../../../methods/classification/index.md).
