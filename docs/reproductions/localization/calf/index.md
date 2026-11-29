# CALF: localization reproduction

[Method, original authors/papers and results](../../../methods/calf/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

The packaged recipe uses 17-class SoccerNet-v2 with PCA512 features. The original CALF paper's three-class SoccerNet-v1 results do not supply a matched target for that recipe.

**Dataset views:** [soccernet](../../../datasets/localization/soccernet/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/calf_resnetpca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/calf_resnetpca512.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/calf/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Record annotation version, class count, feature clock and the official matching-window convention. Report test metrics and seed aggregation for the selected task; do not relabel original v1 scores as v2 reproduction results.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

A training recipe and original paper results are documented; a matched independently measured OSL reproduction is unavailable.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
