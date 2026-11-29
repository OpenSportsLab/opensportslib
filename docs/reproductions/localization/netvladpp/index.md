# NetVLAD++ / NetRVLAD++: localization reproduction

[Method, original authors/papers and results](../../../methods/netvladpp/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Preserve before/after temporal pooling, feature clock and projection. The experiment matrix also lists Baidu variants; their additional feature training data and missing matched paper targets must stay explicit.

**Dataset views:** [soccernet](../../../datasets/localization/soccernet/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/feature-pooling/soccernet_netvladpp_resnet_pca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/feature-pooling/soccernet_netvladpp_resnet_pca512.yaml)
- [opensportslib/configs/localization/feature-pooling/soccernet_netrvladpp_resnet_pca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/feature-pooling/soccernet_netrvladpp_resnet_pca512.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/netvladpp/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Use seeds 0–4, the configured validation selection, fixed NMS and official SoccerNet metrics. Compare PCA means with PCA targets, not the raw-ResNet best-of-five result.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Four single-seed experiment versions are released with measured results, weights, configs and OSL predictions.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
