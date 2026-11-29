# NetVLAD / NetRVLAD: localization reproduction

[Method, original authors/papers and results](../../../methods/netvlad/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Choose PCA512 or Baidu features and the pooling variant. The method matrix includes the corresponding Baidu recipes. Feature dimensions, native clocks, projection and visibility availability are part of the experiment identity.

**Dataset views:** [soccernet](../../../datasets/localization/soccernet/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/feature-pooling/soccernet_netvlad_resnet_pca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/feature-pooling/soccernet_netvlad_resnet_pca512.yaml)
- [opensportslib/configs/localization/feature-pooling/soccernet_netrvlad_resnet_pca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/feature-pooling/soccernet_netrvlad_resnet_pca512.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/netvlad/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Run seeds 0–4 and compare the appropriate loose average-mAP mean. Keep raw-ResNet best-of-five targets separate from PCA means; unmatched Baidu/residual-free targets remain controlled extensions.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Four single-seed experiment versions are released with measured results, weights, configs and OSL predictions.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
