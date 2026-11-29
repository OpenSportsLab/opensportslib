# Tracking-based GAR: classification reproduction

[Method, original authors/papers and results](../../../methods/tracking-gar/index.md) ·
[Classification reproduction catalog](../index.md)

## Experiment scope

The baseline is GIN + MaxPool + positional edges on the sampled tracking view. Preserve role/coordinate normalization, graph construction, sampling and the match split. The current converted match provenance caveat is documented on the dataset card.

**Dataset views:** [soccernet-gar](../../../datasets/classification/soccernet-gar/index.md).

## Recipes and inputs

- [examples/sngar/sngar_tracking_hf.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/sngar/sngar_tracking_hf.yaml)
- [examples/sngar/sngar_tracking_local.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/sngar/sngar_tracking_local.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/tracking-gar/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

The paper reports five-run means for balanced accuracy and macro F1. The supplied seed-42 example produces one run; report each independent seed and the aggregate before comparing with the paper.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Runnable baseline recipes and paper targets are available. A new measured five-run OSL reproduction, paired release and per-run GitHub logs are not recorded.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/classification/index.md) ·
[Method catalog](../../../methods/classification/index.md).
