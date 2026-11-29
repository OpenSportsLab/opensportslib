# SpoTTA adaptation: localization reproduction

[Method, original authors/papers and results](../../../methods/spotta/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Select an authorized RGB evaluation stream and base E2E-Spot checkpoint. Record adaptation settings, stream order, updates and reset boundaries. The private HDF5 header collection documents a separate tracking input, not a compatible RGB stream.

**Related input provenance:** [header-tracking](../../../datasets/localization/header-tracking/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/e2e_spotta.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2e_spotta.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/spotta/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Use the stream's explicit label/clock/tolerance protocol and separate adapted from unadapted runs. The original E2E-Spot score is not an adaptation target.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

The route is implemented, but verified original publication targets and measured reproduction results are unavailable. No compatible RGB benchmark is inferred from private HDF5 inputs.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
