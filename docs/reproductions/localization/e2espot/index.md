# E2E-Spot: localization reproduction

[Method, original authors/papers and results](../../../methods/e2espot/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Choose the RGB recipe, dataset-specific window sampling and preprocessing from the method experiment list. The BAS recipes are library extensions. Current model parity, data alignment, metric parity and repeatability evidence are required by the recorded reproduction gates.

**Dataset views:** [finediving](../../../datasets/localization/finediving/index.md) · [finegym](../../../datasets/localization/finegym/index.md) · [figureskating](../../../datasets/localization/figureskating/index.md) · [tennis](../../../datasets/localization/tennis/index.md) · [soccernet](../../../datasets/localization/soccernet/index.md) · [soccernetball](../../../datasets/localization/soccernetball/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/e2espot](https://github.com/OpenSportsLab/opensportslib/tree/dev/opensportslib/configs/localization/e2espot)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/e2espot/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Match the exact frame-tolerance or official SoccerNet metric and test split. Record seeds, validation checkpoint selection, NMS/dilation and source clocks; disable SpoTTA for original E2E-Spot comparisons.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Paper targets and training recipes exist. No completed measured reproduction for the current campaign is recorded; unrelated Tennis/BAS artifacts are not substituted for these experiments.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
