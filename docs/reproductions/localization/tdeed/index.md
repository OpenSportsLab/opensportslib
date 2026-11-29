# T-DEED: localization reproduction

[Method, original authors/papers and results](../../../methods/tdeed/index.md) ·
[Localization reproduction catalog](../index.md)

## Experiment scope

Select a named recipe and independent seeds from the recorded experiment matrix. Preserve released-versus-paper architecture differences, native event frames, source timing and preprocessing. FineGym completeness and BAS annotation-version differences remain explicit prerequisites.

**Dataset views:** [finediving](../../../datasets/localization/finediving/index.md) · [finegym](../../../datasets/localization/finegym/index.md) · [figureskating](../../../datasets/localization/figureskating/index.md) · [tennis](../../../datasets/localization/tennis/index.md) · [soccernet](../../../datasets/localization/soccernet/index.md) · [soccernetball](../../../datasets/localization/soccernetball/index.md).

## Recipes and inputs

- [opensportslib/configs/localization/tdeed](https://github.com/OpenSportsLab/opensportslib/tree/dev/opensportslib/configs/localization/tdeed)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/tdeed/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Use native-frame precise-event AP, official SoccerNet tight/loose metrics or the stated BAS protocol. Keep raw/NMS/Soft-NMS, standard test and private challenge evaluations separate. Dataset readiness alone does not establish method parity.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

56 current experiment versions and four separate historical FineDiving releases have linked artifacts and measured results.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/localization/index.md) ·
[Method catalog](../../../methods/localization/index.md).
