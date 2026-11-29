# X-VARS: vqa reproduction

[Method, original authors/papers and results](../../../methods/xvars/index.md) ·
[Vqa reproduction catalog](../index.md)

## Experiment scope

Use the pinned XFoul questions, answers and media view. Match strict X-VARS visual features, foul/severity priors, tokenizer, projection and decoder artifacts. Original stage-one classification and stage-two language adaptation have separate provenance.

**Dataset views:** [xfoul](../../../datasets/vqa/xfoul/index.md).

## Recipes and inputs

- [opensportslib/configs/vqa/xvars.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/xvars.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/xvars/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Keep explanation human ratings, auxiliary classification and task QA scores separate. Preserve the question subset, answer normalization and evaluation rubric. A sports LoRA card score does not repeat the paper's human study.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Original paper comparisons and public pinned LoRA/config artifacts exist. A matched new measured reproduction with complete independent-seed logs is not recorded.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/vqa/index.md) ·
[Method catalog](../../../methods/vqa/index.md).
