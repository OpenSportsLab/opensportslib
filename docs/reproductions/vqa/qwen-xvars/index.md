# Qwen with X-VARS features: vqa reproduction

[Method, original authors/papers and results](../../../methods/qwen-xvars/index.md) ·
[Vqa reproduction catalog](../index.md)

## Experiment scope

This feature-based language-model composition uses the configured Qwen backbone and cached X-VARS visual features/priors. Match projection dimensions, feature ordering, prompt masking and the corresponding tokenizer. It is distinct from native Qwen-VL.

**Dataset views:** [xfoul](../../../datasets/vqa/xfoul/index.md).

## Recipes and inputs

- [opensportslib/configs/vqa/qwen.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen.yaml)
- [opensportslib/configs/vqa/qwen_lora.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen_lora.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/qwen-xvars/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Use the stated XFoul questions, split and answer scoring. Record backbone/feature pins, seeds and aggregation. There is no separate original-paper numerical target for this composition.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Inference and LoRA recipes exist; the composition is unpublished and has no recorded verified reproduction artifact bundle.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/vqa/index.md) ·
[Method catalog](../../../methods/vqa/index.md).
