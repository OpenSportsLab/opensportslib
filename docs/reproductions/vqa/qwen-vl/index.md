# Native Qwen-VL: vqa reproduction

[Method, original authors/papers and results](../../../methods/qwen-vl/index.md) ·
[Vqa reproduction catalog](../index.md)

## Experiment scope

Select Qwen2.5-VL or Qwen3-VL, its matching processor and native raw-video/frame route. Keep frame/pixel/token limits, prompts and adapters with the checkpoint revision. The GAR frame-array configuration does not create QA ground truth from classification labels.

**Dataset views:** [xfoul](../../../datasets/vqa/xfoul/index.md).

## Recipes and inputs

- [opensportslib/configs/vqa/qwen3_vl_native.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen3_vl_native.yaml)
- [opensportslib/configs/vqa/qwen_sngar_frames.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen_sngar_frames.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/qwen-vl/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Report the actual XFoul question/head subset, answer normalization, sampling, split and seed aggregation. General Qwen benchmark results and artifact-card scores are not independent sports reproductions.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

Public pinned sports LoRA/config artifacts and card reports are documented; matched measured reproduction logs are unavailable.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/vqa/index.md) ·
[Method catalog](../../../methods/vqa/index.md).
