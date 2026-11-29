# Video classification baselines: classification reproduction

[Method, original authors/papers and results](../../../methods/video-classification/index.md) ·
[Classification reproduction catalog](../index.md)

## Experiment scope

Choose the exact encoder, fine-tuning scope and data view described by the method card. The packaged frame-classifier config is a starting point; the GAR paper recipe and Dallas workflow have distinct settings. CLIP, DINOv3 and VideoMAE variants are separate experiments.

**Dataset views:** [soccernet-gar](../../../datasets/classification/soccernet-gar/index.md) · [tennis-dallas](../../../datasets/classification/tennis-dallas/index.md).

## Recipes and inputs

- [opensportslib/configs/classification/sngar_frames.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/classification/sngar_frames.yaml)

Set the pinned dataset's returned manifest/media paths before using the existing
task API. The [method card](../../../methods/video-classification/index.md) provides supported
usage, paper comparisons, implemented variants and any additional recipes.

## Evaluation contract

Report classification accuracy/balanced accuracy and macro F1 for the fixed split. Match the source paper's frame sampling, preprocessing and five-run aggregation before assigning a GAR paper target; Dallas is an unpublished adaptation.

Retain recipe, code, dataset/annotation identities, environment, initialization,
checkpoint selection and independent run evidence. Use published artifact/log
links from the method card; an unavailable result remains unavailable.

## Existing evidence

The GAR paper provides a relevant VideoMAEv2 comparison. No independent OSL reproduction bundle is recorded for these baselines.

[Ibex execution and verification](../../../reproducibility/ibex/index.md) ·
[Dataset catalog](../../../datasets/classification/index.md) ·
[Method catalog](../../../methods/classification/index.md).
