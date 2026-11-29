# Skeleton and graph sports baselines

**Status:** OSL baseline family without a separate published method paper.
Frozen detection/pose/tracking converts videos to player-joint sequences; graph
convolution plus temporal pooling performs classification or configured
localization. Cite the original pose components and graph method actually selected.
GIN credit: Keyulu Xu, Weihua Hu, Jure Leskovec and Stefanie Jegelka,
*How Powerful Are Graph Neural Networks?*, ICLR 2019
([paper/citation](https://arxiv.org/abs/1810.00826)).

## Supported experiments

| Recipe / dataset | Input, transform and variant | Paper target | OSL result |
| --- | --- | --- | --- |
| Public Tennis four-way classification | Frozen skeleton frontend, two player nodes, four-layer GIN/temporal max | N/A: library adaptation | Not measured |
| Dallas binary classification | Same frontend family, two nodes with 73 features, hidden width 64 | N/A: library adaptation | Not measured |
| Dallas configured localization | Framewise skeleton/graph sequence, swing point labels | N/A: library adaptation | Not measured |

Recipes: [examples/tennis/classification_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/tennis/classification_skeleton.yaml),
[examples/tennis/localization_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/tennis/localization_skeleton.yaml); paired DALI variants
are available. [Video-to-skeleton frontend and original model attribution](../../preprocessing/video-to-skeleton.md)
and [Dallas workflow](../../preprocessing/tennis-dallas.md) specify pose checkpoints,
normalization, tennis player selection and cache identity. These are derived
observations from RGB, not provider-supplied player trajectories.

Use the dataset's fixed match split, original classification labels and native
frame/PTS conventions. Cache hits must preserve the exact clip/weight identity.
No seed aggregate, paper gap or classification-versus-localization numerical
comparison is claimed; the tasks use different metrics and sampling.
## OSL evidence and artifacts

A matched independently measured OSL reproduction is **not available**. Training
recipes are available; paired Hugging Face inference configs/weights and stable
GitHub per-run logs for these experiments are not released. Original results,
artifact-card claims and new measurements remain separate evidence categories.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import ClassificationModel

model = ClassificationModel(config="examples/tennis/classification_skeleton.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Classification](../../reproductions/classification/skeleton-classification/index.md) · [Localization and spotting](../../reproductions/localization/skeleton-classification/index.md).
