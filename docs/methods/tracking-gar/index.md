# Tracking-based group activity recognition

**Authors:** Drishya Karki, Merey Ramazanova, Anthony Cioppa, Silvio Giancola and
Bernard Ghanem. *Pixels or Positions? Benchmarking Modalities in Group Activity
Recognition*, CVPR Workshops 2026 / preprint 2025.
[Paper/citation](https://arxiv.org/abs/2511.12606) ·
[Reference implementation and experiment tables](https://github.com/drishyakarki/pixels_vs_positions).
Dataset/view: [SoccerNet-GAR tracking](../../datasets/classification/soccernet-gar/index.md).

## Method and experiments

Player/ball positions and roles define graphs; graph convolutions plus temporal
aggregation classify group activity. The paper baseline is **GIN + MaxPool +
positional edges**, 180K parameters. The supported
[examples/sngar/sngar_tracking_hf.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/sngar/sngar_tracking_hf.yaml) and
[examples/sngar/sngar_tracking_local.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/examples/sngar/sngar_tracking_local.yaml)
encode the baseline recipe: 100 epochs, Adam 0.001, batch 32 and replacement
sampling at 4,000 clips per class per epoch. The example seed is 42.
The generic [opensportslib/configs/classification/sngar_tracking.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/classification/sngar_tracking.yaml)
also exposes graph and aggregation choices; configurations must be inspected
before assigning the baseline's published result to them.

## Source results and implemented choices

SoccerNet-GAR 10-class held-out test, sampled 16-frame tracking representation,
metre normalization and the paper's match-level split. Results are **five-run
means in percent**; no event tolerance applies to classification.

| Experiment | Paper balanced accuracy | Paper macro F1 | Measured OSL |
| --- | ---: | ---: | --- |
| GIN + MaxPool + positional | 77.8 | 57.0 | Not measured |
| TCN temporal aggregation | 75.5 | 58.4 | Not measured |
| VideoMAEv2-B, full fine-tuning comparator | 60.9 | 50.1 | Not measured |

Graph layer, edges and temporal-pooling ablations are listed in the
[author's configuration/results tables](https://github.com/drishyakarki/pixels_vs_positions#configuration-files).
OSL supports GIN/GraphConv and aggregation choices, but this catalog does not claim
all source search configurations have been independently reproduced. Keep a
five-seed aggregate distinct from the supplied one-seed example.

Component attribution: Keyulu Xu, Weihua Hu, Jure Leskovec and Stefanie Jegelka,
*How Powerful Are Graph Neural Networks?*, ICLR 2019
([GIN paper](https://arxiv.org/abs/1810.00826)); Thomas N. Kipf and Max Welling,
*Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017
([GCN paper](https://arxiv.org/abs/1609.02907)).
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

model = ClassificationModel(config="examples/sngar/sngar_tracking_hf.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Classification](../../reproductions/classification/tracking-gar/index.md).
