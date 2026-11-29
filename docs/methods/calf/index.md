# CALF: context-aware action spotting

**Authors:** Anthony Cioppa, Adrien Deliège, Silvio Giancola, Bernard Ghanem,
Marc Van Droogenbroeck, Rikke Gade and Thomas B. Moeslund.
*A Context-Aware Loss Function for Action Spotting in Soccer Videos*, CVPR 2020.
[Paper and BibTeX](https://openaccess.thecvf.com/content_CVPR_2020/html/Cioppa_A_Context-Aware_Loss_Function_for_Action_Spotting_in_Soccer_Videos_CVPR_2020_paper.html) ·
[Author implementation](https://github.com/cioppaanthony/context-aware-loss).
Cite the original method and the relevant [SoccerNet release](../../datasets/localization/soccernet/index.md).

## Implementation and experiment scope

Feature-based temporal segmentation and spotting with a context-aware loss.
OSL exposes the method through `LocalizationModel` and the CALF head/loss path.
Training recipe: [opensportslib/configs/localization/calf_resnetpca512.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/calf_resnetpca512.yaml).
The packaged recipe uses the 17-class SoccerNet-v2 task with ResNet-PCA512;
it is distinct from the original three-class benchmark.

## Original-paper results

Table 1, SoccerNet-v1 held-out test, loose Average-mAP over δ=5–60 seconds,
percentages, feature-based inputs at the paper's sampling/normalization:

| Variant | Paper Average-mAP (%) | OSL matched result |
| --- | ---: | --- |
| ResNet | 62.5 | Not measured |
| C3D | 57.7 | Not measured |
| I3D | 53.6 | Not measured |

These figures cannot serve as targets for the 17-class recipe. The original
paper's Table 2 documents loss-component ablations; those exact experiment
recipes are not separately registered here. ActivityNet results are outside this
library dataset catalog. Original run seeds/aggregation are not recorded here.
Use validation to select checkpoints, and the official matching-window convention.
## OSL evidence and artifacts

A matched independently measured OSL reproduction is **not available**. Training
recipes are available; paired Hugging Face inference configs/weights and stable
GitHub per-run logs for these experiments are not released. Original results,
artifact-card claims and new measurements remain separate evidence categories.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel(config="opensportslib/configs/localization/calf_resnetpca512.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Localization and spotting](../../reproductions/localization/calf/index.md).
