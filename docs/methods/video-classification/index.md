# Video classification baselines

This page covers OSL's user-facing single-view RGB classifier family. These
sports adaptations combine published encoders with pooling/classification heads;
there is no separate paper introducing the complete library baseline.
[Multi-view VARS](../vars/index.md) has its own method page.

## Original method credit

| Encoder | Original authors / publication | Primary source / implementation |
| --- | --- | --- |
| VideoMAE | Zhan Tong, Yibing Song, Jue Wang, Limin Wang; NeurIPS 2022, *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training* | [Paper/citation](https://arxiv.org/abs/2203.12602), [code](https://github.com/MCG-NJU/VideoMAE) |
| VideoMAE V2 | Limin Wang, Bingkun Huang, Zhiyu Zhao, Zhan Tong, Yinan He, Yi Wang, Yali Wang, Yu Qiao; CVPR 2023, *VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking* | [Paper/citation](https://arxiv.org/abs/2303.16727), [code](https://github.com/OpenGVLab/VideoMAEv2) |
| CLIP | Alec Radford, Jong Wook Kim, Chris Hallacy and collaborators; ICML 2021, *Learning Transferable Visual Models From Natural Language Supervision* | [Full author record/citation](https://arxiv.org/abs/2103.00020), [code](https://github.com/openai/CLIP) |
| DINOv3 | Oriane Siméoni, Huy V. Vo, Maximilian Seitzer and collaborators; technical report 2025, *DINOv3* | [Full author record/citation](https://arxiv.org/abs/2508.10104), [code](https://github.com/facebookresearch/dinov3) |

Shared encoders are credited here rather than treated as independently reproduced
sports methods. Their Kinetics/ImageNet results do not define targets for a new
sports split. Provider availability alone is not a completed experiment.

## Supported experiments and relevant results

| Recipe / task | Input and variant | Original relevant paper result | Measured OSL |
| --- | --- | --- | --- |
| SoccerNet-GAR frames, VideoMAEv2-B | 16 sampled frames, 224×224, full fine-tuning, 10-class test, five-run mean | 60.9% balanced accuracy / 50.1% macro F1 in *Pixels or Positions?* | Not measured |
| Dallas swing/background RGB | VideoMAEv2-B, final four blocks trainable, 224 short-edge resize/center crop, native clip frames | N/A: unpublished dataset adaptation | Not measured |
| Other CLIP/DINOv3/VideoMAE classifier combinations | Recipe-selected pooling/head and frame sampling | No matched sports target | Not measured |

GAR comparison uses [the paper's configuration](https://github.com/drishyakarki/pixels_vs_positions/blob/main/main_video_videomae2_full_finetuned.yaml).
The Dallas workflow is documented with [data and recipe details](../../preprocessing/tennis-dallas.md),
using the existing ClassificationModel. Other encoder combinations require an
explicit configured experiment; no standalone reported score is inferred from
an encoder's implementation. Classification scores are fractions in task outputs;
convert once for percentage comparisons and record seed/aggregation.
## OSL evidence and artifacts

A matched independently measured OSL reproduction is **not available**. Training
recipes are available; paired Hugging Face inference configs/weights and stable
GitHub per-run logs for these experiments are not released. Original results,
artifact-card claims and new measurements remain separate evidence categories.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Classification](../../reproductions/classification/video-classification/index.md).
