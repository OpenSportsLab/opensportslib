# SoccerNet: action spotting and feature views

**Original collection:** Silvio Giancola, Mohieddine Amine, Tarek Dghaily and
Bernard Ghanem, *SoccerNet: A Scalable Dataset for Action Spotting in Soccer Videos*,
CVPR Workshops 2018 ([paper/citation](https://arxiv.org/abs/1804.04527)).
**17-class extension:** Adrien Deliège, Anthony Cioppa, Silvio Giancola, Meisam J.
Seikavandi, Jacob V. Dueholm, Kamal Nasrollahi, Bernard Ghanem, Thomas B. Moeslund
and Marc Van Droogenbroeck, *SoccerNet-v2: A Dataset and Benchmarks for Holistic
Understanding of Broadcast Soccer Videos*, CVPR Workshops 2021
([paper/citation](https://arxiv.org/abs/2011.13367)).
Cite the collection, label version and feature method actually used.

## Collection, samples and protocol

Association-football broadcast video. Original v1 annotates goals, cards and
substitutions; supported reproduction recipes use **v2's 17 classes** across
**500 matches / 1,000 halves**, split **600/200/200 halves** (300/100/100 matches).
The v2 paper reports 110,458 action annotations. The pinned official 224p and
OSL PCA512 JSONs each contain **66,460 / 21,447 / 22,551** train/valid/test
events, totaling **110,458**, verified from annotation metadata. Matching totals
alone do not establish pixel/feature or per-event identity; keep the view pin explicit.

The [official label definitions](https://www.soccer-net.org/tasks/action-spotting)
cover penalties, kickoffs, goals, substitutions, offsides, shots on/off target,
clearances, ball out, throw-ins, fouls, indirect/direct free kicks, corners and
three card types. Each half has a sparse timestamped event list in milliseconds.
Report tight average-mAP (1–5 seconds) and loose average-mAP (5–60 seconds)
separately, in percent, with the official evaluator's full matching-window
convention. Private challenge evaluation is a separate protocol.

## Video version and alterations

[Official videos-224p](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ/tree/56a8be6be6788ed65cce25f68780d55ff4544aa2),
pin `56a8be6be6788ed65cce25f68780d55ff4544aa2`. The campaign uses all 1,000
original **224p** encodings without high-resolution fallback or transcoding.
Some manifests report non-25-Hz averages; decoders can report 25 Hz. Validation
retains `source_manifest_fps`, `decoder_fps`, benchmark bounds and millisecond
annotations, deriving frame indices on the decoder clock. Available-frame windows
are capped at the reference duration. Variable-rate timing parity with the paper
has not been established. The pinned full snapshot is **182.33 GB**, including JSON metadata.
Official media access is manually gated; accept the NDA/access terms first.

The official pinned JSON is downloadable through the public OSL API. The
reproduction recipes additionally normalize the reference windows and clocks
specified above; downloading alone does not perform that method-specific step.
See [conversion provenance](../../../tools/spotting-dataset-cleanup.md).

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="SoccerNet/SoccerNet_raw_HQ",
    revision="56a8be6be6788ed65cce25f68780d55ff4544aa2",
    split="test",
    output_dir="data/soccernet-224p",
    download_format="json",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Repeat for `train` and `valid`, using the returned paths. Accepted Hub access is
required even for metadata-only retrieval.

## Feature availability and retrieval

The compatible **OSL PCA512** view supports the public split downloader directly:
[OSL-SoccerNet](https://huggingface.co/datasets/OpenSportsLab/OSL-SoccerNet/tree/7e13feacc12827a7fae1a4fabf1296e0063fe71f),
pin `7e13feacc12827a7fae1a4fabf1296e0063fe71f`, splits `train`, `valid`, `test`.
Inputs are NumPy arrays, 512 dimensions at 2 Hz (`hop_ms=500`). Approximately
11.27 GB of train/valid/test arrays; 12.5 GB snapshot including challenge.
Follow the repository's access terms. No raw video is needed for feature methods.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-SoccerNet",
    revision="7e13feacc12827a7fae1a4fabf1296e0063fe71f",
    split="test",
    output_dir="data/soccernet-pca512",
    download_format="json",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.
The **Baidu** source is [SoccerNet-ActionSpotting-Features](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-ActionSpotting-Features/tree/8c828bd7f6315eb4307989c7e06c2fc9f7476be1),
pin `8c828bd7f6315eb4307989c7e06c2fc9f7476be1`: 8,576D NumPy arrays at 1 Hz,
approximately **94.36 GB** for the same 1,000 halves (104.2 GB with challenge).
Its legacy `videos[]` manifests under `baidu_soccer_embeddings` require conversion
to OSL JSON; passing them directly to the public split downloader is unsupported.
Feature acquisition performs this normalization while preserving labels/times,
team and visibility. PCA manifests omit visibility, so only overall scores are
comparable there. Baidu uses additional training data and must be reported as a
separate feature setting. Original feature extraction methods and models are
credited in the [official development kit](https://github.com/SoccerNet/sn-spotting).




## Feature datasets

Both releases use the same 17-class train/validation/test task (600/200/200 halves) but retain separate feature geometry and clocks. No raw-video download or ImageNet weights are needed for these feature-only jobs.

| Feature view / preparation key | Pinned Hugging Face source | Shape / clock | Snapshot size including challenge | Prepared folder below `DATA_ROOT` |
| --- | --- | --- | --- | --- |
| `soccernet_features_resnet_pca512` | [OSL-SoccerNet, ResNET_PCA512-json](https://huggingface.co/datasets/OpenSportsLab/OSL-SoccerNet/tree/7e13feacc12827a7fae1a4fabf1296e0063fe71f) | 512D, 2 Hz, `hop_ms=500` | about 12.5 GB | `spotting-features/SoccerNet/resnet-pca512` |
| `soccernet_features_baidu` | [SoccerNet-ActionSpotting-Features](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-ActionSpotting-Features/tree/8c828bd7f6315eb4307989c7e06c2fc9f7476be1) | 8576D, 1 Hz, `hop_ms=1000` | about 104.2 GB for the Baidu prefix | `spotting-features/SoccerNet/baidu` |

Acquisition excludes challenge inputs. Prepared files share storage with their acquisition copies through hard links when supported. The Baidu release's legacy manifests are normalized to OSL JSON while preserving labels, timestamps, team and visibility. The OSL PCA release lacks visibility annotations; only its overall metrics are used for paper comparisons. Stored arrays are checked with memory maps rather than decoding video.

<!-- osl-dataset-results:start -->
## Leaderboard

Current campaign measurements use one independently chosen seed per experiment. Paper references and OpenSportsLib measurements are reported separately; a dash means unavailable or unreported. Completed training and first-epoch equality do not establish exact paper reproduction.

OSL scores link to full-precision test metrics. Prediction links download OSL JSON v2 manifests containing input references and per-sample events with labels, timestamps and confidence values. Filenames identify the algorithm, dataset, experiment/ablation, seed, split and postprocessor. The JSON bytes, sampling clocks and interval metadata are preserved as produced by inference. Older PCA512 feature manifests retain the legacy point-event task label `action_spotting`. Model cards retain training evidence and first-epoch baselines.

These are separate input settings. RGB runs use official SoccerNet 224p videos; OSL-SoccerNet supplies PCA512 features and SoccerNet-ActionSpotting-Features supplies Baidu features. A result in another input setting does not mean the model trained on this repository's arrays. The pooling paper references are five-seed means; current campaign measurements use seed 1. No matched paper gap is asserted.

### RGB video

| Method / recipe | Paper tight / loose (%) | OSL tight / loose (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/SoccerNet_big), seed 1 | 63.42 / 74.97 | [65.29 / 73.67](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/44ce0586073e4c706fff07a0e2a3d47e59693dd8/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/44ce0586073e4c706fff07a0e2a3d47e59693dd8/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/44ce0586073e4c706fff07a0e2a3d47e59693dd8/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/343d832530fc9749b81d1a67cedc6b5eee617cfc/predictions/tdeed__soccernet__SoccerNet_big__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/SoccerNet_small), seed 1 | 61.52 / 71.99 | [64.41 / 73.30](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ca07a1968c4514f76f2c27d37e523c0f216b04b5/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ca07a1968c4514f76f2c27d37e523c0f216b04b5/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ca07a1968c4514f76f2c27d37e523c0f216b04b5/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6da2f2d7cd935ec2da1dda2d07c59e45392abec0/predictions/tdeed__soccernet__SoccerNet_small__seed-1__test__soft-nms.osl.json) |

Scores are official SoccerNet tight/loose average-mAP in percent. Pooling paper targets cover loose average-mAP only. Input representations and seed aggregation must match before calculating a paper gap.

### ResNet PCA512 features

| Method / recipe | Paper tight / loose (%) | OSL tight / loose (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [NetRVLAD](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/tree/soccernet_netrvlad_resnet_pca512), seed 1 | — / — | [7.27 / 46.82](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/a3fd0919c8ebd2ae4f68e378bcdd77312fe92914/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/a3fd0919c8ebd2ae4f68e378bcdd77312fe92914/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/a3fd0919c8ebd2ae4f68e378bcdd77312fe92914/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/69fd1dd7742fabcff9993ce2d29f0335851b3b19/predictions/netrvlad__soccernet_resnet_pca512__soccernet_netrvlad_resnet_pca512__seed-1__test__nms.osl.json) |
| [NetVLAD](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/tree/soccernet_netvlad_resnet_pca512), seed 1 | — / 48.40 | [7.38 / 48.35](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/2fc2f7db8e08ca05515987107144f80fae487725/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/2fc2f7db8e08ca05515987107144f80fae487725/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/2fc2f7db8e08ca05515987107144f80fae487725/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/67666221f3a1679747a555e2b2c14b52627fdeb3/predictions/netvlad__soccernet_resnet_pca512__soccernet_netvlad_resnet_pca512__seed-1__test__nms.osl.json) |
| [NetRVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netrvladpp_resnet_pca512), seed 1 | — / — | [12.00 / 49.65](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/5f464c40918fa956d06b404e00ea86f8e9774dae/predictions/netrvladpp__soccernet_resnet_pca512__soccernet_netrvladpp_resnet_pca512__seed-1__test__nms.osl.json) |
| [NetVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netvladpp_resnet_pca512), seed 1 | — / 50.70 | [11.95 / 50.50](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/4772636aeb115b9eacaec56a0ef14d88f1c093fd/predictions/netvladpp__soccernet_resnet_pca512__soccernet_netvladpp_resnet_pca512__seed-1__test__nms.osl.json) |

Scores are official SoccerNet tight/loose average-mAP in percent. Pooling paper targets cover loose average-mAP only. Input representations and seed aggregation must match before calculating a paper gap.

### Baidu features

| Method / recipe | Paper tight / loose (%) | OSL tight / loose (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [NetRVLAD](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/tree/soccernet_netrvlad_baidu), seed 1 | — / — | [6.19 / 69.31](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/14f937790c98c9955ae511d0456108877b0698c1/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/14f937790c98c9955ae511d0456108877b0698c1/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/14f937790c98c9955ae511d0456108877b0698c1/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/ee13882ce89bd7c1a4522d5d21e0a507d445339e/predictions/netrvlad__soccernet_baidu__soccernet_netrvlad_baidu__seed-1__test__nms.osl.json) |
| [NetVLAD](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/tree/soccernet_netvlad_baidu), seed 1 | — / — | [6.66 / 70.81](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/43014f1ab1a458aa6a002af54802089609d20392/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/43014f1ab1a458aa6a002af54802089609d20392/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/43014f1ab1a458aa6a002af54802089609d20392/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLAD/resolve/3498e50c996ccc8ef0abc3f1bfa58d8eb73834fc/predictions/netvlad__soccernet_baidu__soccernet_netvlad_baidu__seed-1__test__nms.osl.json) |
| [NetRVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netrvladpp_baidu), seed 1 | — / — | [30.82 / 70.07](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/34619ee3e575094dae7d27c0d2beec45af31fa5c/predictions/netrvladpp__soccernet_baidu__soccernet_netrvladpp_baidu__seed-1__test__nms.osl.json) |
| [NetVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netvladpp_baidu), seed 1 | — / — | [31.62 / 71.64](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/9db1dc1ec5faffb99d9dd6f37b97b7c755a5b580/predictions/netvladpp__soccernet_baidu__soccernet_netvladpp_baidu__seed-1__test__nms.osl.json) |

Scores are official SoccerNet tight/loose average-mAP in percent. Pooling paper targets cover loose average-mAP only. Input representations and seed aggregation must match before calculating a paper gap.

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

- Silvio Giancola and Bernard Ghanem. [Temporally-Aware Feature Pooling for Action Spotting in Soccer Broadcasts](https://arxiv.org/abs/2104.06779). CVPR Workshops 2021, Table 2. PCA512 paper targets are five-seed means; Baidu and residual-free variants have no matched registered paper target.

<!-- osl-dataset-results:end -->

## Artifact availability

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
