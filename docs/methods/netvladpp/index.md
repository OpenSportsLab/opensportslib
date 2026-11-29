# NetVLAD++

**Task:** feature-based action localization / spotting. **Status:** single-seed experiment releases, with weights, configs, predictions and structured training histories linked below.

[Experiments](#experiments) · [Execution](#execution) · [SoccerNet leaderboard](../../datasets/localization/soccernet/index.md#resnet-pca512-features)

## Papers and scope

This page covers NetVLAD++ and its residual-free NetRVLAD++ variant on SoccerNet-v2's 17-class, standard train/validation/test protocol.

- Silvio Giancola, Mohieddine Amine, Tarek Dghaily and Bernard Ghanem, [SoccerNet: A Scalable Dataset for Action Spotting in Soccer Videos](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w34/Giancola_SoccerNet_A_Scalable_CVPR_2018_paper.pdf), CVPR Workshops 2018, introduces the action-spotting baseline family.
- Silvio Giancola and Bernard Ghanem, [Temporally-Aware Feature Pooling for Action Spotting in Soccer Broadcasts](https://arxiv.org/pdf/2104.06779), CVPR Workshops 2021, supplies the optimized pooling recipes and PCA ablations used here.
- [Pinned author code](https://github.com/SoccerNet/sn-spotting/tree/9842826f94e1419580a9d17219c11aca7225f7ce/Benchmarks/TemporallyAwarePooling), commit `9842826f94e1419580a9d17219c11aca7225f7ce`.

The current jobs use the verified ResNet-PCA512 release and Baidu embeddings. The Baidu combinations and residual-free combinations without a matched source target are controlled extensions. They are not relabeled as paper reproductions.

## Experiments

The current campaign retains one seed (1) per recipe, with released recipes linked below. The author's registered seeds are 0–4; the paper's PCA target is a five-run mean. A single library seed does not reproduce that aggregation.

| Recipe | Pooling | Features | Paper loose (%) |
|---|---|---|---|
| `soccernet_netvladpp_resnet_pca512`  |  NetVLAD++  |  resnet_pca512  |  50.7 |
| `soccernet_netrvladpp_resnet_pca512`  |  NetRVLAD++  |  resnet_pca512  |  No matched target |
| `soccernet_netvladpp_baidu`  |  NetVLAD++  |  baidu  |  No matched target |
| `soccernet_netrvladpp_baidu`  |  NetRVLAD++  |  baidu  |  No matched target |

Canonical training YAMLs in this checkout:

- `opensportslib/configs/localization/feature-pooling/soccernet_netvladpp_resnet_pca512.yaml`
- `opensportslib/configs/localization/feature-pooling/soccernet_netrvladpp_resnet_pca512.yaml`
- `opensportslib/configs/localization/feature-pooling/soccernet_netvladpp_baidu.yaml`
- `opensportslib/configs/localization/feature-pooling/soccernet_netrvladpp_baidu.yaml`

The released-experiment tables below link matching weights, configs, predictions and structured histories. They retain the feature revision, pooling variant and seed.

### Paper targets requiring other data

The 53.4 main NetVLAD++ result is a **best-of-five raw ResNet-2048** result with a learned reduction to 512. Its corresponding mean is 53.3; removing temporal awareness gives a 50.2 raw-ResNet mean. These are not targets for PCA512 or Baidu inputs. The available PCA512 targets are 50.7 for NetVLAD++ without the learned reduction and 48.4 for optimized NetVLAD with PCA, window and NMS settings.

Raw ResNet, C3D/I3D (raw or PCA), and original three-class SoccerNet-v1 variants are not registered from the verified feature releases. Their requirements are recorded in `reproduction/feature-pooling/matrix.json`. They require pinned feature/annotation sources before runnable jobs are added; v2 labels and another encoder are not substituted. Other video collections have no compatible feature release registered for these methods.

## Execution

See the [Ibex reproduction guide](../../reproducibility/ibex/feature-pooling.md).

## Data, training and evaluation contract

- ResNet-PCA512 inputs are 512-dimensional at 2 Hz. Baidu inputs are 8,576-dimensional at 1 Hz and use a learned 8,576→512 projection. See [pinned feature sources](../../datasets/localization/soccernet/index.md#feature-datasets) for revisions and access.
- The released-code recipe uses 15-second chunks, 64 vocabulary entries (32 before and 32 after for “++”), dropout 0.4, Adam at 0.001, batch 256 and a maximum of 1,000 epochs. Validation loss selects the checkpoint. The plateau scheduler reduces LR by 0.1 after ten bad epochs and uses the released-code `LRe=1e-6` stopping threshold; the paper prose instead mentions stopping below `1e-8`, a recorded recipe difference.
- The feature loader uses lazy memory maps for training/validation chunks instead of materializing the full Baidu release in RAM. Clip indexing and edge replication retain the existing released-code sampling behavior.
- CPU preparation validates all 600/200/200 halves, class order, feature dimensionality, feature clock, finite values and unique sample identities. Only referenced train/validation/test files are acquired. Inputs are staged and hashed on the GPU node before training.
- Inference returns all half predictions in memory. Prediction files are written only by `save_predictions(...)`. NMS uses a fixed 30-second window and the configured threshold; test labels do not tune it. JSON feature inputs use their feature clock, including Baidu's 1 Hz clock.
- `DATA.common.splits.test.return_metrics: true` selects structured metrics with fractional `a_mAP` values (`0..1`). The job records both tight and loose official SoccerNet metrics and converts to percentages once when comparing paper targets. Visibility-specific scores remain unavailable if the source annotations omit visibility.
- The validated checkpoint is reloaded before evaluation. Fresh first-epoch checks, histories, source/data hashes, outcomes and reports use the shared launcher/recorder. Private challenge training/evaluation is excluded from these jobs.

The [dataset index](../../datasets/index.md) describes sources and representations. The released results below retain the evaluation protocol and seed; training completion alone does not establish paper equivalence.

## Original pooling credit and citation

Relja Arandjelović, Petr Gronat, Akihiko Torii, Tomáš Pajdla and Josef Sivic,
*NetVLAD: CNN Architecture for Weakly Supervised Place Recognition*, CVPR 2016,
introduce the differentiable VLAD pooling layer. [Paper](https://www.di.ens.fr/~josef/publications/Arandjelovic16.pdf) ·
[Author code/citation](https://github.com/Relja/netvlad).
Giancola and Ghanem, *Temporally-Aware Feature Pooling for Action Spotting in
Soccer Broadcasts*, CVPR Workshops 2021, introduce the soccer temporal-aware
extension. [Paper/citation](https://arxiv.org/abs/2104.06779).
Place-recognition scores are outside the supported sports comparison; residual-free
RVLAD variants share this family page and retain explicit target availability.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel(config="opensportslib/configs/localization/feature-pooling/soccernet_netvladpp_resnet_pca512.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Localization and spotting](../../reproductions/localization/netvladpp/index.md).

<!-- osl-releases:start -->
## Released experiments

Each current experiment uses one library seed. Historical releases retain their original seeds and protocols. W = weights; C = config; P = predictions in OSL JSON; H = structured training history. Per-version cards and the public evidence files retain full-precision first-epoch baselines.

### soccernet_baidu

| Method / recipe | Paper tight / loose (%) | OSL tight / loose (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [NetRVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netrvladpp_baidu), seed 1 | — / — | [30.82 / 70.07](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/cdc87a3425872eaf1a84c37746a25080f44d0a17/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/34619ee3e575094dae7d27c0d2beec45af31fa5c/predictions/netrvladpp__soccernet_baidu__soccernet_netrvladpp_baidu__seed-1__test__nms.osl.json) |
| [NetVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netvladpp_baidu), seed 1 | — / — | [31.62 / 71.64](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/e0f458d4544ca19c45e8afe37fb13da54c7f4fb2/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/9db1dc1ec5faffb99d9dd6f37b97b7c755a5b580/predictions/netvladpp__soccernet_baidu__soccernet_netvladpp_baidu__seed-1__test__nms.osl.json) |

### soccernet_resnet_pca512

| Method / recipe | Paper tight / loose (%) | OSL tight / loose (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [NetRVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netrvladpp_resnet_pca512), seed 1 | — / — | [12.00 / 49.65](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/dbef0d2e07b7b13ec5694faadb41f130adff0428/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/5f464c40918fa956d06b404e00ea86f8e9774dae/predictions/netrvladpp__soccernet_resnet_pca512__soccernet_netrvladpp_resnet_pca512__seed-1__test__nms.osl.json) |
| [NetVLAD++](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/tree/soccernet_netvladpp_resnet_pca512), seed 1 | — / 50.70 | [11.95 / 50.50](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/05e1b644fb77668c2ac49daeaef01779cddeb360/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-NetVLADpp/resolve/4772636aeb115b9eacaec56a0ef14d88f1c093fd/predictions/netvladpp__soccernet_resnet_pca512__soccernet_netvladpp_resnet_pca512__seed-1__test__nms.osl.json) |


[Public release index](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/releases/index.json). Training completion and first-epoch equality do not establish exact paper reproduction.
<!-- osl-releases:end -->
