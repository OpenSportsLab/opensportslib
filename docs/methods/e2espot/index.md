# E2E-Spot

E2E-Spot learns frame features and temporal predictions jointly for precise
sports event spotting. OpenSportsLib supports the released RGB architectures,
main recipes and 74 paper-derived ablation configurations.

## Paper and reference code

James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian.
[Spotting Temporally Precise, Fine-Grained Events in Video](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf).
ECCV 2022, Tables 2e, 3a–e and 4.
[Supplement](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033-supp.pdf) ·
[Pinned author implementation](https://github.com/jhong93/spot/tree/edec4201471beed631bed374bd0b95fcdc8a2f4f).

## Experiments

The registry contains 88 RGB recipes: main benchmarks, BAS extensions and paper
ablations. The current campaign selects one seed per experiment and retains the
registered seed lists as provenance. Recipes and completed artifacts are distinct:
new paper-campaign weights are listed only after successful training, evaluation
and publication.

[Recipe provenance](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/README.md) ·
[Reproduction procedure](../../reproductions/localization/e2espot/index.md) ·
[Dataset protocols](../../datasets/localization/index.md)

## Evaluation contract

Precise datasets retain native frames (`extract_fps: -1`), including frame zero.
Validation uses the author's 0/1/2/4-frame tolerances; final results retain raw and
one-frame NMS AP at ±1/2/4 frames. Paper Table 2e uses per-tolerance postprocessing;
Table 3's dagger marks identify variant-specific NMS. SoccerNet AS instead uses
second-based tight/loose average-mAP. BAS extensions have no ECCV 2022 paper target.

Strict dataset, model, metric and repeatability checks precede training. The
bounded operator checks compare pinned author code, seeded loss/gradients and
preprocessing; they do not assert identical full training. Five GRU* configurations
reconstruct unreleased settings from supplement A.2 and remain unverified.

## Earlier library artifacts

The [Model Zoo](../../model-zoo.md) also includes Tennis swing, year-specific BAS
and learned header/SpoTTA artifacts. Their labels, data and evaluation scopes are
separate from this original-paper campaign. Do not substitute their scores for
unavailable paper-benchmark measurements.

## Artifact availability

Completed campaign experiments will appear in the generated release section.
Unavailable weights remain unlinked. [Ibex execution](../../reproducibility/ibex/index.md)
uses the same task API and recipe-specific gates.

<!-- osl-e2espot-recipes:start -->
### Ablations and additional experiments {#additional-experiments}

All 74 registered RGB ablations now have standalone YAML recipes reconstructed from the pinned author configurations and paper Table 3a–d. They extend the existing E2E implementation and use its prepared-data adapters. Numerical parity, repeatability and data checks remain required before training.

The numbers below are **paper mAP at ±1 frame (%)**, not OpenSportsLib measurements. † identifies the paper's ±1-frame NMS; unmarked cells use raw predictions. YAML links refer to recipes in this repository. FineDiving-500 is unreported and has no recipe.

Five GRU* recipes use supplement A.2's scales 4/16 and an explicit reconstruction of unreleased dimensions/dropout choices. See the [recipe audit](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/README.md) and [per-experiment provenance](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/e2espot/config-provenance.json).

#### Table 3a: Temporal context

| Variant | Tennis | FS-Comp | FS-Perf | FineDiving | FineGym-Full |
|---|---:|---:|---:|---:|---:|
| 8 frames | 95.80† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_8.yaml) | 73.70† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_8.yaml) | 74.70† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_8.yaml) | 67.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_length_8.yaml) | 32.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_8.yaml) |
| 16 frames | 96.20† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_16.yaml) | 74.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_16.yaml) | 80.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_16.yaml) | 64.80† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_length_16.yaml) | 40.80† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_16.yaml) |
| 25 frames | 96.20† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_25.yaml) | 74.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_25.yaml) | 80.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_25.yaml) | 67.20† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_length_25.yaml) | 43.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_25.yaml) |
| 50 frames | 96.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_50.yaml) | 76.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_50.yaml) | 82.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_50.yaml) | 65.00 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_length_50.yaml) | 46.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_50.yaml) |
| 250 frames | 96.40 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_250.yaml) | 81.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_250.yaml) | 85.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_250.yaml) | 68.90 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_length_250.yaml) | 48.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_250.yaml) |
| 500 frames | 95.90 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_length_500.yaml) | 78.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_length_500.yaml) | 87.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_length_500.yaml) | — | 48.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_length_500.yaml) |

#### Table 3b: Temporal components

| Variant | Tennis | FS-Comp | FS-Perf | FineDiving | FineGym-Full |
|---|---:|---:|---:|---:|---:|
| No GRU | 95.70† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_no_gru.yaml) | 74.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_no_gru.yaml) | 77.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_no_gru.yaml) | 64.10 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_no_gru.yaml) | 32.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_no_gru.yaml) |
| TSM instead of GSM | 96.10 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_tsm.yaml) | 78.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_tsm.yaml) | 83.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_tsm.yaml) | 65.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_tsm.yaml) | 48.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_tsm.yaml) |
| No GSM | 94.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_no_gsm.yaml) | 75.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_no_gsm.yaml) | 85.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_no_gsm.yaml) | 68.90 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_no_gsm.yaml) | 44.20† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_no_gsm.yaml) |
| No GSM or GRU | 60.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_no_gsm_no_gru.yaml) | 26.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_no_gsm_no_gru.yaml) | 41.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_no_gsm_no_gru.yaml) | 47.00† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_no_gsm_no_gru.yaml) | 22.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_no_gsm_no_gru.yaml) |

#### Table 3c: Spatial resolution

| Variant | Tennis | FS-Comp | FS-Perf | FineDiving | FineGym-Full |
|---|---:|---:|---:|---:|---:|
| 112-pixel height/crop | 88.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_resolution_112.yaml) | 75.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_resolution_112.yaml) | 80.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_resolution_112.yaml) | 64.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_resolution_112.yaml) | 45.30† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_resolution_112.yaml) |

#### Table 3d: Temporal heads

| Variant | Tennis | FS-Comp | FS-Perf | FineDiving | FineGym-Full |
|---|---:|---:|---:|---:|---:|
| MS-TCN | 95.70 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_head_mstcn.yaml) | 77.60† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_head_mstcn.yaml) | 84.70† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_head_mstcn.yaml) | 67.00 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_head_mstcn.yaml) | 44.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_head_mstcn.yaml) |
| ASFormer | 95.70 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_head_asformer.yaml) | 68.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_head_asformer.yaml) | 75.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_head_asformer.yaml) | 70.40 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_head_asformer.yaml) | 36.80† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_head_asformer.yaml) |
| Three-layer GRU | 96.50 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_head_deeper_gru.yaml) | 80.20† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_head_deeper_gru.yaml) | 83.50† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_head_deeper_gru.yaml) | 67.20 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_head_deeper_gru.yaml) | 46.40† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_head_deeper_gru.yaml) |
| GRU* (supplement reconstruction) | 96.20 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/tennis_head_multiscale_gru.yaml) | 78.10† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_comp_head_multiscale_gru.yaml) | 86.00† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/fs_perf_head_multiscale_gru.yaml) | 67.40 · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finediving_head_multiscale_gru.yaml) | 47.90† · [YAML](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2espot/finegym_head_multiscale_gru.yaml) |

<!-- osl-e2espot-recipes:end -->

<!-- osl-releases:start -->
## Released experiments

Each current experiment uses one library seed. Historical releases retain their original seeds and protocols. W = weights; C = config; P = predictions in OSL JSON; H = structured training history. Per-version cards and the public evidence files retain full-precision first-epoch baselines.

No completed OpenSportsLib experiment is released for this campaign yet. Available recipes and unverified reconstructions are listed separately below.


[Public release index](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/releases/index.json). Training completion and first-epoch equality do not establish exact paper reproduction.
<!-- osl-releases:end -->

## Released header artifacts

These earlier FWWC19 header releases retain their original recipe and evaluation
scope; they are separate from new paper reproduction experiments. Artifact
availability does not establish a reproduced paper result.

- [OpenSportsLab/OSL-loc-e2e-Header-Spotting-FWWC19](https://huggingface.co/OpenSportsLab/OSL-loc-e2e-Header-Spotting-FWWC19/tree/17bd2defd06b5f7e219c01231a5cfc5c194cbdb4): pinned weights and matching configuration.
