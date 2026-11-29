# Rule-based 3D header spotting

**Status:** OSL rule-based baseline family, without a supplied original method
paper or published author list. Raw tracking provenance/access is described in the
[private HDF5 dataset card](../../datasets/localization/header-tracking/index.md).
Public evaluation annotations are credited to the
[pixels_vs_positions annotation release](https://github.com/drishyakarki/pixels_vs_positions/blob/main/headers_data/FWC2022-final-224p-Milli-OpenSportsLib.json).

## Variants and implementation

Four distance variants (`distance`, `distance_angle`, `distance_speed`,
`distance_speed_angle`) and three skeletal variants (`skeleton`, `skeleton_recall`,
`skeleton_max_recall`) use ball/head proximity plus configured geometric filters.
Distance variants pair by UTC timestamp; skeletal variants pair player/frame.
Coordinates are metres, missing values `-1.0`; label times are video-relative
milliseconds joined through `UTC_time_start`. Configuration examples:
[opensportslib/configs/localization/h5_header_distance.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/h5_header_distance.yaml) and
[opensportslib/configs/localization/h5_header_skeleton.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/h5_header_skeleton.yaml).

## Reported OSL diagnostics

The existing workflow documentation records these **single-game library
measurements** on the 178-minute 2022 World Cup final with 105 annotated headers.
Recall/precision use one-second tolerance; tight average mAP aggregates 1–5 s.
Scores are percentages and not paper targets or independent-seed means. Some
thresholds were tuned against the same game: these are diagnostics, not an
unbiased held-out benchmark. Timings depend on the documented CPU.

| Variant | Predictions | Recall | Precision | Tight avg mAP | Detection time |
|---|---|---|---|---|---|
| `skeleton` | 111 | 91.4% | **86.5%** | 69.2% | **12 s** |
| `skeleton_recall` | 147 | 97.1% | 69.4% | **69.2%** | 38 s |
| `skeleton_max_recall` | 171 | **100.0%** | 61.4% | 66.2% | 37 s |
| `distance` | 142 | 95.2% | 70.4% | 59.4% | 368 s |
| `distance_angle` | 134 | 92.4% | 72.4% | 59.0% | 364 s |
| `distance_speed_angle` | 87 | 46.7% | 56.3% | 25.7% | 363 s |
| `distance_speed` | 88 | 46.7% | 55.7% | 25.1% | 367 s |


Exact reproduction needs the unavailable private raw measurements and matching
millisecond annotations. Rounded-to-second labels produce different results.
No original-paper comparison or cross-game generalization score is established.

## Artifacts and usage

[OpenSportsLab/skeleton-header-max-recall](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall)
is **config only**, with no learned weights. [Model Zoo loading](../../model-zoo.md#skeleton-header-max-recall)
and the [detailed rules/workflow](../../headers/README.md) preserve variant settings
and portable evaluation commands. A stable per-run GitHub execution log is not
published; training logs are inapplicable. User paths and clocks must be configured
before applying `LocalizationModel`.


The config-only artifact is **manually gated**. Authorized users can retrieve
[config.yaml](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall/blob/fdfa1273808618cc08890211cce523b7eb3d5577/config.yaml)
at immutable commit `fdfa1273808618cc08890211cce523b7eb3d5577`. No weight file exists in that release.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Localization and spotting](../../reproductions/localization/header-rules/index.md).
