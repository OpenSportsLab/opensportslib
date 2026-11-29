# Private HDF5 header-tracking collection

**Provenance:** user-supplied 3D player-joint and ball tracking. Raw provider and
collection authors are not publicly documented in this repository; no dataset
paper or redistributable raw-data release is supplied. Public evaluation
annotations for the 2022 World Cup final are available in
[pixels_vs_positions](https://github.com/drishyakarki/pixels_vs_positions/blob/main/headers_data/FWC2022-final-224p-Milli-OpenSportsLib.json).
This annotation file does not provide the private tracking measurements.

## Samples, format and clocks

One game directory holds `live_ball.h5` and `live_joints.h5`. Ball columns:
`frame`, `x`, `y`, `z`, `timestamp_utc`; joint rows include `frame`, `player_id`
and named 3D joints. Coordinates are metres; missing values use `-1.0` and must
not be treated as real locations. Skeleton rules require wrist, shoulder, ankle
and configured head joints. Tracking frame rate and UTC timestamp units must
match the supplied reader/config; record these with each new collection.

Evaluation OSL JSON includes Header/Kickoff events, millisecond video positions
and `UTC_time_start`. The bridge is `utc = UTC_time_start + position_ms` after
normalizing UTC to the same millisecond unit. Detection itself needs no labels.
One published annotation game is not a train/valid/test benchmark. Total private
frames, games, storage, class counts beyond the supplied labels, resolution and
original sample-selection process are unavailable.

## Access

No Hugging Face dataset/revision or public OSL download is available for the
private tracking. Supply authorized HDF5 inputs locally; do not substitute 2D
centroids from SoccerNet-GAR for 3D skeletal measurements. See the
[format and workflow](../../../headers/README.md) and
[rule-based method](../../../methods/header-rules/index.md).

## Results and artifacts

The method page retains variant-level measured diagnostics for the single
annotated game. These are library experiments, without an original-paper target,
and do not establish broader benchmark performance. A
[config-only Hub artifact](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall)
is available; trained weights are inapplicable. GitHub per-run training logs are
inapplicable because the rules do not train; raw-input provenance remains private.


The config-only artifact is **manually gated**. Authorized users can retrieve
[config.yaml](https://huggingface.co/OpenSportsLab/skeleton-header-max-recall/blob/fdfa1273808618cc08890211cce523b7eb3d5577/config.yaml)
at immutable commit `fdfa1273808618cc08890211cce523b7eb3d5577`. No weight file exists in that release.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
