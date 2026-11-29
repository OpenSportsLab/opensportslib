# PFF FC / Gradients Sports source collection

**Original data provider:** PFF FC, now Gradients Sports. This is source material,
not a separately verified OSL benchmark release. Related derived work: Drishya
Karki, Merey Ramazanova, Anthony Cioppa, Silvio Giancola and Bernard Ghanem,
*Pixels or Positions? Benchmarking Modalities in Group Activity Recognition*,
CVPR Workshops 2026 / preprint 2025 ([paper/citation](https://arxiv.org/abs/2511.12606)).
Credit the data provider and the selected derivative's curators. A distinct
original PFF dataset paper is not supplied by the source card.

## Contents and limitations

Soccer broadcast media, raw event JSON and compressed per-frame player/ball
tracking JSONL (`.jsonl.bz2`). A game is the source unit; source `videoTimeMs`,
frame numbers, roles and metre coordinates require alignment, flattening and
label mapping before an OSL task can consume them. Available video directories
include 224p and 720p. Exact inventory and per-game native FPS must be audited for
any chosen source subset. This raw snapshot defines no canonical train/valid/test
split, classification class list or leaderboard. Do not infer the 64-game
benchmark's counts from the entire raw repository.

## Access and conversion

[OpenSportsLab/PFF](https://huggingface.co/datasets/OpenSportsLab/PFF/tree/514c9ab5edac8261e7da963a90460b2c11fe2c68),
pin `514c9ab5edac8261e7da963a90460b2c11fe2c68`, manual research-access gate,
approximately **325.69 GB** for the whole snapshot. Provider/media terms apply;
the source card's code license is not an independent grant of video rights.
This task does not download the raw collection.

There is **no public OSL split-download call for these raw files**. Prefer the
converted [SoccerNet-GAR](../../classification/soccernet-gar/index.md) or
[whole-match spotting pair](../../localization/sngar-spotting/index.md), whose pages show supported
pinned OSL retrieval. To rebuild, obtain the authorized raw subset and follow the
[builder, alignment and verification workflow](../../../tools/sngar-spotting.md).

## Results

No direct raw-source paper target, measured OSL result, task weights, inference
config or run log is applicable. Compare methods on one pinned converted view.

[Shared source collections](../index.md) · [All datasets](../../index.md)
