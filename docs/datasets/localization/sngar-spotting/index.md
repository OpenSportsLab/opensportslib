# SN-GAR whole-match action spotting derivatives

**Source credit:** PFF FC / Gradients Sports raw tracking, events and broadcast
media. Related benchmark: Drishya Karki, Merey Ramazanova, Anthony Cioppa, Silvio
Giancola and Bernard Ghanem, *Pixels or Positions? Benchmarking Modalities in
Group Activity Recognition*, CVPR Workshops 2026 / preprint 2025
([paper/citation](https://arxiv.org/abs/2511.12606)).
This OSL **continuous spotting conversion is a library derivative**, not the
original paper's event-window classification experiment.
[Builder and verification contract](../../../tools/sngar-spotting.md).

## Collection and split membership

64 full games, **48 World Cup 2022 games** (`3812`–`3859`) plus **16 other games**
(`10502`–`10517`). String-sorted game IDs assign splits; this is not a random
stratified split. The paper's description of 64 World Cup matches must not be
silently applied to this converted match selection. A pinned metadata audit
confirms that the current GAR tracking classification view shares all 87,939
game/time/label identities and this same split; original-paper match provenance
remains unresolved.

| Split | Unique games / files per modality | Events |
| --- | ---: | ---: |
| train | 45 | 62,159 |
| valid | 9 | 12,091 |
| test | 10 | 13,689 |
| Total | 64 | 87,939 |

Ten classes: PASS, PLAYER SUCCESSFUL TACKLE, OUT, HEADER, THROW IN, CROSS,
FREE KICK, SHOT, GOAL, HIGH PASS. Source expansion yields 94,285 events; priority
resolves 4,963 simultaneous labels and alignment drops 1,383 events. HIGH PASS
retains only 89 of 2,697 expanded candidates. Keep this single-label priority and
10 ms nearest-tracking alignment rule fixed for comparisons. Original source
events are not interchangeable with the filtered derivative.

## Representation, timing and access

Paired OSL JSON event lists are byte-identical between the separate video and
tracking releases. Video: 64 MP4s at 398×224. Tracking: 64 whole-game Parquet tables,
approximately 29.97 Hz, 11,849,815 frames, 17 columns, metre coordinates with
player/ball states and roles. Rows are sorted by video milliseconds and deduplicated
on that clock (42,950 removed rows); target times are video-relative `position_ms`.
No published spotting baseline score or canonical paper tolerance is assigned here;
report the actual evaluator and full tolerance schedule for new experiments.

| Release | Pin | Snapshot GB |
| --- | --- | ---: |
| [Tracking](https://huggingface.co/datasets/OpenSportsLab/SNGAR-Action-Spotting-Tracking/tree/97f244ce2889f6d696b2287d9efdba653fa62268) | `97f244ce2889f6d696b2287d9efdba653fa62268` | 3.01 |
| [Video](https://huggingface.co/datasets/OpenSportsLab/SNGAR-Action-Spotting-Video/tree/353e441e01d2e17299e8dc26e398a2eec121ec65) | `353e441e01d2e17299e8dc26e398a2eec121ec65` | 28.18 |

Manual research/NDA gates apply. The older names `SNGAR-Spotting-Tracking` and
`SNGAR-Spotting-Video` resolve to the **same corresponding commits** at the
2026-10-28 audit. The combined `SNGAR-Action-Spotting` repository's `multimodal`
branch is another representation: pin `a4a69ae4d40e706080183bf39fe5bf6f1d3a47ba`,
approximately **244.90 GB**. Its larger video assets are not assumed byte-identical
to the 224p pair; verify manifest/input identity before switching examples.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/SNGAR-Action-Spotting-Tracking",
    revision="97f244ce2889f6d696b2287d9efdba653fa62268",
    split="test",
    output_dir="data/sngar-spotting-tracking",
    download_format="json",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.
## Results and artifacts

Tracking and video examples use the existing classification/localization building blocks; see [tracking GAR](../../../methods/tracking-gar/index.md) and [E2E-Spot](../../../methods/e2espot/index.md). Classification paper scores are not spotting scores.

No matched measured OSL reproduction is recorded for this release. Missing weights,
inference configs and GitHub run logs are unavailable, not pending download links.
Training recipes do not constitute released inference artifacts.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
