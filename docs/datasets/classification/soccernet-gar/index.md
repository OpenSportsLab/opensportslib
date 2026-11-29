# SoccerNet-GAR

**Original authors:** Drishya Karki, Merey Ramazanova, Anthony Cioppa, Silvio
Giancola and Bernard Ghanem. *Pixels or Positions? Benchmarking Modalities in
Group Activity Recognition*, CVPR Workshops 2026; preprint 2025.
[Paper/citation](https://arxiv.org/abs/2511.12606) ·
[Reference code and ablations](https://github.com/drishyakarki/pixels_vs_positions).
Original source: PFF FC, now Gradients Sports. Credit source acquisition, original
benchmark curation and OSL conversion separately.

## Collection, samples and protocol

The paper describes 64 World Cup 2022 matches and **87,939 group-activity
instances** across ten football actions. Each classification sample is an
event-centered video/tracking window. Converted split metadata contain
**62,159 / 12,091 / 13,689** records for `train` / `valid` / `test`.

The current OSL tracking pin and the [whole-game spotting derivative](../../localization/sngar-spotting/index.md)
have **identical 87,939 `(game_id, position_ms, label)` annotations** across the
same 45/9/10 game split, verified from pinned metadata. The game IDs are
`3812`–`3859` and `10502`–`10517`; the spotting card identifies them as 48 World
Cup matches plus 16 other games. This differs from the paper/card description of
64 World Cup matches. The conversion's current annotation agreement is verified;
original-paper match provenance still needs reconciliation before claiming exact
paper reproduction. The comparison is recorded in
`reproduction/catalog/gar-view-comparison.json`.

Classification targets use `PASS`, `PLAYER SUCCESSFUL TACKLE`, `OUT`, `HEADER`,
`THROW IN`, `CROSS`, `FREE KICK`, `SHOT`, `GOAL`, `HIGH PASS`; preserve manifest
order. Evaluate balanced accuracy and macro F1 on held-out matches. The reported
paper results aggregate five runs; one seed is not that mean.

## Representations and availability

[SoccerNet-GAR](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR) is
manually gated under a research NDA. All four views use Parquet metadata and TAR
shards; extracted inputs need additional storage. Coordinates are metres:
2D players, 3D ball, roles/identities and displacement features. Actual timing is
native approximately 29.97 Hz for full-rate streams.

| Branch | Immutable commit | Input / time sampling | Snapshot GB |
| --- | --- | --- | ---: |
| tracking | `589eba2aaa71da6c3fda7c2e6396e9fd6610a369` | Parquet, 16 slots, source stride 9 | 4.93 |
| frames | `629043a5f3fe74e53095c7b8d3c0b489ff0d0269` | NumPy uint8, 16×224×224×3, stride 9 | 212.07 |
| tracking-full | `32c840210b7d08d06976e7f9457dfff79fb2da99` | Parquet, 144 native-rate slots | 7.11 |
| videos | `f277480ea5fc1f7bc24270af1656edf60a8d2b36` | Native-resolution MP4, 144 consecutive frames | 245.50 |

Sampled first-to-last span is approximately 4.5 s; the paper's source video is
720p, while sampled arrays are already cropped/resized to 224×224. Sampling
`tracking` again with stride 9 would alter the available sequence: distinguish
original source sampling from loading an already sampled view. Number of physical
TARs is not a number of clips. Reports should identify exact view, temporal span,
normalization and graph topology; full-rate views are later variants.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/SoccerNet-GAR",
    revision="589eba2aaa71da6c3fda7c2e6396e9fd6610a369",
    split="test",
    output_dir="data/soccernet-gar",
    download_format="parquet",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.
## Paper results and OSL reproduction

| Method / paper protocol | Paper balanced accuracy / macro F1 (%) | Measured OSL | HF weights / config / GitHub log |
| --- | --- | --- | --- |
| [GIN + MaxPool + positional edges](../../../methods/tracking-gar/index.md) | 77.8 / 57.0 | Not measured in this catalog | Unavailable for a verified reproduction |
| Tracking + TCN temporal aggregation | 75.5 / 58.4 | Not measured | Unavailable |
| [VideoMAEv2-B, fine-tuned](../../../methods/video-classification/index.md) | 60.9 / 50.1 | Not measured | Unavailable |

Paper/source results are five-run means. OSL's
[tracking example](https://github.com/OpenSportsLab/opensportslib/tree/dev/examples/sngar)
uses seed 42 and is a runnable recipe, not released measured evidence.

[More classification datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/classification/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
