# Dallas Tennis: swing classification

**Provenance:** OpenSportsLab's Dallas 2026 broadcast selection and supplied swing
annotations. No separate published dataset paper or complete named annotation-author
record is supplied in the release. Credit the original broadcasts and the OSL
conversion; the source does not establish a new license for the footage.
This collection is distinct from [public Tennis/Vid2Player](../tennis/index.md).

## Collection and protocols

**6,274 physical clips** with balanced `0=background`, `1=swing` labels in the
`action` head, derived from 3,137 annotated swings. Each sample is one encoded
clip. Validation selects checkpoints; test is held out by whole game.

| Split | Source games | Clips | Swing / background |
| --- | ---: | ---: | ---: |
| train | 3 | 4,176 | 2,088 / 2,088 |
| valid | 1 | 1,080 | 540 / 540 |
| test | 1 | 1,018 | 509 / 509 |

Train: Cilic–Tien, Dimitrov–Michelsen, Fritz–Giron; valid: Shapovalov–Jodar;
test: Shelton–Diallo. All are Dallas 2026. No game crosses splits. Five source
broadcasts are 1024×576, native approximately 25 FPS, retaining PTS irregularities.
Only five matches are present, so one held-out game limits generalization claims.

One positive window is generated per swing and one inferred negative is sampled.
Positives retain up to 0.5 seconds either side, trimmed at neighboring event
midpoints. Background windows are at least two seconds from annotated swings,
sampled with seed 42; **they are weak labels, not verified negatives**.
H.264 CRF18 encoding retains native dimensions/PTS and omits audio. Report
classification accuracy, balanced accuracy and F1 for the fixed binary head;
these scores are distinct from timestamped event mAP.

The conversion source is localization commit
`085a5e92597ebc0b943d043f17260879e7c1f3ae`. The classification view shares game
assignments with the [localization dataset](../../localization/tennis-dallas/index.md).

## Availability and retrieval

The classification repository is manually gated. [Classification](https://huggingface.co/datasets/OpenSportsLab/OSL-cls-tennis-dallas/tree/f266462fae1b72cbe58a4b4f9627cc8250979c5a),
pin `f266462fae1b72cbe58a4b4f9627cc8250979c5a`, approximately **1.19 GB** of
Parquet metadata/TARs plus extracted clips. Its top-level JSON references logical
paths inside shards; use the **Parquet** downloader to restore them.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-cls-tennis-dallas",
    revision="f266462fae1b72cbe58a4b4f9627cc8250979c5a",
    split="test",
    output_dir="data/tennis-dallas-classification",
    download_format="parquet",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.

## Results and artifacts

No original-paper numerical target or measured OSL reproduction is recorded for
this task-specific view. Weights, matching inference configs and GitHub run logs
for a measured reproduction are unavailable. Training recipes are not released
inference artifacts. [Preparation and recipes](../../../preprocessing/tennis-dallas.md).

Implemented classification baselines are
[VideoMAEv2](../../../methods/video-classification/index.md) and
[skeleton/GIN](../../../methods/skeleton-classification/index.md).

[More classification datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/classification/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
