# Dallas Tennis: swing localization

**Provenance:** OpenSportsLab's Dallas 2026 broadcast selection and supplied swing
annotations. No separate published dataset paper or complete named annotation-author
record is supplied in the release. Credit the original broadcasts and the OSL
conversion; the source does not establish a new license for the footage.
This collection is distinct from [public Tennis/Vid2Player](../tennis/index.md).

## Collection and protocols

One class (`swing`) with **3,137 original point events** in five broadcasts.
Each sample is a full game with video-relative millisecond event positions.
Serve, stroke type, player identity and court side are not annotated.

| Split | Games / unique media | Swing events |
| --- | ---: | ---: |
| train | 3 | 2,088 |
| valid | 1 | 540 |
| test | 1 | 509 |

Train: Cilic–Tien, Dimitrov–Michelsen, Fritz–Giron; valid: Shapovalov–Jodar;
test: Shelton–Diallo. All are Dallas 2026. No game crosses splits. Five source
broadcasts are 1024×576, native approximately 25 FPS, retaining PTS irregularities.
Only five matches are present, so one held-out game limits generalization claims.

Choose and report the event-matching tolerance, metric units and checkpoint
selection rule. Background clips from the classification conversion are not
added to the original localization annotations.

## Availability and retrieval

The localization repository is manually gated. [Localization `swing`](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-tennis-dallas/tree/bb35eb6d0b53bade6d885cc538ed05f13228ce73),
pin `bb35eb6d0b53bade6d885cc538ed05f13228ce73`, approximately **2.82 GB**.
Its `main` branch is documentation-only. The converted source provenance points
back to original `swing` commit `085a5e92597ebc0b943d043f17260879e7c1f3ae`.
Localization split JSONs reference the original five MP4s.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-loc-tennis-dallas",
    revision="bb35eb6d0b53bade6d885cc538ed05f13228ce73",
    split="test",
    output_dir="data/tennis-dallas-localization",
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

No original-paper numerical target or measured OSL reproduction is recorded for
this task-specific view. Weights, matching inference configs and GitHub run logs
for a measured reproduction are unavailable. Training recipes are not released
inference artifacts. [Preparation and recipes](../../../preprocessing/tennis-dallas.md).

The configured skeleton localization baseline uses the
[skeleton/graph method family](../../../methods/skeleton-classification/index.md).
The [classification companion](../../classification/tennis-dallas/index.md) adds
inferred background clips and uses a separate label/metric protocol.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
