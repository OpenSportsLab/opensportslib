# Public Tennis: stroke classification

**Source video/annotations:** Haotian Zhang, Cristobal Sciutto, Maneesh Agrawala
and Kayvon Fatahalian, *Vid2Player: Controllable Video Sprites That Behave and
Appear Like Professional Tennis Players*, ACM TOG 40(3), 2021
([publication/citation](https://doi.org/10.1145/3448978); preprint 2020).
**Spotting extension:** James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher
and Kayvon Fatahalian, *Spotting Temporally Precise, Fine-Grained Events in Video*,
ECCV 2022 ([paper/code/citation](https://jhong93.github.io/projects/spot.html)).
Credit both works when using this derivative. OSL's release and classification
conversion are later adaptations, without a separate dataset paper.

## Four-class classification derivative

[OSL-cls-tennis-public](https://huggingface.co/datasets/OpenSportsLab/OSL-cls-tennis-public/tree/54fe0e195c21007fe481e868938e38dd17e0dcc6),
pin `54fe0e195c21007fe481e868938e38dd17e0dcc6`, is a **separate** converted task:
serve/swing on near/far court, excluding bounce. One event yields a variable-length
clip of at most one second, clipped at neighboring stroke midpoints. H.264 CRF18,
no audio, native frame timing. It was built from the previous lower-resolution
source; downloading the new spotting source does not upgrade these classification
clips. Snapshot storage is approximately **0.392 GB** plus extracted clips.

| Classification split | Source matches | Clips |
| --- | ---: | ---: |
| train | 15 | 6,719 |
| valid | 4 | 934 |
| test | 9 | 9,858 |

Total **17,511** clips. Train/validation were reassigned by match (seed 42) to
remove shared-match leakage; test membership is retained. Three out-of-video
strokes were excluded and recorded in `reports/excluded_events.json`. This
protocol cannot be compared directly to six-class spotting or seven-way VPD
stroke recognition. No standalone paper baseline or measured OSL result is
reported for this derivative. [Conversion details](../../../tools/tennis-classification.md).

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-cls-tennis-public",
    revision="54fe0e195c21007fe481e868938e38dd17e0dcc6",
    split="test",
    output_dir="data/tennis-classification",
    download_format="parquet",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.

## Labels, samples and comparison scope

Each sample is a stroke clip. The four classes, in order, are
`far_court_serve`, `far_court_swing`, `near_court_serve`, `near_court_swing`;
bounces are excluded. Report classification accuracy/balanced accuracy on the
fixed match-disjoint test split, with the selected head and seed aggregation.
The precise-event mAP leaderboard belongs to the
[localization dataset](../../localization/tennis/index.md#leaderboard).
Classification baselines and recipes are documented in the
[skeleton/graph method](../../../methods/skeleton-classification/index.md).
Weights, matching inference configs and GitHub logs for a measured reproduction
of this four-class release are unavailable.

[More classification datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/classification/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
