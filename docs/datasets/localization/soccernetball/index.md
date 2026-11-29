# SoccerNet Ball Action Spotting

**Original task and collection:** the SoccerNet team with Footovision,
introduced for the 2023 challenge; Anthony Cioppa, Silvio Giancola, Vladimir Somers,
Floriane Magera and collaborators, *SoccerNet 2023 Challenges Results*,
Sports Engineering 27, 24 (2024)
([paper and full author/citation record](https://arxiv.org/abs/2309.06006)).
The [official task page](https://www.soccer-net.org/tasks/ball-action-spotting)
credits the 2024 expansion to twelve classes. Cite the task report and the exact
year's annotations, rather than the original three-class SoccerNet paper alone.

## Collection, samples and protocols

Dense ball interaction point events in English Football League broadcasts.
Seven public videos plus a separate two-game private challenge. The **2023**
release has `PASS`, `DRIVE`; **2024** adds `HEADER`, `HIGH PASS`, `OUT`, `CROSS`,
`THROW IN`, `SHOT`, `BALL PLAYER BLOCK`, `PLAYER SUCCESSFUL TACKLE`, `FREE KICK`,
`GOAL` (12 total). Model-card labels for 2025 constitute another version.

| OSL 2024 split | Unique videos | Events |
| --- | ---: | ---: |
| train | 4 | 6,849 |
| valid | 1 | 1,604 |
| test | 2 | 3,980 |
| Total | 7 | 12,433 |

Source annotations store video-relative `position_ms` (including string-encoded
integers). Reproduction normalization adds frame indices on the 25 Hz clock. Report mAP@1-second with the evaluator's tolerance convention; the
T-DEED private ensemble also reports δ=0.5 s. Do not mix standard held-out test,
private challenge, different years or all-public-splits ensemble training.

## Representation, availability and retrieval

Seven 1280×720, 25 FPS source videos (about **13.30 GB** extracted).
[OSL-SNBAS](https://huggingface.co/datasets/OpenSportsLab/OSL-SNBAS/tree/e8859094c746ce2075f6a398e7f8de18939abcad),
pin `e8859094c746ce2075f6a398e7f8de18939abcad`, manual access gate,
approximately **17.07 GB** snapshot. Download `train`, `valid`, `test` via Parquet
metadata/WebDataset extraction; originals retain broadcast rights.
The target normalization must retain native FPS, timestamps and class order.

The pinned annotations differ from T-DEED's reported test counts: FREE KICK
21 versus 11, GOAL 13 versus 12. Integrity readiness does not remove this
reproduction blocker. E2E-Spot on BAS is a library extension without an ECCV 2022
paper target. Existing 2023/2025 checkpoints are listed separately in the
[Model Zoo](../../../model-zoo.md).

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-SNBAS",
    revision="e8859094c746ce2075f6a398e7f8de18939abcad",
    split="test",
    output_dir="data/snbas",
    download_format="parquet",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat for the other split names shown above. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.


<!-- osl-dataset-results:start -->
## Leaderboard

Current campaign measurements use one independently chosen seed per experiment. Paper references and OpenSportsLib measurements are reported separately; a dash means unavailable or unreported. Completed training and first-epoch equality do not establish exact paper reproduction.

OSL scores link to full-precision test metrics. Prediction links download OSL JSON v2 manifests containing input references and per-sample events with labels, timestamps and confidence values. Filenames identify the algorithm, dataset, experiment/ablation, seed, split and postprocessor. The JSON bytes, sampling clocks and interval metadata are preserved as produced by inference. Older PCA512 feature manifests retain the legacy point-event task label `action_spotting`. Model cards retain training evidence and first-epoch baselines.

Runs remain blocked by annotation/version discrepancies or unavailable joint-training prerequisites. Private challenge ensembles use different training and evaluation protocols and are listed separately from standard test results.

### Standard held-out test

| Method / recipe | Paper mAP (%) | OSL mAP (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|

### Private 2024 challenge

| Submission | Paper mAP (%) | OSL |
|---|---:|---|
| T-DEED ensemble, all public training splits | 73.39 | Not reproduced |

This private challenge result is not a standard held-out test score.

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

<!-- osl-dataset-results:end -->

## Artifact availability

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
