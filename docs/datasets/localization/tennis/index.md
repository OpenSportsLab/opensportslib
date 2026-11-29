# Public Tennis: event spotting

**Source video/annotations:** Haotian Zhang, Cristobal Sciutto, Maneesh Agrawala
and Kayvon Fatahalian, *Vid2Player: Controllable Video Sprites That Behave and
Appear Like Professional Tennis Players*, ACM TOG 40(3), 2021
([publication/citation](https://doi.org/10.1145/3448978); preprint 2020).
**Spotting extension:** James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher
and Kayvon Fatahalian, *Spotting Temporally Precise, Fine-Grained Events in Video*,
ECCV 2022 ([paper/code/citation](https://jhong93.github.io/projects/spot.html)).
Credit both works when using this spotting derivative. OSL's release is a later
adaptation without a separate dataset paper.

## Collection, samples and protocol

Tennis broadcast RGB clips with six point-event classes, in classifier order:
`far_court_bounce`, `far_court_serve`, `far_court_swing`, `near_court_bounce`,
`near_court_serve`, `near_court_swing`.

| Spotting split | Clips / unique media | Events |
| --- | ---: | ---: |
| train | 1,368 | 10,976 |
| validation | 455 | 3,642 |
| test | 1,622 | 19,173 |
| Total | **3,445** | **33,791** |

The paper prose mentions 3,345 clips; released annotations contain 3,445. Preserve
released membership. Native-frame event mAP uses ±1 and ±2 frames. Original
Vid2Player's synthesis corpus and this extended spotting benchmark are distinct;
its original corpus size is not independently audited here.

## 1080p source and timing

The active source is **1920×1080 MP4**, at native 25 or approximately 29.97 FPS,
with individual files under `<split>/videos/`. JSON v2 includes zero-based native
`event.frame`, clip-relative `position_ms`, `fps_raw`, `num_frames` and per-video
SHA-256. Use native event frames directly; rounded milliseconds are retained for
interchange. Original reference JSON is also included in `annotations/`.

The 1080p and previous 144p annotations match in membership, class order, all
33,791 event labels/frames/timestamps, FPS and declared frame lengths. The publisher
reports trimming one excess trailing frame from 857 clips and repairing one corrupt
clip. These changes require exact frame-length validation. Both E2E-Spot and
T-DEED resize to **398×224** and crop **224×224**; full-resolution acquisition does
not change that transform. See the [E2E-Spot source instructions](https://github.com/jhong93/spot/blob/main/data/tennis/README.md)
and [supplement A.3](https://jhong93.github.io/pdf/spot-supp.pdf#page=2).

## Availability and retrieval

[OSL-loc-tennis-public, video-1080p](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-tennis-public/tree/194b68107bafaf30760aacbe82d9a1e356e18681),
pin **`194b68107bafaf30760aacbe82d9a1e356e18681`**.
Complete snapshot **45.94 GB**; videos **45.92 GB**, no TAR extraction.
Follow repository access conditions and authenticate when required; broadcast
copyright and original annotation terms remain applicable. The old `swing-data`
144p source is retired from the campaign. Source readiness requires SHA-256,
full sequential decoding, exact 1920×1080 geometry, native FPS and reference frame
counts for every clip. Publisher header/first-frame checks alone do not establish
this, or reproduction of either paper. On 2026-10-28 all 3,445 pinned videos
passed an independent full sequential decode (1,305,318 frames), SHA-256,
dimensions, FPS and exact-length audit. The acquisition outcome is recorded in
the [Ibex verification record](../../../reproducibility/ibex/verification.md).

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-loc-tennis-public",
    revision="194b68107bafaf30760aacbe82d9a1e356e18681",
    split="test",
    output_dir="data/tennis",
    download_format="json",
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

### Main results

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/Tennis_big), seed 1 | 97.45 / 97.97 | [97.46 / 98.17](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/94ab4a357806d286370f1325e85a6db65b3bb98b/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/94ab4a357806d286370f1325e85a6db65b3bb98b/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/94ab4a357806d286370f1325e85a6db65b3bb98b/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/fb3a7fa3e01bcab45cc7b4d36b2d61280c1fafb5/predictions/tdeed__tennis__Tennis_big__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/Tennis_small), seed 1 | 97.03 / 97.92 | [97.08 / 98.06](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/993334167b80bbd9432066b9633892c8f7ef16e3/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/993334167b80bbd9432066b9633892c8f7ef16e3/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/993334167b80bbd9432066b9633892c8f7ef16e3/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b08b07e98e0b12204e08597cc8a1549517d4f9d9/predictions/tdeed__tennis__Tennis_small__seed-1__test__soft-nms.osl.json) |

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

<!-- osl-dataset-results:end -->

## Related classification view

The [four-class classification dataset](../../classification/tennis/index.md)
uses different labels, match assignments and an earlier media source. It has its
own counts, download pin and evaluation scope.

## Artifact availability

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
