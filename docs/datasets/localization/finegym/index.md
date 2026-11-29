# FineGym

**Original collection:** Dian Shao, Yue Zhao, Bo Dai and Dahua Lin,
*FineGym: A Hierarchical Video Dataset for Fine-grained Action Understanding*,
CVPR 2020. [Author page, versions and BibTeX](https://sdolivia.github.io/FineGym/) ·
[Paper](https://arxiv.org/abs/2004.06704).
[Hong et al., ECCV 2022](https://jhong93.github.io/projects/spot.html) introduce the
precise spotting derivative; OSL's media conversion is a separate contribution.

## Collection, samples and protocol

Gymnastics RGB broadcasts. The original dataset uses event/set/element-level
hierarchical temporal segments with Gym99, Gym288 and Gym530 recognition views.
These classification class counts are **not** the spotting label space.

| OSL spotting target | train | valid | test |
| --- | ---: | ---: | ---: |
| Padded performance clips | 3,327 | 944 | 1,103 |
| FG-Full reference events | 50,122 | 13,866 | 16,176 |

All **5,374 performances** and **80,164 events** are required. FG-Full has 32
point-event classes; FG-Start selects 14 `_start` classes plus `VT_1`, `VT_2`
(16 total), evaluated from the same weights. Exact class order comes from the
[released class file](https://github.com/arturxe2/T-DEED/blob/d953b4de8a2ad941c565e1683c5b07255cbe644e/data/finegym/class.txt).
Use native-frame mAP at ±1 / ±2, keeping FG-Full and FG-Start separate.
Original full-collection totals and target unique broadcast count are not
independently audited in this card; target event counts use the pinned author reference.

## Representation and alterations

Target media are lossless 224×224 padded performance MKVs. Preserve original FPS,
source bounds, padding and sampling stride; some reference clips need 50/60 Hz
originals even when an archive copy runs at half that rate. OSL JSON stores native
frame indices and clip-relative milliseconds. A visually similar clip with another
frame count is not an interchangeable benchmark input.

## Availability and retrieval

[OSL-loc-gymnastics](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-gymnastics/tree/eb5f82d00a94d3e5108d9eb976c11bf58008d467)
is manually gated. Pin `eb5f82d00a94d3e5108d9eb976c11bf58008d467` contains only
**422 of the 5,374 required clips** (approximately 13.03 GB), and cannot establish
full-benchmark readiness. A complete verified converted release is unavailable.
No download example here is presented as a complete FineGym benchmark.

The campaign now pins a later [source-video upload](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-gymnastics/tree/6b40bee635c6120c1d365b69fa0563541e0b1d25),
revision `6b40bee635c6120c1d365b69fa0563541e0b1d25`. These broadcasts require
conversion into the released padded performances. Strict preparation rejects
incompatible FPS, lengths or missing source intervals; a complete source upload
alone does not establish paper-compatible clips.

Original-source recovery uses [OpenDataLab](https://opendatalab.com/OpenDataLab/FineGym)
and [the authors' access instructions](https://sdolivia.github.io/FineGym/FAQ).
The approximately 634 GB compressed archive can be streamed; required rebuilt
media and temporary originals need additional storage. Some originals remain
unavailable or have incompatible FPS. Alternate sub-action/classification mirrors
are not verified replacements for padded spotting clips. See the
[OSL recovery workflow](../../../tools/spotting-dataset-cleanup.md) and
[Ibex preparation guide](../../../reproducibility/ibex/datasets.md).

Annotations are released under the authors' CC BY-NC 4.0 terms; video rights
remain separate. Cite the original collection and the spotting adaptation.



<!-- osl-dataset-results:start -->
## Leaderboard

Current campaign measurements use one independently chosen seed per experiment. Paper references and OpenSportsLib measurements are reported separately; a dash means unavailable or unreported. Completed training and first-epoch equality do not establish exact paper reproduction.

OSL scores link to full-precision test metrics. Prediction links download OSL JSON v2 manifests containing input references and per-sample events with labels, timestamps and confidence values. Filenames identify the algorithm, dataset, experiment/ablation, seed, split and postprocessor. The JSON bytes, sampling clocks and interval metadata are preserved as produced by inference. Older PCA512 feature manifests retain the legacy point-event task label `action_spotting`. Model cards retain training evidence and first-epoch baselines.

Full source-video uploads do not establish compatibility with the released padded spotting clips. These experiments remain blocked on paper-compatible media.

### FG-Full

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### FG-Start

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

<!-- osl-dataset-results:end -->

## Artifact availability

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
