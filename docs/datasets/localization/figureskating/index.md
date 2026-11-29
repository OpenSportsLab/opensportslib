# FigureSkating

**Original collection:** James Hong, Matthew Fisher, Michaël Gharbi and Kayvon
Fatahalian, *Video Pose Distillation for Few-Shot, Fine-Grained Sports Action
Recognition*, ICCV 2021. [Paper and citation](https://openaccess.thecvf.com/content/ICCV2021/html/Hong_Video_Pose_Distillation_for_Few-Shot_Fine-Grained_Sports_Action_Recognition_ICCV_2021_paper.html) ·
[Original code/data instructions](https://github.com/jhong93/vpd).
The four-class point annotations and competition/performance protocols used here
follow [Hong et al., E2E-Spot, ECCV 2022](https://jhong93.github.io/projects/spot.html).
This is distinct from FSD-10 and MCFS.

## Collection, samples and protocol

Figure skating RGB broadcasts: **371 logical performances**, **3,674 events** and
**11 physical broadcast videos**. Four classes identify jump takeoff/landing and
spin start/end; use the [reference class order](https://github.com/arturxe2/T-DEED/blob/d953b4de8a2ad941c565e1683c5b07255cbe644e/data/fs_comp/class.txt).
The source VPD recognition task and this spotting derivative have different labels.

| Protocol | train | valid | test | Split unit |
| --- | ---: | ---: | ---: | --- |
| FS-Comp | 178 | 59 | 134 | Competition |
| FS-Perf | 183 | 94 | 94 | Performance |

Reference event counts: FS-Comp **1,764 / 584 / 1,326**; FS-Perf
**1,812 / 932 / 930**. Each protocol totals 3,674 events.

The **742 manifest rows across both protocols do not represent 742 independent
performances**. Both protocols reuse the same broadcasts. Keep all six manifests
separate and report native-frame mAP at ±1 / ±2. An independent audit of the original recognition collection is not reported here.

## Representation and alterations

OSL JSON v2 references logical performance intervals in full 1920×1080, 25 FPS
broadcasts, mostly VP9 with two documented H.264 replacements. Performance-relative
event frames must be combined with source offsets for decoding. Media total
45.43 GB, shared between protocols. The OpenCV interval-aware reader is supported;
DALI localization does not support these logical intervals. Record substitutions,
intervals, crop/resize and decoder with each comparison.

## Availability and retrieval

[OSL-loc-FigureSkating](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-FigureSkating/tree/36d1b7ee71da879b2129d6c30f409aaed7b688b9),
manual gate, research access required. Pin `36d1b7ee71da879b2129d6c30f409aaed7b688b9`.
Plain JSON splits are `fs_comp_train`, `fs_comp_valid`, `fs_comp_test`,
`fs_perf_train`, `fs_perf_valid`, `fs_perf_test`. Shared media are downloaded as
individual broadcast files rather than one video per performance. The 45.43 GB
figure is for one complete snapshot. The public split downloader returns separate
split directories; retrieving multiple overlapping protocols can therefore retain
multiple copies of the same broadcast across directories. Budget for that layout,
or use the shared-snapshot preparation workflow described in the Ibex guide.
Original broadcast rights and annotation terms apply.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-loc-FigureSkating",
    revision="36d1b7ee71da879b2129d6c30f409aaed7b688b9",
    split="fs_comp_test",
    output_dir="data/figureskating",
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

### FS-Comp

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingComp_big), seed 1 | 84.77 / 92.86 | [88.30 / 96.54](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b9eae1f2a861b7f508c784114193c036ab1bf883/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b9eae1f2a861b7f508c784114193c036ab1bf883/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b9eae1f2a861b7f508c784114193c036ab1bf883/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/859803006649313fa68b76079acb8522f2004908/predictions/tdeed__fs_comp__FigureSkatingComp_big__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF, released architecture](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingComp_small), seed 1 | — / — | [80.27 / 88.73](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/21f3b42335aad557b70d76fc6bcac1d439719c7a/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/21f3b42335aad557b70d76fc6bcac1d439719c7a/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/21f3b42335aad557b70d76fc6bcac1d439719c7a/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0a9a3faf316f4feaf11b2d02750f087139b4a138/predictions/tdeed__fs_comp__FigureSkatingComp_small__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF, paper architecture](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingComp_small_paper), seed 1 | 85.15 / 91.70 | [82.69 / 90.86](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/e3ea16175819c155ead027b868e8de8af84e4e61/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/e3ea16175819c155ead027b868e8de8af84e4e61/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/e3ea16175819c155ead027b868e8de8af84e4e61/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1b78130d1a937cec2636d0d9cf720d7f262e6988/predictions/tdeed__fs_comp__FigureSkatingComp_small_paper__seed-1__test__soft-nms.osl.json) |

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### FS-Perf

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingPerf_big), seed 1 | 88.17 / 95.87 | [91.60 / 97.35](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/738c465f737105a8d34c8c9ec31f3428e431f8e0/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/738c465f737105a8d34c8c9ec31f3428e431f8e0/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/738c465f737105a8d34c8c9ec31f3428e431f8e0/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/daaf541bf168d4473908ecfa276f12eef48cc780/predictions/tdeed__fs_perf__FigureSkatingPerf_big__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF, released architecture](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingPerf_small), seed 1 | — / — | [89.38 / 97.66](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/28515bd02ef5e082a2d12b18b97c1a74a31a8746/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/28515bd02ef5e082a2d12b18b97c1a74a31a8746/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/28515bd02ef5e082a2d12b18b97c1a74a31a8746/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/fa63705a8d9e349d0fd30de198989f0a6f342261/predictions/tdeed__fs_perf__FigureSkatingPerf_small__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF, paper architecture](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FigureSkatingPerf_small_paper), seed 1 | 86.79 / 96.05 | [89.38 / 97.66](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c2dd5bf0c143cd10087e47a74d5738935753dda8/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c2dd5bf0c143cd10087e47a74d5738935753dda8/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c2dd5bf0c143cd10087e47a74d5738935753dda8/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1bf607167bfbce39540ad742214826b7a641515b/predictions/tdeed__fs_perf__FigureSkatingPerf_small_paper__seed-1__test__soft-nms.osl.json) |

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### T-DEED controlled ablations

Study order follows T-DEED Revisited Tables 5 and 6. Paper values identify the study reference; the original per-ablation hyperparameter searches are unavailable. These controlled variants are not exact replications of those selected recipes. NMS ablation rows use NMS scores; the other rows use Soft-NMS.

#### Table 5(a): Temporal module

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_plain_gru](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_plain_gru), seed 1 | 72.04 / — | [80.53 / 89.90](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6f6efa87643a9d91a06122d9cac21c7a9028614a/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6f6efa87643a9d91a06122d9cac21c7a9028614a/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6f6efa87643a9d91a06122d9cac21c7a9028614a/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/926be49a070e6eb6aa474b56e55ae6c3bd50e510/predictions/tdeed__fs_comp__fs_comp_plain_gru__seed-1__test__soft-nms.osl.json) |
| [fs_comp_plain_sgp](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_plain_sgp), seed 1 | 73.14 / — | [70.00 / 79.30](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/193881f44600aca24490393c02d41c6c95cd14b1/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/193881f44600aca24490393c02d41c6c95cd14b1/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/193881f44600aca24490393c02d41c6c95cd14b1/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a8eca1bb1b868e5086606f844ef878ad3a1262ff/predictions/tdeed__fs_comp__fs_comp_plain_sgp__seed-1__test__soft-nms.osl.json) |
| [fs_comp_plain_transformer](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_plain_transformer), seed 1 | 69.68 / — | [53.98 / 62.98](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0845c0ab24e0763b1f682876472d34abcb9d647d/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0845c0ab24e0763b1f682876472d34abcb9d647d/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0845c0ab24e0763b1f682876472d34abcb9d647d/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2612dd095510b94f1420b450b1d9b6ffceb8bde9/predictions/tdeed__fs_comp__fs_comp_plain_transformer__seed-1__test__soft-nms.osl.json) |

#### Table 5(b): Skip connection

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_sgp_mixer_concat](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_sgp_mixer_concat), seed 1 | 77.96 / — | [81.71 / 88.89](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b3eaad16dfd72189351e108f2378129f53fb7eeb/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b3eaad16dfd72189351e108f2378129f53fb7eeb/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b3eaad16dfd72189351e108f2378129f53fb7eeb/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b5a6e60d9a4bb70cd54ad5cc7ad84d94ced4ff6c/predictions/tdeed__fs_comp__fs_comp_sgp_mixer_concat__seed-1__test__soft-nms.osl.json) |
| [fs_comp_sgp_mixer_sum](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_sgp_mixer_sum), seed 1 | 76.88 / — | [74.58 / 83.18](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a3bf000c6945a8b301ba9619d9c5a8c8f21cc719/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a3bf000c6945a8b301ba9619d9c5a8c8f21cc719/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a3bf000c6945a8b301ba9619d9c5a8c8f21cc719/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/10507e518d77d9307083da317ce6c6d6757caeef/predictions/tdeed__fs_comp__fs_comp_sgp_mixer_sum__seed-1__test__soft-nms.osl.json) |
| [fs_comp_skip_concat](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_skip_concat), seed 1 | 76.78 / — | [77.65 / 86.08](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ee234fdaf78a5a61d6c8325e18441599dab47f37/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ee234fdaf78a5a61d6c8325e18441599dab47f37/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ee234fdaf78a5a61d6c8325e18441599dab47f37/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/28474d0e1224a13861814ba6b5f242eb320fe563/predictions/tdeed__fs_comp__fs_comp_skip_concat__seed-1__test__soft-nms.osl.json) |
| [fs_comp_skip_none](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_skip_none), seed 1 | 74.29 / — | [76.34 / 86.07](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/090b6837c935029c589f1d6f68a9cc0eba807b9a/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/090b6837c935029c589f1d6f68a9cc0eba807b9a/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/090b6837c935029c589f1d6f68a9cc0eba807b9a/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f24a38b6ee61729f9d1e5ea18a522c9a57f17a72/predictions/tdeed__fs_comp__fs_comp_skip_none__seed-1__test__soft-nms.osl.json) |
| [fs_comp_skip_sum](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_skip_sum), seed 1 | 73.27 / — | [75.89 / 82.63](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b48c366c0af99e0e14e8161c6530e547e3757ee3/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b48c366c0af99e0e14e8161c6530e547e3757ee3/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b48c366c0af99e0e14e8161c6530e547e3757ee3/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/8489ac95573e9e23f3e220cbf628cbe061dbe1db/predictions/tdeed__fs_comp__fs_comp_skip_sum__seed-1__test__soft-nms.osl.json) |

#### Table 6(a): Displacement head

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_dilation_0](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_dilation_0), seed 1 | 74.74 / — | [81.71 / 88.89](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/801a4904ef0158223f9010ec0d912db6e95bc543/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/801a4904ef0158223f9010ec0d912db6e95bc543/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/801a4904ef0158223f9010ec0d912db6e95bc543/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c03980658fc8a23ebf47c93cc45c99ae4b789f34/predictions/tdeed__fs_comp__fs_comp_dilation_0__seed-1__test__soft-nms.osl.json) |
| [fs_comp_dilation_1](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_dilation_1), seed 1 | 77.96 / — | [82.25 / 90.11](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/9797d90b1bd50a8eb65cfca08a4e657dd0627192/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/9797d90b1bd50a8eb65cfca08a4e657dd0627192/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/9797d90b1bd50a8eb65cfca08a4e657dd0627192/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/3656ca2abf48f4da6f269da401d654850b42ab90/predictions/tdeed__fs_comp__fs_comp_dilation_1__seed-1__test__soft-nms.osl.json) |
| [fs_comp_displacement_1](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_displacement_1), seed 1 | 78.20 / — | [78.53 / 85.82](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7d44ec08ae536b0f380decf53989151182f5e7ab/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7d44ec08ae536b0f380decf53989151182f5e7ab/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7d44ec08ae536b0f380decf53989151182f5e7ab/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/91ee4bcfccbb822d8665edc9a3c5bb644d8a9c9d/predictions/tdeed__fs_comp__fs_comp_displacement_1__seed-1__test__soft-nms.osl.json) |
| [fs_comp_displacement_2](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_displacement_2), seed 1 | 77.12 / — | [81.07 / 89.53](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7332ee1e406f67b27b3c87ba5809b7c84c0de2b0/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7332ee1e406f67b27b3c87ba5809b7c84c0de2b0/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7332ee1e406f67b27b3c87ba5809b7c84c0de2b0/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/07485d9e73cae48be71e574815fd988035da425d/predictions/tdeed__fs_comp__fs_comp_displacement_2__seed-1__test__soft-nms.osl.json) |

#### Table 6(c): Feature extractor

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_gsf_all](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_gsf_all), seed 1 | 80.43 / — | [83.37 / 91.55](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/951a95f883eb7a7a13c529f09f340bf13e1545c5/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/951a95f883eb7a7a13c529f09f340bf13e1545c5/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/951a95f883eb7a7a13c529f09f340bf13e1545c5/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5c561c000e006d87b73b6e9398ac8f506492d9be/predictions/tdeed__fs_comp__fs_comp_gsf_all__seed-1__test__soft-nms.osl.json) |
| [fs_comp_gsf_half](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_gsf_half), seed 1 | 81.25 / — | [82.69 / 90.86](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f7bb7ecbfc42afe0a0ffc26a9407a67a6aade6b5/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f7bb7ecbfc42afe0a0ffc26a9407a67a6aade6b5/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f7bb7ecbfc42afe0a0ffc26a9407a67a6aade6b5/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a39109773c026395792fdf4f8cd2e88cc384d2ae/predictions/tdeed__fs_comp__fs_comp_gsf_half__seed-1__test__soft-nms.osl.json) |
| [fs_comp_gsm_all](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_gsm_all), seed 1 | 81.00 / — | [79.19 / 90.12](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/3ef92185ffbceef532d6328d60eed7a23a24019f/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/3ef92185ffbceef532d6328d60eed7a23a24019f/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/3ef92185ffbceef532d6328d60eed7a23a24019f/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/8c50bef1fa0ca7844d67aeed9f7d5019e4005a33/predictions/tdeed__fs_comp__fs_comp_gsm_all__seed-1__test__soft-nms.osl.json) |
| [fs_comp_gsm_half](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_gsm_half), seed 1 | 81.05 / — | [84.09 / 93.71](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4331ae7c3908b5f6a1d89f67c3903e01ee22638e/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4331ae7c3908b5f6a1d89f67c3903e01ee22638e/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4331ae7c3908b5f6a1d89f67c3903e01ee22638e/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4271851dfdea25bd1dbdde3bcd317ff5dafed76f/predictions/tdeed__fs_comp__fs_comp_gsm_half__seed-1__test__soft-nms.osl.json) |

#### Table 6(d): Clip length

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_length_100](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_length_100), seed 1 | 81.25 / — | [82.69 / 90.86](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/675d8a26108c0aa807dc45e7783c066619363aa1/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/675d8a26108c0aa807dc45e7783c066619363aa1/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/675d8a26108c0aa807dc45e7783c066619363aa1/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/949dafa5be1ca6d64e5ba01e9259c3aa13d1b9c1/predictions/tdeed__fs_comp__fs_comp_length_100__seed-1__test__soft-nms.osl.json) |
| [fs_comp_length_200](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_length_200), seed 1 | 79.19 / — | [83.37 / 91.02](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/58c001436cc63152f61b53a295a848d937756e26/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/58c001436cc63152f61b53a295a848d937756e26/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/58c001436cc63152f61b53a295a848d937756e26/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/e65123bf34310c099f674c250c6442a3e6f2ea57/predictions/tdeed__fs_comp__fs_comp_length_200__seed-1__test__soft-nms.osl.json) |
| [fs_comp_length_25](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_length_25), seed 1 | 71.02 / — | [80.85 / 89.63](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4ddba31ec643636261bd75f409c8297eb6c2ae13/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4ddba31ec643636261bd75f409c8297eb6c2ae13/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4ddba31ec643636261bd75f409c8297eb6c2ae13/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/02f84d4ebc4d7bfad046d3d512994bc5ed8de81d/predictions/tdeed__fs_comp__fs_comp_length_25__seed-1__test__soft-nms.osl.json) |
| [fs_comp_length_50](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_length_50), seed 1 | 76.87 / — | [84.42 / 91.95](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ceb8a1dfbba027229221bc05293b51b14b5dff13/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ceb8a1dfbba027229221bc05293b51b14b5dff13/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ceb8a1dfbba027229221bc05293b51b14b5dff13/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/d7a0e67104a32b905d16c8c1f1621a544d78cca2/predictions/tdeed__fs_comp__fs_comp_length_50__seed-1__test__soft-nms.osl.json) |

#### Table 6(e): Postprocessing

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [fs_comp_nms](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_nms), seed 1 | 83.79 / — | [81.12 / 88.46](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ef7afeb1e7bcf5878bd14daf1814522bccb0989e/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ef7afeb1e7bcf5878bd14daf1814522bccb0989e/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ef7afeb1e7bcf5878bd14daf1814522bccb0989e/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/528450418c20d14f2b43920a5d501afac84a8209/predictions/tdeed__fs_comp__fs_comp_nms__seed-1__test__nms.osl.json) |
| [fs_comp_soft_nms](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/fs_comp_soft_nms), seed 1 | 85.15 / — | [82.69 / 90.86](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7e207bcb237d8be51141fc279a24bb28e371a180/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7e207bcb237d8be51141fc279a24bb28e371a180/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7e207bcb237d8be51141fc279a24bb28e371a180/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/89317d66548042694f2caf89bfee1bafa19393a5/predictions/tdeed__fs_comp__fs_comp_soft_nms__seed-1__test__soft-nms.osl.json) |

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

<!-- osl-dataset-results:end -->

## Artifact availability

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
