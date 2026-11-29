# FineDiving

**Original collection:** Jinglin Xu, Yongming Rao, Xumin Yu, Guangyi Chen, Jie Zhou
and Jiwen Lu, *FineDiving: A Fine-Grained Dataset for Procedure-Aware Action Quality
Assessment*, CVPR 2022. [Paper and BibTeX](https://openaccess.thecvf.com/content/CVPR2022/html/Xu_FineDiving_A_Fine-Grained_Dataset_for_Procedure-Aware_Action_Quality_Assessment_CVPR_2022_paper.html) ·
[Original dataset/code](https://github.com/xujinglin/FineDiving).
The precise-event spotting adaptation is credited separately to
[Hong et al., ECCV 2022](https://jhong93.github.io/projects/spot.html).

## Collection, samples and protocol

Competitive diving RGB video. The original quality-assessment collection has
3,000 performances, 52 dive types, 29 sub-action types and 23 difficulty types,
with procedure boundaries and judging scores. OSL's supported release is a
**four-class point-event spotting derivative**, not the original score-regression task.

| OSL split | Performance clips / unique media | Events |
| --- | ---: | ---: |
| train | 1,801 | 4,182 |
| valid | 450 | 1,063 |
| test | 749 | 1,765 |
| Total | 3,000 | 7,010 |

The spotting release contains **7,010 events**: `Entry`, `Som(s).Pike`,
`Som(s).Tuck`, `Twist(s)`. Preserve released membership rather than reconciling it
to differing prose counts. Evaluation uses class-macro event AP at native-frame
±1 / ±2 tolerances. Train selects parameters, validation selects checkpoints,
and test supplies the final result. Counts follow the pinned author spotting reference.

## Representation and alterations

The 312,256-frame JPEG archive is repackaged into lossless FFV1 Matroska clips.
Decoded sizes are 455×256, 457×256 or 492×256; a 25 Hz conversion clock preserves
frame-indexed annotations. OSL JSON v2 contains video inputs, clip metadata and
events with labels, zero-based `frame` and video-relative `position_ms`.
This does not preserve original audio or broadcast encoding. T-DEED's 224×224
square resize differs from E2E-Spot's recipe; record the transform with results.

## Availability and retrieval

[OSL-loc-FineDiving](https://huggingface.co/datasets/OpenSportsLab/OSL-loc-FineDiving/tree/eb57d8ff662bd5c2fcdeb641870658259b03ea45),
manual research-access gate; accept terms and authenticate with an approved account.
Pin: `eb57d8ff662bd5c2fcdeb641870658259b03ea45`.
Split folders `train`, `valid`, `test` contain Parquet metadata and WebDataset TARs.
Snapshot: **30.33 GB**; extracted media approximately **25.56 GB** in addition to
retained shards. OSL conversion restores missing extracted assets from cached shards.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-loc-FineDiving",
    revision="eb57d8ff662bd5c2fcdeb641870658259b03ea45",
    split="test",
    output_dir="data/finediving",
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

### Main results

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FineDiving_big), seed 1 | 73.23 / 88.88 | [70.20 / 87.82](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/54d85499c36040a9402d40925e0bcc09a1de6571/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/54d85499c36040a9402d40925e0bcc09a1de6571/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/54d85499c36040a9402d40925e0bcc09a1de6571/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/275d63a7d0960ec130f0a7e0a64845416443e80f/predictions/tdeed__finediving__FineDiving_big__seed-1__test__soft-nms.osl.json) |
| [T-DEED — 200MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/FineDiving_small), seed 1 | 71.48 / 87.62 | [72.55 / 88.70](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1b7ad1081b03d1d8ebd0d56829b835458a49d955/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1b7ad1081b03d1d8ebd0d56829b835458a49d955/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1b7ad1081b03d1d8ebd0d56829b835458a49d955/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/acb71771de52a3fd6bb4486f260a7068e867c56d/predictions/tdeed__finediving__FineDiving_small__seed-1__test__soft-nms.osl.json) |

OSL uses Soft-NMS and native-frame tolerances. E2E-Spot paper references retain their original NMS/dilation settings. Released FigureSkating 200MF architectures differ from the paper architecture and have no matched paper target in those rows.

### T-DEED controlled ablations

Study order follows T-DEED Revisited Tables 5 and 6. Paper values identify the study reference; the original per-ablation hyperparameter searches are unavailable. These controlled variants are not exact replications of those selected recipes. NMS ablation rows use NMS scores; the other rows use Soft-NMS.

#### Table 5(a): Temporal module

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_plain_gru](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_plain_gru), seed 1 | 59.09 / — | [65.79 / 84.10](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c22677ba2c35ed6cdb48f4e8e639f71fcb649045/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c22677ba2c35ed6cdb48f4e8e639f71fcb649045/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c22677ba2c35ed6cdb48f4e8e639f71fcb649045/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/10e50ac8a5056c32f79b76d1cb465d4162792e35/predictions/tdeed__finediving__finediving_plain_gru__seed-1__test__soft-nms.osl.json) |
| [finediving_plain_sgp](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_plain_sgp), seed 1 | 60.07 / — | [61.43 / 81.55](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5405fe795b9b0eaaf968f47c64aa1e39c111c6c7/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5405fe795b9b0eaaf968f47c64aa1e39c111c6c7/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5405fe795b9b0eaaf968f47c64aa1e39c111c6c7/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/c44d53c4ef451f0a8b34d6f01249c62ee5005b4f/predictions/tdeed__finediving__finediving_plain_sgp__seed-1__test__soft-nms.osl.json) |
| [finediving_plain_transformer](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_plain_transformer), seed 1 | 59.84 / — | [61.12 / 80.94](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48b2d1d6af72a0315fea950f0dadf8e9a0e1380a/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48b2d1d6af72a0315fea950f0dadf8e9a0e1380a/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48b2d1d6af72a0315fea950f0dadf8e9a0e1380a/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/e188a36526d4644a4a2f6074e60f5a006cce29e7/predictions/tdeed__finediving__finediving_plain_transformer__seed-1__test__soft-nms.osl.json) |

#### Table 5(b): Skip connection

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_sgp_mixer_concat](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_sgp_mixer_concat), seed 1 | 63.67 / — | [63.87 / 82.73](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b46ad4928cb274d8193e4d461ee7e064d08f2322/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b46ad4928cb274d8193e4d461ee7e064d08f2322/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b46ad4928cb274d8193e4d461ee7e064d08f2322/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a27649a1e041bd94b6691f3c2adc93177335fc1c/predictions/tdeed__finediving__finediving_sgp_mixer_concat__seed-1__test__soft-nms.osl.json) |
| [finediving_sgp_mixer_sum](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_sgp_mixer_sum), seed 1 | 61.34 / — | [65.61 / 85.19](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/734187c3730ae4f5a1f51139a4d4e38338450d0a/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/734187c3730ae4f5a1f51139a4d4e38338450d0a/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/734187c3730ae4f5a1f51139a4d4e38338450d0a/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a4ccf820ad12013c71ba143cfa0bbd9ac0fe0083/predictions/tdeed__finediving__finediving_sgp_mixer_sum__seed-1__test__soft-nms.osl.json) |
| [finediving_skip_concat](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_skip_concat), seed 1 | 61.90 / — | [64.84 / 85.24](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/66538a6dc7d06cf454e509140e44b2e9ebfe9648/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/66538a6dc7d06cf454e509140e44b2e9ebfe9648/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/66538a6dc7d06cf454e509140e44b2e9ebfe9648/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/260ed937d206d3c6187d2487932f18a3bba7bdfd/predictions/tdeed__finediving__finediving_skip_concat__seed-1__test__soft-nms.osl.json) |
| [finediving_skip_none](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_skip_none), seed 1 | 63.01 / — | [69.82 / 87.80](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2ba856948c5af7036041a9096b054feb10649eb8/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2ba856948c5af7036041a9096b054feb10649eb8/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2ba856948c5af7036041a9096b054feb10649eb8/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/3ac81fc175e70cc5fa22142fda9bbd51bd1dd252/predictions/tdeed__finediving__finediving_skip_none__seed-1__test__soft-nms.osl.json) |
| [finediving_skip_sum](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_skip_sum), seed 1 | 60.14 / — | [64.08 / 82.64](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/56eaacf0277b1d73d8a31adb4b3f15b0c18b5b1d/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/56eaacf0277b1d73d8a31adb4b3f15b0c18b5b1d/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/56eaacf0277b1d73d8a31adb4b3f15b0c18b5b1d/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/83f8e78ae90c932722078f9da82e99c763b2f75d/predictions/tdeed__finediving__finediving_skip_sum__seed-1__test__soft-nms.osl.json) |

#### Table 6(a): Displacement head

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_dilation_0](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_dilation_0), seed 1 | 63.67 / — | [63.87 / 82.73](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6d5ed8ef06f2c7c7ce2e6f8d8bb7157ba122a20c/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6d5ed8ef06f2c7c7ce2e6f8d8bb7157ba122a20c/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6d5ed8ef06f2c7c7ce2e6f8d8bb7157ba122a20c/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/ffe1be4e53683dc844350493644fef0fcb7aa21c/predictions/tdeed__finediving__finediving_dilation_0__seed-1__test__soft-nms.osl.json) |
| [finediving_dilation_1](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_dilation_1), seed 1 | 61.97 / — | [70.48 / 88.30](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f851ccf87db2ea10a403d4e137cb7d51580b6a91/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f851ccf87db2ea10a403d4e137cb7d51580b6a91/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f851ccf87db2ea10a403d4e137cb7d51580b6a91/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/d2c5bc1b14b1e5a9170202ae054d848580d7b55d/predictions/tdeed__finediving__finediving_dilation_1__seed-1__test__soft-nms.osl.json) |
| [finediving_displacement_1](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_displacement_1), seed 1 | 67.49 / — | [70.63 / 86.69](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/35e52b1a635d9985c02825381f9eea411123cb4f/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/35e52b1a635d9985c02825381f9eea411123cb4f/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/35e52b1a635d9985c02825381f9eea411123cb4f/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1ea16a7b59eae69dc579f08707706d4048ff4ae0/predictions/tdeed__finediving__finediving_displacement_1__seed-1__test__soft-nms.osl.json) |
| [finediving_displacement_2](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_displacement_2), seed 1 | 68.31 / — | [72.06 / 87.73](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6093b6db032553fbe035ab5bc893197e93fc08d7/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6093b6db032553fbe035ab5bc893197e93fc08d7/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/6093b6db032553fbe035ab5bc893197e93fc08d7/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/7a5439feb5c5167d417438e1dfadfbb83b87d802/predictions/tdeed__finediving__finediving_displacement_2__seed-1__test__soft-nms.osl.json) |

#### Table 6(c): Feature extractor

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_gsf_all](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_gsf_all), seed 1 | 67.87 / — | [73.00 / 89.39](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f57e8559d3bf964220374d1360235a103f4ee8ea/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f57e8559d3bf964220374d1360235a103f4ee8ea/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f57e8559d3bf964220374d1360235a103f4ee8ea/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/9c80697e384d2a2c25cfd64e38ba15461919c6fd/predictions/tdeed__finediving__finediving_gsf_all__seed-1__test__soft-nms.osl.json) |
| [finediving_gsf_half](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_gsf_half), seed 1 | 68.40 / — | [72.55 / 88.70](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4df238031b643e76bb3e02d918a0bc7845ea3233/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4df238031b643e76bb3e02d918a0bc7845ea3233/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/4df238031b643e76bb3e02d918a0bc7845ea3233/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/931816b56a2b49881b5e998efc21f83daf975346/predictions/tdeed__finediving__finediving_gsf_half__seed-1__test__soft-nms.osl.json) |
| [finediving_gsm_all](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_gsm_all), seed 1 | 67.95 / — | [73.07 / 88.68](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/8ba31ac00f88ade3a9f925eb296769932d551b46/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/8ba31ac00f88ade3a9f925eb296769932d551b46/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/8ba31ac00f88ade3a9f925eb296769932d551b46/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/d8568eabfe2b7475343ff6725836cd6b1752bf21/predictions/tdeed__finediving__finediving_gsm_all__seed-1__test__soft-nms.osl.json) |
| [finediving_gsm_half](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_gsm_half), seed 1 | 67.47 / — | [72.03 / 89.95](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0aaebb378fd0ebf417d4abd72a4704e47dada829/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0aaebb378fd0ebf417d4abd72a4704e47dada829/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0aaebb378fd0ebf417d4abd72a4704e47dada829/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/a0ac0c2d9b181806786ad376786aeeaa84ddd583/predictions/tdeed__finediving__finediving_gsm_half__seed-1__test__soft-nms.osl.json) |

#### Table 6(d): Clip length

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_length_100](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_length_100), seed 1 | 68.40 / — | [72.55 / 88.70](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2cbeb3817b947ae0746a2479ac431ef13a7baac4/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2cbeb3817b947ae0746a2479ac431ef13a7baac4/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/2cbeb3817b947ae0746a2479ac431ef13a7baac4/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b693f2e6d1cff5822bf4c202ed000f203d1905f1/predictions/tdeed__finediving__finediving_length_100__seed-1__test__soft-nms.osl.json) |
| [finediving_length_200](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_length_200), seed 1 | 65.29 / — | [73.24 / 89.61](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b7f02890230b96574a67e4ee6631125e0477bc17/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b7f02890230b96574a67e4ee6631125e0477bc17/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b7f02890230b96574a67e4ee6631125e0477bc17/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/da0485be73fb8a1cc196a2bbca29b0d7d0fb9654/predictions/tdeed__finediving__finediving_length_200__seed-1__test__soft-nms.osl.json) |
| [finediving_length_25](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_length_25), seed 1 | 66.61 / — | [73.99 / 88.86](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5d24b91fa3dcbb82e5babae1d3983069cd6ac267/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5d24b91fa3dcbb82e5babae1d3983069cd6ac267/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5d24b91fa3dcbb82e5babae1d3983069cd6ac267/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/1b92143f41e92bad489fdd862d515887e856b87b/predictions/tdeed__finediving__finediving_length_25__seed-1__test__soft-nms.osl.json) |
| [finediving_length_50](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_length_50), seed 1 | 64.84 / — | [71.01 / 89.28](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f4089145e22876071fbb1d609b0b622ba24d12d7/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f4089145e22876071fbb1d609b0b622ba24d12d7/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/f4089145e22876071fbb1d609b0b622ba24d12d7/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/37450e7131b33d50f3ebc4cfb3f275db966ce007/predictions/tdeed__finediving__finediving_length_50__seed-1__test__soft-nms.osl.json) |

#### Table 6(e): Postprocessing

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [finediving_nms](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_nms), seed 1 | 71.10 / — | [71.73 / 87.65](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5352edf77396260118d54dcae047fb0284ce903c/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5352edf77396260118d54dcae047fb0284ce903c/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5352edf77396260118d54dcae047fb0284ce903c/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/5a59eae8a1d08094f52ef9c77dd8c2bd58e87f4f/predictions/tdeed__finediving__finediving_nms__seed-1__test__nms.osl.json) |
| [finediving_soft_nms](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/tree/finediving_soft_nms), seed 1 | 71.48 / — | [72.55 / 88.70](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48da1ae6ed5d10f1f7555e699670099ac4250ba5/results.json) | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48da1ae6ed5d10f1f7555e699670099ac4250ba5/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/48da1ae6ed5d10f1f7555e699670099ac4250ba5/config.yaml) | [OSL JSON](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/206272e9041eef847f781477f92e662d49b917bb/predictions/tdeed__finediving__finediving_soft_nms__seed-1__test__soft-nms.osl.json) |

### Historical FineDiving releases

These earlier runs predate the clean dataset restart and have incomplete launch provenance. Their seeds and scores are separate from the current campaign; their prediction files are not released. [Historical structured ledger](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/releases/historical.json).

| Method / recipe | Paper ±1 / ±2 (%) | OSL ±1 / ±2 (%) | Model / config | Predictions (OSL JSON) |
|---|---:|---:|---|---|
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/blob/main/versions/v1-finediving-big-seed1/README.md), seed 1 | 73.23 / 88.88 | 72.43 / 89.97 | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b61f927a26ed5b84edcd015eb4cd666212198713/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/b61f927a26ed5b84edcd015eb4cd666212198713/config.yaml) | — |
| [T-DEED — 800MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/blob/main/versions/v1-finediving-big-seed2/README.md), seed 2 | 73.23 / 88.88 | 73.35 / 88.60 | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0688e8a27a1086cd9efc1ec459a64edea581c453/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/0688e8a27a1086cd9efc1ec459a64edea581c453/config.yaml) | — |
| [T-DEED — 200MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/blob/main/versions/v1-finediving-small-seed1/README.md), seed 1 | 71.48 / 87.62 | 69.81 / 89.49 | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/55c6be195a0735046297771e5cde992e242c00f8/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/55c6be195a0735046297771e5cde992e242c00f8/config.yaml) | — |
| [T-DEED — 200MF](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/blob/main/versions/v1-finediving-small-seed2/README.md), seed 2 | 71.48 / 87.62 | 73.28 / 89.27 | [weights](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/16220c992cabc0688cff8aca3b0fb1ebed8bcb84/model.pth) · [config](https://huggingface.co/OpenSportsLab/OSL-loc-TDEED/resolve/16220c992cabc0688cff8aca3b0fb1ebed8bcb84/config.yaml) | — |

### Paper references

- Artur Xarles, Sergio Escalera, Thomas B. Moeslund and Albert Clapés. [T-DEED Revisited: Broader Evaluations and Insights in Precise Event Spotting](https://arturxe2.github.io/files/TDEED_Revisited.pdf). Extended manuscript: Tables 1–2 (main), 5–6 (ablations), 7 (BAS).

- James Hong, Haotian Zhang, Michaël Gharbi, Matthew Fisher and Kayvon Fatahalian. [Spotting Temporally Precise, Fine-Grained Events in Video](https://jhong93.github.io/projects/spot.html). ECCV 2022, Tables 2e, 3e and 4.

<!-- osl-dataset-results:end -->

## Released artifacts

Current model weights, configs, full results and first-epoch baselines are linked in the leaderboard above. Historical FineDiving runs are listed separately. Current campaign training/Slurm logs are archived on Ibex; GitHub publication is pending.

[More localization datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/localization/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
