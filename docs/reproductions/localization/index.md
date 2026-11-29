# Localization and spotting reproductions

Timestamped event spotting from RGB, precomputed features or tracking measurements.
Each method has a task-owned guide under `docs/reproductions/localization/<method>/index.md`.
Method cards retain original author/paper credit, numerical targets and available
artifact links; these guides describe the matching experiment scope and evidence.

| Reproduction guide | Dataset / input scope | Evidence status |
| --- | --- | --- |
| [T-DEED](tdeed/index.md) | finediving, finegym, figureskating, tennis, soccernet, soccernetball | Released experiment versions and historical FineDiving runs have linked artifacts and measured results. |
| [E2E-Spot](e2espot/index.md) | finediving, finegym, figureskating, tennis, soccernet, soccernetball | Paper targets and training recipes exist. No completed measured reproduction for the current campaign is recorded; unrelated Tennis/BAS artifacts are not substituted for these experiments. |
| [NetVLAD / NetRVLAD](netvlad/index.md) | soccernet | Four single-seed experiment versions are released with measured results, weights, configs and OSL predictions. |
| [NetVLAD++ / NetRVLAD++](netvladpp/index.md) | soccernet | Four single-seed experiment versions are released with measured results, weights, configs and OSL predictions. |
| [CALF](calf/index.md) | soccernet | A training recipe and original paper results are documented; a matched independently measured OSL reproduction is unavailable. |
| [SpoTTA adaptation](spotta/index.md) | header-tracking | The route is implemented, but verified original publication targets and measured reproduction results are unavailable. No compatible RGB benchmark is inferred from private HDF5 inputs. |
| [Rule-based 3D header spotting](header-rules/index.md) | header-tracking | Variant diagnostics are recorded on the method card. The Hub artifact is config-only and gated; raw tracking and a standalone paper target are unavailable. |
| [Skeleton and graph localization](skeleton-classification/index.md) | tennis-dallas | This is an unpublished library localization baseline without a recorded paper target or measured reproduction release. |

## Comparing a reproduced run

Pin the task-specific data view and recipe, preserve the source evaluation
protocol, select checkpoints using validation and report independent seed results
and aggregation. Original-paper scores, artifact-card reports, measured OSL
reproductions and unpublished baselines retain separate labels.

[Datasets](../../datasets/localization/index.md) · [Methods](../../methods/localization/index.md) · [All reproductions](../index.md) · [Ibex execution and testing](../../reproducibility/ibex/index.md).

## Datasets and leaderboards

- [finediving](../../datasets/localization/finediving/index.md)
- [finegym](../../datasets/localization/finegym/index.md)
- [figureskating](../../datasets/localization/figureskating/index.md)
- [tennis](../../datasets/localization/tennis/index.md)
- [soccernet](../../datasets/localization/soccernet/index.md)
- [soccernetball](../../datasets/localization/soccernetball/index.md)

## Methods

[Localization method catalog](../../methods/localization/index.md) holds papers, experiment lists and protocol-specific results.
