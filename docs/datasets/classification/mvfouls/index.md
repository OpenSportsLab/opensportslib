# SoccerNet-MVFouls

**Original authors:** Jan Held, Anthony Cioppa, Silvio Giancola, Abdullah Hamdi,
Bernard Ghanem and Marc Van Droogenbroeck. *VARS: Video Assistant Referee System
for Automated Soccer Decision Making From Multiple Views*, CVPR Workshops 2023.
[Paper and BibTeX](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/html/Held_VARS_Video_Assistant_Referee_System_for_Automated_Soccer_Decision_Making_CVPRW_2023_paper.html) ·
[Reference implementation](https://github.com/SoccerNet/VARS).
OSL's multi-view and single-view packaging preserves a task-specific subset;
it does not create a new original dataset.

## Collection and protocols

Soccer foul incidents, live/replay RGB views, annotated by a professional referee.
The original collection contains **3,901 incidents**, at least two synchronized
views per incident and ten foul-description properties. Fine-grained foul type
(8 classes) and offence/severity (4 classes) are distinct tasks. OSL's example
classifier uses the eight-way action head; inspect the manifest label order
rather than assigning the severity label space to that checkpoint.

| OSL view | train | valid | test | Sample unit |
| --- | ---: | ---: | ---: | --- |
| `mvfouls` | 2,916 | 411 | 301 | Multi-view incident |
| `svfouls` | 6,621 | 970 | 706 | Single camera clip |

The 3,628 multi-view rows are not the original 3,901-incident corpus. The 8,297
single-view rows are not independent incidents: live and replay clips can share
an incident. Keep incident assignments consistent across views/splits. The multi-view manifests reference 6,621 / 970 / 706 video paths per split,
8,297 total; this is a metadata asset count, without media decoding. Exclusion
reasons relative to the original corpus are not fully audited here. The legacy
action head includes the eight foul types plus `Unknown`; eight-way recipes
require their configured unknown/ambiguous-label filtering policy.
Use accuracy, balanced accuracy and per-class confusion matrices; classification
has no event-matching tolerance. Split and head must accompany every score.

## Representation and availability

Legacy OSL JSON `annotations_{train,valid,test}.json` plus MP4 input files; multiple
video inputs encode views of one incident. Decode/sampling windows are recipe
settings, not a common native-FPS guarantee. The converted source dimensions,
per-file FPS and event centering must be checked before comparisons.

[OSL MVFouls source](https://huggingface.co/datasets/OpenSportsLab/soccernetpro-classification-vars/tree/e12265b748a085c6c729d39458683815442ebfe7),
`mvfouls` pin `e12265b748a085c6c729d39458683815442ebfe7`, **3.36 GB**.
`svfouls` pin `1a6fa1063203a3c1d09072ef769bea3646b51367`, **3.37 GB**.
Manual gate; an approved authenticated account is required. Original dataset
and broadcast rights apply. Both have JSON manifests rather than Parquet splits.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/soccernetpro-classification-vars",
    revision="e12265b748a085c6c729d39458683815442ebfe7",
    split="annotations_test",
    output_dir="data/mvfouls",
    download_format="json",
)
manifest = Path(result["json_path"])
media_root = Path(result["output_dir"])
print(manifest, media_root)
```

Use the returned paths when setting the task's `annotation_path` and `source_path`.
Repeat with `annotations_train` and `annotations_valid` for the other JSON manifests. `annotations_only=True` retrieves
metadata without media; it does not prepare a trainable dataset.
## Protocol-specific comparison

| Method / evidence | Task | Paper result | OSL result | Weights / config / log |
| --- | --- | --- | --- | --- |
| [VARS](../../../methods/vars/index.md) | Original foul/severity heads | Multi-task MViT + max: foul 0.45 / 0.39, severity 0.43 / 0.34 (accuracy / BA), Tables 4–5 | Not measured | Not released for a matched reproduction |
| OSL MViTv2 multi-view classifier | Model-card task subset | N/A: OSL artifact | Card reports accuracy 0.57, balanced accuracy 0.40, top-2 0.78 | [Artifact and config](../../../model-zoo.md#osl-cls-action-mvitv2); GitHub run log unavailable |

The model-card figures are fractions and lack a complete paper-matched training
ledger; they are not a measured reproduction of VARS.


## Pinned artifact availability

The following file paths and commits were checked on 2026-10-28 without downloading
weights. These public artifacts retain their **model-card-reported** scores; file
availability does not add an independently measured reproduction or a run log.

| Artifact | Weights (HF) | Matching inference config (HF) | GitHub run log |
| --- | --- | --- | --- |
| `OSL-cls-action-mvitv2` | [weights](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2/blob/2fe70be591dc26267af4067b72bde1a5aa8f3212/model.pth.tar) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-cls-action-mvitv2/blob/2fe70be591dc26267af4067b72bde1a5aa8f3212/config.yaml) | Not published |

[More classification datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/classification/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
