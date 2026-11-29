# SoccerNet-XFoul: visual question answering

**Original authors:** Jan Held, Hani Itani, Anthony Cioppa, Silvio Giancola,
Bernard Ghanem and Marc Van Droogenbroeck. *X-VARS: Introducing Explainability in
Football Refereeing with Multi-Modal Large Language Model*, CVPR Workshops 2024.
[Paper, author list and citation](https://arxiv.org/abs/2404.06332).
XFoul builds on [MVFouls](../../classification/mvfouls/index.md); credit its original collection
as well as the referee explanations. OSL's conversion is separate.

## Collection, samples and tasks

Soccer refereeing RGB video with questions, answers/explanations and foul labels.
The paper reports **more than 22,000 video–question–answer triplets**, annotated
by over 70 experienced referees. A video record can hold multiple question/answer
pairs: triplet counts are not equivalent to video-row counts.

| OSL split | Incident records | Referenced videos | Question groups |
| --- | ---: | ---: | ---: |
| train | 2,915 | 6,451 | 11,655 |
| valid | 405 | 860 | 1,620 |
| test | 301 | 706 | 1,204 |
| Total | 3,621 | 8,017 | 14,479 |

These are metadata counts for each resolution; a question group may have several
referee answers, so 14,479 is not a one-answer QA-triplet count. Referenced paths
identify 8,017 logical media assets; this audit does not decode shard members.
The action label set has eight foul types plus `Unknown`; offence labels include
ambiguous card/offence outcomes. Keep the configured unknown-label policy explicit.
The task supports VQA/explanation and classification views with different
label/answer spaces. Record question template, answer normalization, class head,
view aggregation and test split with accuracy/balanced accuracy. Free-text
explanation evaluation must retain the paper's rubric; it is not classification
accuracy. Do not merge XFoul and MVFouls record counts.

## Representation, availability and retrieval

Parquet `sample_payload` metadata and WebDataset TAR video shards; question/answer
fields remain in the reconstructed OSL JSON. `main` contains no downloadable
media release. Choose one resolution and pin it:

| View | Commit | Snapshot storage |
| --- | --- | ---: |
| 224p | `4cbcb5bf9d1f8885aef1bc56361c73e89f17db78` | 3.59 GB |
| 720p | `07539cb2c51a50bfa1ec49906b735426ff567246` | 22.29 GB |

[OSL-XFoul releases](https://huggingface.co/datasets/OpenSportsLab/OSL-XFoul/tree/4cbcb5bf9d1f8885aef1bc56361c73e89f17db78)
were publicly readable at the metadata audit on 2026-10-28. Original broadcast
and annotation terms apply; extraction needs additional local space. Native FPS,
per-file dimensions and selected sampling must be retained in experiment metadata;
branch resolution does not specify a model's input crop.

```python
from pathlib import Path
from opensportslib.tools import download_dataset_split_from_hf

result = download_dataset_split_from_hf(
    repo_id="OpenSportsLab/OSL-XFoul",
    revision="4cbcb5bf9d1f8885aef1bc56361c73e89f17db78",
    split="test",
    output_dir="data/xfoul",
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

These are **artifact-card reports**, not new OSL measurements or the original
X-VARS paper's evaluation. Scores are percentages; complete seed aggregation,
question subsets and processing provenance are not reported by the linked cards.

| Method | Paper comparison | Card accuracy / balanced accuracy | Weights and inference config | GitHub log |
| --- | --- | --- | --- | --- |
| [X-VARS + LoRA](../../../methods/xvars/index.md) | Original paper tables; no matched aggregate assigned | 72.24 / 50.00 | [Artifact](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora) | Unavailable |
| [Qwen2.5-VL-7B + LoRA](../../../methods/qwen-vl/index.md) | No XFoul paper target | 65.77 / 36.59 | [Artifact](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora) | Unavailable |
| [Qwen3-VL-8B + LoRA](../../../methods/qwen-vl/index.md) | No XFoul paper target | 69.96 / 48.33 | [Artifact](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora) | Unavailable |

Full loading details and supporting encoder/decoder components are in the
[Model Zoo](../../../model-zoo.md). A config and its adapters must share a release
revision; the unpinned repository links above identify availability, not a frozen
reproduction bundle.


## Pinned artifact availability

The following file paths and commits were checked on 2026-10-28 without downloading
weights. These public artifacts retain their **model-card-reported** scores; file
availability does not add an independently measured reproduction or a run log.

| Artifact | Weights (HF) | Matching inference config (HF) | GitHub run log |
| --- | --- | --- | --- |
| `OSL-VQA-XFOUL-XVARS-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora/blob/52d5c6cb7890afa4cdd7a052345db25cf2d91bc0/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-XVARS-lora/blob/52d5c6cb7890afa4cdd7a052345db25cf2d91bc0/config.yaml) | Not published |
| `OSL-VQA-XFOUL-qwen2.5-7B-VL-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora/blob/d985a735fce0914839dba32f9408d46a3ab39f36/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen2.5-7B-VL-lora/blob/d985a735fce0914839dba32f9408d46a3ab39f36/config.yaml) | Not published |
| `OSL-VQA-XFOUL-qwen3-8B-VL-lora` | [weights](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora/blob/8c7721ff5fd74a1ad27f64203aa3218c5f9f5db1/adapter_model.safetensors) | [config.yaml](https://huggingface.co/OpenSportsLab/OSL-VQA-XFOUL-qwen3-8B-VL-lora/blob/8c7721ff5fd74a1ad27f64203aa3218c5f9f5db1/config.yaml) | Not published |

The [classification view](../../classification/xfoul/index.md) documents the
incident-level label heads separately. Its task is distinct from QA/explanation
evaluation and does not inherit the VQA artifact-card scores above.

[More vqa datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/vqa/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
