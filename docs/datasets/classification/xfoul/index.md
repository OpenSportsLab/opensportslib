# SoccerNet-XFoul: foul-property classification

**Original authors:** Jan Held, Hani Itani, Anthony Cioppa, Silvio Giancola,
Bernard Ghanem and Marc Van Droogenbroeck. *X-VARS: Introducing Explainability in
Football Refereeing with Multi-Modal Large Language Model*, CVPR Workshops 2024.
[Paper, author list and citation](https://arxiv.org/abs/2404.06332).
XFoul builds on [MVFouls](../mvfouls/index.md); credit its original collection
as well as the referee explanations. OSL's conversion is separate.

## Collection, samples and tasks

Soccer referee incidents with one or more RGB views. The original XFoul paper
introduces questions and explanations; this page covers the accompanying OSL
classification labels rather than a new paper benchmark.

| Split | Incident samples | Referenced video inputs |
| --- | ---: | ---: |
| train | 2,915 | 6,451 |
| valid | 405 | 860 |
| test | 301 | 706 |
| Total | 3,621 | 8,017 |

The `action` head contains Challenge, Dive, Elbowing, High leg, Holding, Pushing,
Standing tackling, Tackling and `Unknown`. Other heads describe contact,
body part, upper-body part, multiple fouls, intent to play, ball contact,
handball, handball offence and offence severity. Some labels encode ambiguous
outcomes; preserve the manifest's label order and explicitly state any filtering
or remapping. Eight-way foul classification must define its Unknown-label policy.

Report the target head, view aggregation, class mapping, split and classification
accuracy/balanced accuracy. Multiple video inputs do not make an incident multiple
independent samples. The release has different counts from
[SoccerNet-MVFouls](../mvfouls/index.md); their test protocols are not interchangeable.
The [VQA view](../../vqa/xfoul/index.md) describes question/answer counts and the
original explanation evaluation.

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

## Classification results and artifacts

No matched OSL classification reproduction or independently reported paper target
is recorded for these exact converted XFoul label heads. The
[VARS method](../../../methods/vars/index.md) reports results on MVFouls, and the
[X-VARS method](../../../methods/xvars/index.md) distinguishes auxiliary paper
classification studies from VQA artifact reports. Those values are not assigned
to this classification view. Matching classification weights, inference configs
and GitHub logs are unavailable.

[More classification datasets](../index.md) · [All datasets](../../index.md) · [Methods](../../../methods/classification/index.md) · [Ibex reproduction and testing](../../../reproducibility/ibex/index.md)
