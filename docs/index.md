# Sports AI, from experiment to release

OpenSportsLib provides a shared Python workflow for **classification**,
**action localization/spotting** and **visual question answering**. YAML defines
the experiment; task APIs handle training, inference and evaluation; OSL JSON
connects data and predictions.

<div class="grid cards" markdown>

- **Start an experiment**

    Install the library and run your first task.

    [Get started](getting-started/installation.md) · [First workflow](getting-started/first-workflow.md)

- **Find your data**

    Sources, labels, input representations, immutable versions and download examples.

    [Dataset catalog](datasets/index.md) · [OSL JSON](data/osl-json-format.md)

- **Choose a method**

    Papers, configurations, main results and ablation studies by task.

    [Methods](methods/index.md) · [Released models](model-zoo.md)

- **Reproduce and build**

    Training evidence, dataset leaderboards and an extensible campaign workflow.

    [Research reproductions](reproductions/index.md) · [Developer guide](developer/extensions.md)

</div>

## Available research artifacts

Browse completed localization experiments across T-DEED, NetVLAD/NetRVLAD
and NetVLAD++/NetRVLAD++, with historical runs kept separately. Dataset
leaderboards link weights, matching configs, measured performance and predictions
in OSL JSON. The model catalog also includes classification, VQA and earlier
localization artifacts, each with its own scope and access requirements.

[Browse released models](model-zoo.md) · [Inspect dataset results](datasets/localization/index.md)

## One workflow, explicit task boundaries

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel(config="your_experiment.yaml")
model.train()
predictions = model.infer(test_set="your_test_manifest.json")
model.save_predictions("predictions.json", predictions)
```

Supply media and manifests for your chosen recipe. See the
[training/inference guide](tni/tni.md) for evaluation and task-specific options.
Retrieval and captioning are roadmap areas. New methods and datasets can extend
existing adapters and YAML while ongoing cluster jobs use frozen source snapshots.

[Configuration](config/configuration-guide.md) · [Public API](api/api.md) ·
[Inference server](server/inference-server.md) · [Contribute](contributing.md)

## License and contributors

OpenSportsLib is available under AGPL-3.0 and commercial licensing terms. See the
[repository licenses](https://github.com/OpenSportsLab/opensportslib) for details.
Developed within OpenSportsLab with KAUST contributors
[Jeet Vora](https://jeetv.github.io/),
[Merey Ramazanova](https://meryusha.github.io/) and
[Silvio Giancola](https://www.silviogiancola.com/).
