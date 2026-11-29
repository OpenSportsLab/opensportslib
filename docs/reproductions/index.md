# Research reproductions

Reproduction guides are physically nested by task and method:
`docs/reproductions/<task>/<method>/index.md`. Choose the prediction task, then
follow its method guide to dataset versions, recipes, evaluation contracts and
available evidence. Shared allocation, storage and testing instructions live in
the [Ibex guide](../reproducibility/ibex/index.md).

| Task | Reproduction guides | Datasets | Methods |
| --- | --- | --- | --- |
| Classification | [Guides](classification/index.md) | [Dataset views](../datasets/classification/index.md) | [Methods](../methods/classification/index.md) |
| Localization and spotting | [Guides](localization/index.md) | [Dataset views](../datasets/localization/index.md) | [Methods](../methods/localization/index.md) |
| VQA | [Guides](vqa/index.md) | [Dataset views](../datasets/vqa/index.md) | [Methods](../methods/vqa/index.md) |

## Evidence and results

The [method cards](../methods/index.md) retain original authors, papers, numerical
comparisons and matching weights/config/log links. The [dataset cards](../datasets/index.md)
define source versions, counts, labels, timing and retrieval. The
[Model Zoo](../model-zoo.md) indexes published artifacts. Artifact-card reports,
historical measured runs, new independent reproductions and unpublished library
extensions are separate evidence categories. A workflow page does not add a new
measurement or claim a missing result.

RGB, tracking and skeletons describe inputs within these tasks. Raw provider
collections are in the [source catalog](../datasets/sources/index.md).
