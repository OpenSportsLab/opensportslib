# SpoTTA: test-time adaptation for action spotting

**Publication status:** an implemented OSL adaptation route. A verified original
paper, complete author list and matching published result table are not supplied
in the repository; none is inferred from similarly named work. The base
[E2E-Spot](../e2espot/index.md) retains its original authorship and citation.

## Method, recipe and experiments

Configured E2E-Spot adaptation uses a teacher/student state, confidence gating,
memory and robust batch-normalization tethering. Recipe:
[opensportslib/configs/localization/e2e_spotta.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/localization/e2e_spotta.yaml).
The implementation validates supported settings and uses `adapt_then_predict`;
adaptation state must be reset at the documented sequence boundary. It does not
mutate the immutable base model. Record base checkpoint, stream order, updates,
augmentation and reset policy for every evaluation.

| Experiment | Paper target | Measured OSL | Weights / config / log |
| --- | --- | --- | --- |
| E2E-Spot + SpoTTA | Unavailable | Not measured in this catalog | No verified reproduction bundle |

No adaptation gains or seeds are invented. The original E2E-Spot paper scores
apply with adaptation disabled; a test-time-adapted stream requires its own
protocol. User-supplied datasets/streams determine resolution, labels, timing
and metric tolerances. [Header-tracking collections](../../datasets/localization/header-tracking/index.md)
and RGB header tasks must not be conflated: their inputs are different.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import LocalizationModel

model = LocalizationModel(config="opensportslib/configs/localization/e2e_spotta.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Localization and spotting](../../reproductions/localization/spotta/index.md).

## Released header artifacts

These earlier FWWC19 header releases retain their original recipe and evaluation
scope; they are separate from new paper reproduction experiments. Artifact
availability does not establish a reproduced paper result.

- [OpenSportsLab/OSL-loc-e2e-spotta-Header-Spotting-FWWC19](https://huggingface.co/OpenSportsLab/OSL-loc-e2e-spotta-Header-Spotting-FWWC19/tree/d50fe40e5e79389bc491a55b08563a8222754de2): pinned weights and matching configuration.
