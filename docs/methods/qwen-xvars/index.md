# Qwen with X-VARS features

**Status:** unpublished OSL composition. No distinct paper, numerical paper target
or independently identified author list is assigned to this fusion method.
Credit [X-VARS and its authors](../xvars/index.md), CLIP/Video-ChatGPT features,
and the selected Qwen language model separately. This route uses a language
backbone with projected cached visual features; it is different from
[native Qwen-VL](../qwen-vl/index.md).

## Supported recipes and experiments

[opensportslib/configs/vqa/qwen.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen.yaml) configures inference;
[opensportslib/configs/vqa/qwen_lora.yaml](https://github.com/OpenSportsLab/opensportslib/blob/dev/opensportslib/configs/vqa/qwen_lora.yaml) configures feature-based
LoRA training. The current recipe selects `Qwen/Qwen3.5-9B-Base`; replacing the
language checkpoint is an experiment change, not a native video encoder upgrade.
Backbone attribution: Qwen Team, *Qwen3.5: Towards Native Multimodal Agents*,
February 2026 ([official citation/model card](https://huggingface.co/Qwen/Qwen3.5-9B-Base)).
Use the provider's revision and license with the chosen backbone. X-VARS visual features and referee priors retain their own pins.

| Experiment | Dataset/protocol | Original paper score | Measured OSL | Artifacts |
| --- | --- | --- | --- | --- |
| Feature-based inference / LoRA | Configured XFoul questions and split | N/A: unpublished composition | Not measured | No verified paired HF release or GitHub run log |

Input feature dimension, projection, visual-token ordering, prompt/answer mask,
frame sampling and priors must match training. No seed aggregate or valid paper
gap is available. General Qwen benchmarks and native Qwen-VL card scores are not
scores for this composition. See the [VQA workflow](../../tools/vqa.md) for the
implemented route and feature preparation.
## Portable configuration

Configure the pinned dataset's returned manifest/media paths before running this
recipe. Task initialization uses the existing API:

```python
from opensportslib.apis import VQAModel

model = VQAModel(config="opensportslib/configs/vqa/qwen.yaml")
```

Training/inference/evaluation follow the [task workflow](../../tni/tni.md).
Save predictions explicitly with `save_predictions(...)`. Record dataset commit,
input transform, class order, seed, checkpoint-selection rule and final evaluator.

[Methods](../index.md) · [Datasets](../../datasets/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

Reproduction guides: [Visual question answering](../../reproductions/vqa/qwen-xvars/index.md).
