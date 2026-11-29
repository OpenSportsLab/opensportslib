# Visual question answering methods

Methods answer questions about sports videos or frame sequences. Native
vision-language inputs and cached visual-feature inputs use distinct recipes.

| Method | Task / input | Availability / evidence |
| --- | --- | --- |
| [X-VARS](../xvars/index.md) | Refereeing VQA with CLIP/Video-ChatGPT features | Original human/classification studies and separate artifact report |
| [Native Qwen-VL](../qwen-vl/index.md) | Raw video/frame VQA | Model-family attribution and sports LoRA artifact reports |
| [Qwen + X-VARS features](../qwen-xvars/index.md) | Cached-feature VQA | Unpublished OSL composition |

Use the corresponding [VQA datasets](../../datasets/vqa/index.md).
The X-VARS paper also reports auxiliary classification experiments; they are
kept on its method page without relabeling its VQA recipe as a classification run.

[All methods](../index.md) · [Corresponding datasets](../../datasets/vqa/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/vqa/index.md).
