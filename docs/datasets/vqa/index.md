# Visual question answering datasets

Video/frame inputs paired with questions, answers and explanation protocols.
QA triplets, question groups, incident records and classification labels use
different counting units.

| Dataset view | Task / input | Availability / evidence |
| --- | --- | --- |
| [SoccerNet-XFoul](xfoul/index.md) | Refereeing questions, answers and explanations | 224p / 720p Parquet and video shards |

## Configured inputs without a published QA benchmark

[SoccerNet-GAR frames](../classification/soccernet-gar/index.md) can be consumed by the
configured native Qwen-VL frame-array route. Its classification labels and
paper scores do not define QA ground truth or a published VQA leaderboard.
See the [VQA methods](../../methods/vqa/index.md) for the supported routes.

[All datasets](../index.md) · [Corresponding methods](../../methods/vqa/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/vqa/index.md).
