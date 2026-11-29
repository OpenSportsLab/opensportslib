# Localization and spotting methods

Methods predict event labels and positions on a video or tracking clock.
Compare methods only under the same input version, split and event-matching metric.

| Method | Task / input | Availability / evidence |
| --- | --- | --- |
| [T-DEED](../tdeed/index.md) | RGB precise event spotting | Released experiments and separate historical FineDiving runs |
| [E2E-Spot](../e2espot/index.md) | RGB event spotting | Original-paper recipes; BAS is a library extension |
| [NetVLAD / NetRVLAD](../netvlad/index.md) | Feature-based action spotting | PCA target and controlled feature variants |
| [NetVLAD++ / NetRVLAD++](../netvladpp/index.md) | Temporally aware feature pooling | Explicit feature and residual-free variants |
| [CALF](../calf/index.md) | Context-aware feature spotting | Original v1 targets and distinct packaged v2 recipe |
| [SpoTTA](../spotta/index.md) | Test-time adaptation of E2E-Spot | Implemented route; verified publication target unavailable |
| [Header rules](../header-rules/index.md) | 3D skeletal/ball header spotting | Seven single-game diagnostics; config-only artifact |
| [Skeleton / graph baselines](../skeleton-classification/index.md#supported-experiments) | Configured framewise swing localization | Shared family with classification; unpublished adaptation |

Use the corresponding [localization dataset view](../../datasets/localization/index.md).
Adapted and unadapted E2E-Spot results require separate evaluation protocols.

[All methods](../index.md) · [Corresponding datasets](../../datasets/localization/index.md) · [Ibex reproduction and testing](../../reproducibility/ibex/index.md)

[Task-specific reproduction guides](../../reproductions/localization/index.md).
