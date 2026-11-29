# Campaign and adapter contract

Campaign YAML declares methods, datasets, experiment matrices, seed selection,
resource profiles, baseline locations and optional publication. Keep machine and
account overrides in an ignored local profile.

Algorithm adapters own task training, evaluation, checkpoint handling and exact
first-epoch comparison. Dataset adapters own acquisition, preparation and full
validation. New variants using existing adapters require YAML/registry changes;
new data formats or task semantics require an adapter and tests.

Each method/dataset group has a complete data gate. Per-recipe scientific blockers
remain explicit. Shared assets are locked and reused; experiments form resource
arrays without a hard-coded account concurrency cap.

Full training produces the original baseline. A matching completed first epoch
causes one-epoch verification from original initialization; incomplete histories
lead to a fresh full attempt. Active identities are deduplicated. GPU type changes
are recorded without relaxing equality. Four-hour verification exhaustion is
incomplete, not a reason to reduce the data.

[Executable launcher](https://github.com/OpenSportsLab/opensportslib/blob/dev/tools/slurm/queue_experiments.py) ·
[Run a campaign](training.md)
