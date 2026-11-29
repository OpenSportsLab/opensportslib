# Run and extend an experiment campaign

## One command

Run from a source checkout with the training environment installed:

```bash
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml
```

The public campaign includes registered main recipes and ablations, with one seed
per experiment. Unsupported/source-only studies remain visible in the inventory.
Each independent method/dataset group passes its complete data gate before GPU
arrays are submitted. Missing splits or incompatible media block that group;
partial data never silently becomes a smaller training benchmark.

## Local configuration

Copy [the profile example](https://github.com/OpenSportsLab/opensportslib/blob/dev/reproduction/ibex.example.yaml)
to `reproduction/localization.local.yaml`, or pass `--profile /path/to/profile.yaml`.
The companion file is ignored by Git. Set storage roots, your environment and any
account/resource overrides there. Credentials remain in the provider's credential
store or environment, not in YAML or evidence. `OSL_CLUSTER_PROFILE` can select a
profile for repeated use.

Model publication is an explicit campaign/profile choice. When enabled, configure
your authorized repositories: one per method and one revision per experiment.
The default GitHub mode retains a sanitized archive for reviewed publication.

## Inspect and filter

```bash
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml --dry-run
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml --algorithm tdeed --experiment FineDiving_small
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml --resource train.time=2-00:00:00
```

Dry runs do not contact Slurm. Existing queued/running experiment identities are
reported rather than submitted again. Fresh full attempts require the explicit
`--from-scratch` option.

## Data, execution and logging

CPU preparation reuses pinned downloads and conversion tools, locks shared assets
and validates complete split/media/class/time-axis contracts. Per-recipe model
checks are separate from first-epoch regression attempts. E2E precise recipes can
run the pinned author-code verification automatically; unsupported GRU*, coarse
and BAS protocols remain explicit blockers.

GPU workers copy required media to unique node-local workspaces and verify the
staged hashes. Insufficient space fails the attempt; there is no shared-storage
training fallback. Checkpoints, complete raw logs and operational state stay on
persistent storage. Each attempt has separate stdout/stderr, training history,
first-epoch evidence and resource measurements.

A completed first-epoch baseline causes a fresh-initialization one-epoch regression
run using the original seed, scheduler horizon, complete data and validation cadence.
Losses and any normally measured validation metrics must match at the original
record's precision. A mismatch fails verification and does not trigger full training.
Verification attempts never replace training baselines.

## Resources and recovery

Profiles submit through Ibex's `batch` routing policy. Default full runs request
one A100/V100, six CPUs, 45 GB RAM and 24 hours. Verification requests four hours.
Recorded longer profiles are retained for experiments with measured timeouts or
memory requirements. For example, the completed T-DEED SoccerNet 800MF run used an
80 GB A100 and took approximately 51 hours; its profile allows three days.

Timeout recovery records longer allocations in 24-hour increments and preserves
attempt evidence. Keep account-specific constraints in the private profile.

## Dataset result tables

The public release index drives method studies, dataset leaderboards, Model Zoo
and Hugging Face README blocks. Tables distinguish reported paper references from
measured OSL results and link immutable weights, configs and OSL JSON predictions.
Prediction filenames identify method, dataset/input, variant, seed, split and
postprocessor; original numeric values and time axes are preserved.

Only completed published runs enter the release index. New results stage a public
documentation update outside the development checkout, so other algorithm work
can continue independently. Raw scheduler records, personal paths and failure
journals stay local. A `.publication-hold` file under the configured output root
allows private reporting/recovery to continue while remote publication awaits review.

[Publication contract](../../reproductions/index.md) · [Trained models](../../model-zoo.md)
