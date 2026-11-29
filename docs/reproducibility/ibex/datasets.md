# Dataset preparation and storage

Use the [dataset catalog](../../datasets/index.md) for sources, pinned revisions,
access gates, labels, media geometry and split/evaluation protocols.

Set `data_root` and `output_root` in your ignored cluster profile. The launcher
keeps master media under `data_root`, deduplicates acquisition with per-asset
locks and validates every required split before admitting GPU experiments.

The normal campaign command prepares data automatically. To prepare assets only:

```bash
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml --datasets-only
python tools/slurm/queue_experiments.py --campaign reproduction/localization.yaml --datasets-only --dataset tennis
```

CPU reports live under the configured output directory. A successful transfer does
not establish paper compatibility: validate annotations, class order, full media,
checksums, native event positions and the method's required resolution.

FineGym full source videos are distinct from the original padded spotting clips.
FigureSkating protocols share physical broadcasts but retain separate logical
performance intervals. SoccerNet's available-frame policy uses the shorter of
the reference window and decoded media; longer sources keep the reference limit.
Tennis acquisition retains the pinned original source; each method's config
states its working resize, including 256×144 for the T-DEED recipe.

GPU staging always checks node-local free space and verifies copied hashes.
Persistent master data are not a fallback training reader when local staging fails.
