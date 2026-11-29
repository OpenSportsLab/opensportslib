# Release verification tests

Extensive, real-data, real-training tests for confirming that training still
works end-to-end for the model families OpenSportsLib ships before publishing
a release. **These are not part of the normal fast phase** and every test here
additionally skips itself unless `RUN_OSL_RELEASE_TESTS=1` is set, so it
never runs by accident even under a broad `pytest tests/`. Once enabled,
missing required infrastructure or coverage is a failure, not a skip.

Do not add these to CI. Run them manually, on a machine with a real GPU, real
disk space, and time to spare.

## What's covered

Every dataset fixture prefers a dataset pinned in the
[`OpenSportsLab/osl-ready-datasets`](https://huggingface.co/collections/OpenSportsLab/osl-ready-datasets)
Hugging Face collection — the org's sharded (parquet + webdataset) datasets —
and falls back to a known-good, real, but loose-file dataset only while the
sharded one isn't populated yet. See "Preferring OSL-ready (sharded)
datasets" below.

| File | Task | OSL-ready (preferred) | Fallback (used until the above is published) | Model families |
| --- | --- | --- | --- | --- |
| `test_classification_release.py` | classification | `OpenSportsLab/OSL-XFoul`¹ | `OpenSportsLab/OSL-cls-UEFA-fouls` (gated) | MVNetwork (r3d_18, mc3_18, r2plus1d_18, s3d, mvit_v2_s), HF VideoMAE full-model |
| `test_localization_release.py` | localization (E2E) | `OpenSportsLab/OSL-SNBAS` | `OpenSportsLab/soccernetpro-localization-tennis` (public) | E2E (rn18/rn50/rny002/rny008_gsm/convnextt x gru/deeper_gru/mstcn/asformer), E2E+DALI |
| `test_localization_release.py` | localization (features) | `OpenSportsLab/OSL-SoccerNet` | `OpenSportsLab/SoccerNet-ActionSpotting-Features` (public, ~111GB full) | ContextAware (CALF), LearnablePooling (NetVLAD++) |
| `test_vqa_release.py` | VQA | `OpenSportsLab/OSL-XFoul`¹ | none — fails if unpublished | X-VARS/VideoChatGPT LoRA, CLIP+Qwen LoRA, native QwenVL LoRA |

¹ OSL-XFoul is dual-purpose: the same RefPal/MVFouls-style clips carry both
classification labels and VQA question/answers, so it's the preferred
dataset for both tasks.

As of the last check, all three OSL-ready datasets (`OSL-XFoul`, `OSL-SNBAS`,
`OSL-SoccerNet`) are unpublished placeholder repos, so every fixture
currently takes its fallback path. Re-run after any of them lands to switch
automatically — no code change needed.

The suite materializes `frames_npy` inputs from raw release videos and runs
tracking classification from `SoccerNet-GAR@tracking`. Retrieval and
description/captioning still have no first-class training workflow in the
library, so they have no release-training entry yet.

## Prerequisites

- A working `opensportslib` install with GPU support (`opensportslib setup`).
- The runner provisions the default Qwen VQA profile (`opensportslib setup
  --vqa_qwen`) as part of its setup stage. X-VARS requires a separate
  environment/profile because its pinned Transformers stack conflicts with
  Qwen; select it with `OSL_TEST_VQA_PROFILE=xvars` before using the same
  runner. Enabled release verification fails if provisioning fails.
- For DALI E2E localization: `opensportslib setup --dali`. Enabled release
  verification fails if DALI is absent.
- `HF_TOKEN` (or `HUGGINGFACE_TOKEN`) exported for any gated dataset —
  currently `OSL-cls-UEFA-fouls`. Request access on the dataset's HF page
  first; enabled release verification fails with instructions if access isn't granted.
- Disk space: the tennis and UEFA-fouls datasets are small (~250MB–1.4GB),
  but the full `SoccerNet-ActionSpotting-Features` dataset is ~111GB and the
  QwenVL-native VQA backend downloads an 8B-parameter model. Set
  `OSL_RELEASE_DATA_DIR` to point dataset downloads at a disk with room —
  and reuse it across runs, since already-downloaded files won't be
  re-fetched.

## Running

Set `RUN_OSL_RELEASE_TESTS=1` on the prepared release machine, then use the
repository's single command: `bash scripts/run_tests.sh`. Dataset/cache tuning
uses the environment variables below; the command itself never changes.

### Profiles and scale

Release verification defaults to `OSL_RELEASE_SCALE=full`: all selected data,
the canonical preset epoch schedules, fresh checkpoint loading, and the full
localization E2E matrix. Use `OSL_RELEASE_SCALE=bounded` only for a smaller
debugging run.

Run each required profile in its own prepared environment:

```bash
RUN_OSL_RELEASE_TESTS=1 OSL_RELEASE_PROFILE=qwen bash scripts/run_tests.sh
RUN_OSL_RELEASE_TESTS=1 OSL_RELEASE_PROFILE=xvars OSL_TEST_VQA_PROFILE=xvars bash scripts/run_tests.sh
RUN_OSL_RELEASE_TESTS=1 OSL_RELEASE_PROFILE=gar bash scripts/run_tests.sh
```

The X-VARS profile downloads/caches `OpenSportsLab/base_model_videoChatGPT`
and `OpenSportsLab/trained-clip-vit-large-patch14`, then invokes the repository
feature/index preprocessing tools. The GAR profile requires approved access to
`OpenSportsLab/SoccerNet-GAR@tracking` and a platform with usable PyG binary
extensions. Each report includes a commit-bound `release-manifest.json`; all
three manifests must pass for a release tag. Copy those manifests to the
release coordinator and verify them with
`python scripts/verify_release_manifests.py <qwen> <xvars> <gar>`.

## Tuning a run

### Preferring OSL-ready (sharded) datasets

The org publishes a curated set of datasets as parquet + webdataset shards —
a handful of large files per split — under the
[`OpenSportsLab/osl-ready-datasets`](https://huggingface.co/collections/OpenSportsLab/osl-ready-datasets)
collection, specifically so consumers don't have to pull thousands of
individual clips one at a time. Every dataset fixture in this suite calls
`_release_common.prefer_osl_ready_dataset(primary, fallback)`: it checks
whether the OSL-ready `primary` repo is populated yet and, if so, downloads
it via `_release_common.download_shard_split()` — a thin wrapper around
`opensportslib.tools.hf_transfer.download_dataset_split_from_hf(...,
download_format="parquet")`, which does
`snapshot_download(allow_patterns=[f"{split}/*"])` and converts the result
to a local OSL v2 JSON. If that split's converted JSON already exists in the
output directory, the Parquet/WebDataset download and conversion are skipped.
Only if `primary` isn't populated yet does it fall
back to `fallback` — a known-good, currently-populated but non-sharded
dataset, downloaded with the file-count capping described below.

This means: no dataset-count-capping env var below has any effect once the
corresponding OSL-ready dataset is published — a sharded download is a
handful of files regardless of how many samples are in the split. The caps
only matter for the fallback path, which is what every fixture currently
uses (see the table above).

### Why fallback file counts are capped by default

The fallback datasets are loose per-clip/per-game files on the Hub (3450
files for the tennis dataset, 2210 for the SoccerNet feature dataset).
Downloading thousands of individual small files is slow and can trip
Hugging Face's API rate limit (1000 requests/5min on a free account — this
suite has hit it). So the fallback path in each fixture lists files first
(one cheap API call), then downloads only an annotation file plus a capped
number of referenced media files — never a blind "download the whole repo".

### Variables

Every test honors these environment variables so a run can be scaled from a
quick sanity pass up to a full release-scale run:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OSL_RELEASE_CACHE_DIR` | `<repo>/.release_test_cache` | Where materialized configs and run outputs (checkpoints/logs/predictions) go. |
| `OSL_RELEASE_DATA_DIR` | `<cache dir>/data` | Where datasets are downloaded to / read from. Point this at a folder that already hosts the datasets (a shared drive, a previous run) and nothing gets re-downloaded or overwritten — huggingface_hub only fetches files that are missing or changed. Independent of `OSL_RELEASE_CACHE_DIR` so a large, reusable dataset cache can live separately from ephemeral run outputs. |
| `OSL_RELEASE_EPOCHS` | varies per test (1–3) | `TRAIN.epochs` override. `0` keeps each config's own default. |
| `OSL_RELEASE_MAX_CLIPS` | `40` | **Fallback only.** Cap on localization E2E clips downloaded per split (tennis dataset, 3450 files total). `all` forces the full dataset. No effect once `OSL-SNBAS` is published. |
| `OSL_RELEASE_MAX_GAMES` | `10` | **Fallback only.** Cap on games downloaded per split for the feature-based (CALF/NetVLAD++) localization tests (2210 files total). `all` downloads the full ~111GB dataset. No effect once `OSL-SoccerNet` is published. |
| `OSL_RELEASE_CLS_NUM_FRAMES` | `16` | `DATA.inputs.video.sampling.num_frames` override for the classification backbones. |
| `OSL_RELEASE_CLS_REPO` | `OpenSportsLab/OSL-XFoul` | Override the preferred (OSL-ready) classification dataset. |
| `OSL_RELEASE_CLS_FALLBACK_REPO` | `OpenSportsLab/OSL-cls-UEFA-fouls` | Override the fallback classification dataset. |
| `OSL_RELEASE_LOC_E2E_REPO` | `OpenSportsLab/OSL-SNBAS` | Override the preferred (OSL-ready) E2E localization dataset. |
| `OSL_RELEASE_LOC_E2E_FALLBACK_REPO` | `OpenSportsLab/soccernetpro-localization-tennis` | Override the fallback E2E localization dataset. |
| `OSL_RELEASE_LOC_FEATURES_REPO` | `OpenSportsLab/OSL-SoccerNet` | Override the preferred (OSL-ready) feature-based localization dataset. |
| `OSL_RELEASE_LOC_FEATURES_FALLBACK_REPO` | `OpenSportsLab/SoccerNet-ActionSpotting-Features` | Override the fallback feature-based localization dataset. |
| `OSL_RELEASE_VQA_REPO` | `OpenSportsLab/OSL-XFoul` | Override the VQA dataset (no fallback exists). |
| `HF_TOKEN` / `HUGGINGFACE_TOKEN` | unset | Auth for gated dataset repos (currently the classification fallback). |

## How configs are built

`opensportslib/configs/<task>/<name>.yaml` files are not self-contained — the
library layers them on top of `opensportslib/configs/default.yaml` and
`opensportslib/configs/<task>/default.yaml` at load time, but only when the
config path physically lives inside `opensportslib/configs/<task>/` (see
`opensportslib/core/config/loader.py::_compose_yaml_layers`). `_release_common.
materialize_config()` reuses the library's own `load_config()` to get that
real composition, deep-merges this suite's dataset/run overrides on top, and
writes the fully-resolved result under `OSL_RELEASE_CACHE_DIR/configs/` so it
loads as a plain standalone file. This means every release test trains with
the same defaults a real user gets from the canonical config, not a
hand-rolled approximation of them.

## Updating this suite after a release

If a release adds a new backbone, head, or task:

1. Add it to the relevant matrix (`MVNETWORK_BACKBONES`, `E2E_BACKBONES`/
   `E2E_HEADS`/`E2E_MATRIX`, etc.).
2. If it needs a new canonical config, make sure one exists under
   `opensportslib/configs/<task>/` first — these tests deliberately don't
   hand-roll model configs, they override the real ones.
3. If a dataset referenced here has changed shape (most likely: `OSL-XFoul`
   going from an empty placeholder to a real upload, or `OSL-cls-UEFA-fouls`'s
   label schema), fix the conversion helper called out in that test file's
   module docstring — each one names the exact function to look at first.

### Frozen video pose pilot

The optional real-weight pose check runs through the same test entry point. Set
`RUN_OSL_RELEASE_TESTS=1 OSL_RELEASE_POSE=1` and
`OSL_RELEASE_POSE_MANIFEST=/absolute/public-pilot.json`, then run
`bash scripts/run_tests.sh` in the installed pose/GPU environment. An enabled pose
check fails on missing CUDA, dependencies, artifacts, or pilot inputs.
The manifest contains `repo_id`, a 40-character dataset `revision`, a `rights`
statement, and `videos: [{path, cases}]`. Cases must collectively cover
`far_player`, `fast_swing`, `occlusion`, `camera_cut`, and `extra_people`.
Downloads/provenance use the shared release helpers. To benchmark another
frontend or a trained action checkpoint, override the corresponding task config:

- `OSL_RELEASE_POSE_CLASSIFICATION_CONFIG`: classification config; defaults to
  `examples/tennis/classification_skeleton.yaml`.
- `OSL_RELEASE_POSE_LOCALIZATION_CONFIG`: localization config; defaults to
  `examples/tennis/localization_skeleton.yaml`.

Set both variables when overriding both tasks. Reports and caches are retained
in release outputs.
See the [pilot protocol](../../docs/preprocessing/video-to-skeleton.md#public-tennis-benchmark-and-release-acceptance).
