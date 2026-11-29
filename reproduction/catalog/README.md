# Dataset catalog evidence

These are annotation/Hub metadata audits for the canonical cards in
`docs/datasets/`. They are not a runtime dataset registry and do not download
or validate model weights or certify a paper reproduction.

- `dataset-metadata.json`: immutable release commits, access gates, Hub snapshot
  bytes, per-split record/event/question-group counts, logical input-path counts,
  label schemas, and SHA-256 of the JSON or Parquet metadata inspected.
- `download-examples.json`: the 13 canonical public OSL retrieval calls exercised
  with `annotations_only=True`; records refer to reconstructed OSL JSON. This
  validates real API signatures/layouts/returned paths, without fetching media.
- `tennis-annotation-comparison.json`: old/new Tennis pins, unchanged membership,
  label order, complete native event payloads, FPS tolerance 0.01 and exact
  declared clip lengths. Stable hashes serialize sorted video identities with
  events, fps_raw and num_frames using JSON sorted keys.
- `tennis-media-validation.json`: completed full-media checks, 3,445 clips,
  1,305,318 decoded frames, exact split/event totals, unchanged JSON, hard-linked
  storage and the full preparation receipt hash.
- `gar-view-comparison.json`: current classification tracking versus continuous
  spotting `(game_id, position_ms, label)` multisets and exact per-split game IDs.
  Annotation agreement does not resolve the original paper's match provenance.
- `model-artifact-links.json`: verified published weight/config filenames and
  immutable model commits; availability only, without downloading weights or
  measuring the artifact-card claims.
- `spotting-annotation-counts.json`: exact event/sample totals from official/PCA
  SoccerNet JSON and the pinned T-DEED author reference files for precise spotting.

Counts use `len(data)` for JSON or Parquet sample_payload rows, sum each row's
events/answers groups, and count unique input paths per split. A question group
may contain multiple answers. Input paths are logical asset identities, not a
physical-media decoding audit or shard count. Snapshot byte totals include all
files at that commit, including challenge assets if present; trainable subsets
can be smaller and extraction may require additional space.

To update a card, first resolve the intended immutable Hub commit and inspect its
file metadata. Use the existing public OSL split downloader with annotations_only
for supported layouts, or read only the legacy source JSON/Parquet metadata when
conversion is required. Preserve metadata SHA-256 and count definitions, then
review any changed split, label, timing, unknown-label policy or source membership.
Never silently carry an old score onto another source revision.

Tennis full-media receipts and scheduler/test outcomes are documented separately
in `docs/reproducibility/ibex/verification.md`. Source/provider terms and original
paper attribution remain on the corresponding dataset and method pages.
