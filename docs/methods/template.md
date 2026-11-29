# Method-card template

Create `docs/methods/<method>/index.md` for each user-facing method. Link it from
the relevant `docs/methods/{classification,localization,vqa}/index.md` pages and
navigation groups, and link every supported dataset/protocol. Shared methods keep
one page and appear in each applicable task group. Tracking inputs are a modality,
so classify the method by the labels or events it predicts. Shared encoders, heads and temporal
blocks receive citations within the method that uses them.

```markdown
# Method

Authors, original paper title, venue/year, primary paper/citation and author code.
State publication status and distinguish later revisions and library extensions.

## Task and implementation

Public task wrapper, modalities, supported recipe IDs/paths and shared components
with original credit. Keep training recipes distinct from released inference configs.

## Experiments and source results

Dataset/release + split + input representation + preprocessing + model variant
+ metric/unit/tolerance + original paper/table result + seeds/aggregation.
Relevant main results and implemented ablations; link remaining paper tables.
Mark missing targets unreported, never replace them with a different protocol.

## OSL evidence and artifacts

Independent seed results, mean/std and signed paper gap where applicable.
Separate original-paper, artifact-card and measured-reproduction evidence.
HF weights/config share an immutable release commit; GitHub logs and metrics
identify recipe, seed, dataset hashes and environment. State access requirements.

## Portable usage and limitations

Existing public task API, inputs and necessary preprocessing. Explain differences,
unavailable evaluation and validation scope. Link the Ibex guide for cluster execution.
```

An imported author checkpoint, passing data validation or scheduling an experiment
is not a measured OSL reproduction. Library-only baselines and unpublished
extensions have no fabricated paper, source author list or numerical paper target.

Put each task-specific reproduction procedure in
`docs/reproductions/<task>/<method>/index.md` and link it from the method card.
The procedure owns data/recipe selection and validation scope; the method card
retains papers, numerical comparisons and artifact links.
