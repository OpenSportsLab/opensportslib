# Dataset-card template

Create `docs/datasets/<task>/<dataset>/index.md`, where task is `classification`,
`localization` or `vqa`. Add the card to that task's index, the main dataset catalog
and the matching navigation group. Raw provider collections live under
`docs/datasets/sources/<source>/index.md`.

When a collection supports several tasks, give each task its own card, link the
related cards, and document that view's labels, splits, counts, retrieval and
results. Keep source attribution on each card. Do not reuse another task's scores
or claim shared media are independent collections. Preserve old browser URLs with
short forwarding pages when relocating existing cards.

Copy this outline and replace every placeholder before merging.

```markdown
# Dataset family

Original authors (complete named attribution), original title, venue/year,
primary paper/DOI/project, reference implementation and citation/BibTeX link.
Credit later annotation adaptations, source providers and OSL conversion separately.
State explicitly if no dataset paper is published.

## Collection, samples and protocol

Sport/domain; supported tasks/modalities; sample unit and label definitions/order.
Original collection counts versus exact OSL release counts:
train/valid/test sample IDs/membership, events, physical media, shared intervals.
Give original and derivative split policies, exclusions and known leakage.
Mark unavailable counts unreported and describe how reported counts were obtained.
Specify evaluator, units, tolerance convention, class aggregation and challenge scope.

## Representation and alterations

Container/codec, sample schema, native resolution/FPS and model working size.
Native frame indexing, timestamps/units, source offsets, sampling stride and VFR.
Tracking coordinate units, identities, missing-value conventions and alignment.
Describe re-encoding, normalization, padding, trimming, replacements and omitted data.

## Availability and retrieval

Hugging Face repository and immutable commit per view, access gate/license/rights,
metadata/shard/media layout, snapshot/extraction storage and verification scope.
Show only a supported public OSL function call using pinned revisions and returned
json_path/output_dir. Document raw, legacy, incomplete and private limitations.

## Protocol-specific results

Method + paper/table + dataset version/split + modality/transform + model variant
+ seeds/aggregation + metric/unit/tolerance + paper score + measured OSL score
+ HF weights/config at the same commit + GitHub log/metrics/evidence.
Separate artifact-card reports from independently measured runs.
Mark absent results/artifacts explicitly; link method experiment lists.
```

Verify examples against public signatures and the pinned file tree without
fetching large media during documentation checks. Store metadata hashes/counts
with their source commit. A branch name or repo rename alone is not dataset identity.
Put all machine paths, allocation commands, job-script references and operational
status in the [Ibex guide](../reproducibility/ibex/index.md).
