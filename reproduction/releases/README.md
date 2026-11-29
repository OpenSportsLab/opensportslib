# Completed experiment releases

[index.json](index.json) is the portable source of truth for released experiments
and the model inventory. It lists completed localization releases, historical
T-DEED FineDiving runs and existing model/component artifacts.
Pending jobs and source/data blockers remain in private campaign reports.

Each release preserves method, experiment, seed, recipe, evaluation protocol,
full-precision measured results and immutable Hugging Face artifact identities.
The `evidence` links point to sanitized recipes, structured histories and original
first-epoch values. Raw console logs, scheduler records and resumption metadata
remain in the operator archive. Public records never replace those originals.

## Generate documentation

From the source checkout, without a scheduler or credentials:

```bash
python tools/reproduction/release_catalog.py --write-docs
python tools/reproduction/validate_publication.py
```

Method tables follow each paper's studies; dataset tables show paper/measured
results, weights/configs and **Predictions (OSL JSON)**. Unavailable artifacts
remain unlinked. Historical runs and different protocols are kept distinct.

## Add completed results

The cluster publisher uses OpenSportsLib's upload tools, one model repository
per method and one revision per experiment. It validates prediction manifests,
verifies remote hashes and appends completed immutable records. Documentation
updates are staged under the operator's output directory, outside the development
checkout; review them before publishing through GitHub. Existing release values
and artifact identities cannot be silently replaced.

New recipes using existing adapters require YAML/registry changes. New semantics
require a tested task/dataset adapter. See the
[campaign extension contract](../../docs/reproducibility/ibex/queue-reference.md).
Exact first-epoch equality checks regression stability; full paper reproduction
requires the matching data and evaluation protocol and measured final scores.
