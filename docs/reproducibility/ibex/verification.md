# Verification

Run the supported test entrypoint in a CPU allocation:

```bash
bash scripts/run_tests.sh
```

The fast profile uses offline fixtures. Configure the dependency profile described
in [developer testing](../../developer/testing.md); release checks opt in to real
Hub assets, credentials and GPU requirements. Missing required release prerequisites
are failures once release mode is enabled.

Verify the documentation separately:

```bash
mkdocs build --strict
python tools/reproduction/validate_publication.py
```

A useful reproduction record includes the recipe, seed, source/data/initialization
identities, software versions, GPU model, full-precision history and explicit
protocol. Retain raw execution records privately. Public evidence excludes actual
scheduler IDs, personal storage paths, accounts, hostnames and credentials.

First-epoch equality checks regressions; it does not establish identical later
training or exact paper reproduction. Full benchmark claims require matching data,
preprocessing, validation selection, metric units/postprocessing and seed aggregation.
