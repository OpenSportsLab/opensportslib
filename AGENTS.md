# AGENTS.md

This document is the operational playbook for AI coding agents contributing to OpenSportsLib.

## Purpose and Audience

- Audience: AI coding agents (autonomous or semi-autonomous) working in this repository.
- Goal: provide concrete, executable contribution rules for safe and consistent development.

## Library Mission

OpenSportsLib exists to centralize development for AI in sports.

- The library must support multiple modalities (video, tracking, graphs, language, multimodal combinations).
- The library must support multiple tasks through a unified framework.
- Every task must be clearly defined and configured with YAML.

Current task coverage is focused on:

- classification
- localization

Long-term task roadmap includes (non-exhaustive):

- retrieval
- description and dense description
- VQA
- representation learning
- player detection
- tracking
- identification and re-identification
- game state reconstruction
- field localization
- active learning tooling
- test-time adaptation tooling

## Task and Module Architecture Rules

- Each task must be developed as an independent task module/wrapper with its own clear interfaces.
- Task-specific logic should stay in the task module.
- Shared logic should be extracted only when it is truly reused across tasks.
- If a component is shared, implement it as a cross-task module with neutral naming and no hidden coupling to one task.
- Keep the task boundary explicit: task APIs orchestrate, shared modules provide reusable building blocks.

## Source-of-Truth Hierarchy

- `AGENTS.md` defines agent execution workflow and contribution guardrails.
- `CONTRIBUTING.md` and `DEVELOPERS.md` remain the broader policy and architecture references.
- If content overlaps:
  - use `AGENTS.md` for day-to-day agent actions,
  - use `CONTRIBUTING.md` and `DEVELOPERS.md` for additional project context and rationale.

## Environment Bootstrap

Use these commands to set up a working environment:

```bash
git clone https://github.com/OpenSportsLab/opensportslib.git
cd opensportslib

conda create -n osl python=3.12 pip
conda activate osl

pip install -e .

# Install PyTorch (CPU/GPU auto-detected)
opensportslib setup

# Optional dependencies
opensportslib setup --pyg
opensportslib setup --dali
```

## Required Contribution Workflow

1. Start from `dev`:

```bash
git checkout dev
git pull origin dev
```

2. Create a feature/fix branch from `dev`.
3. Open PRs targeting `dev` (not `main`).
4. Every GitHub-linked commit author in a PR must accept the individual CLA
   when prompted by the required `CLA check`; see [CONTRIBUTING.md](CONTRIBUTING.md).
5. Use commit message prefixes:
   - `feat:` new feature
   - `fix:` bug fix
   - `refactor:` internal cleanup/refactor
   - `docs:` documentation updates

## Code Change Rules

- Preserve public APIs by default.
- If a breaking API change is unavoidable:
  - include an explicit `BREAKING CHANGE` note in the PR/commit description,
  - update all affected docs and tests in the same change.
- Maintain task-wrapper consistency:
  - shared contract in `BaseTaskModel`,
  - task-specific behavior in task wrappers (`ClassificationModel`, `LocalizationModel`, etc.).
- Keep prediction saving explicit via `save_predictions(...)`; avoid hidden disk-write side effects in `infer()`.

## Testing Contract (Mandatory)

Before opening a PR, run the single test entry point:

```bash
bash scripts/run_tests.sh
```

When APIs/signatures/behavior change, update the relevant tests, including:

- smoke tests,
- API contract tests,
- integration subset tests.

## Documentation Contract

When API behavior changes, update the relevant docs in the same PR:

- `README.md`
- `opensportslib/apis/README.md`
- `docs/tni/tni.md` and/or `docs/tni/config-guide.md` (when applicable)

## Model, Prediction and Dataset Publication

Apply these rules to future algorithms and datasets:

- Use one Hugging Face model repository per method and one version per experiment. Follow the campaign's seed selection; the current reproduction campaign uses one seed per experiment.
- Publish weights, the matching config and available saved predictions using OpenSportsLib's upload tools. Give each experiment version a README explaining its recipe, data, ablations, evaluation protocol and artifacts.
- Export predictions in the task's OSL JSON manifest format. Filenames must identify the algorithm/pooling variant, dataset/input representation, experiment or ablation, seed, split and postprocessor when applicable.
- Preserve original prediction values, time axes and provenance. Validate the manifest against its run identity and verify remote hashes. Link immutable upload commits while preserving existing artifacts and access settings.
- Keep result tables synchronized between repository dataset documentation and Hugging Face dataset READMEs. Include paper references, reported and measured performance, weights/config links and a **Predictions (OSL JSON)** column. Dataset tables do not need an **Evidence / status** column; retain training evidence and first-epoch baselines on model cards and in the evidence index.
- Organize method and ablation tables according to the paper's studies. Cite the paper and relevant tables. Keep README tables visible; do not use `<details>` or `<summary>`.
- Document dataset sources, data details, Hugging Face repositories and pinned revisions. Keep input representations, evaluation protocols and historical runs distinct; leave unavailable artifacts unlinked.
- Preserve historical training logs and verification baselines. Report reproduction gaps only for matching protocols; first-epoch equality alone does not prove identical full training or paper reproduction.
- Before reusing queued reporting jobs, check their frozen generators against the current reporting format. Replace stale pending publishers, retain a reporting snapshot, and preserve existing result and artifact identities when adding new runs.
- Extend the existing configuration, adapters and publication workflow so future completed runs publish predictions and refresh dataset links automatically.

See [Ibex training and publication](docs/reproducibility/ibex/training.md#dataset-result-tables) for the current implementation and naming examples.

## PR Checklist (Agent-Executable)

- [ ] Branch created from `dev`
- [ ] PR targets `dev`
- [ ] Tests pass (`bash scripts/run_tests.sh`)
- [ ] Documentation updated for behavior/API changes
- [ ] Backward compatibility reviewed
- [ ] Commit/PR description includes API impact summary
- [ ] If breaking: explicit `BREAKING CHANGE` note + migration-facing docs/tests updates

## Related Docs

- `CONTRIBUTING.md`
- `DEVELOPERS.md`
