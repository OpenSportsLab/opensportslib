# CONTRIBUTING.md
This guide outlines the workflow and standards for developers looking to extend or maintain the OpenSportsLib library.

## AI Agent Contributions
For AI-agent driven development, follow `AGENTS.md` in the repository root.

## 1. Development Environment Setup
To begin contributing, set up a local development environment in "editable" mode so your changes are immediately reflected in the package.

#### Step 1: Clone the Repository
```bash
git clone https://github.com/OpenSportsLab/opensportslib.git 
cd opensportslib
```
#### Step 2: Create a Virtual Environment
Use Conda to manage dependencies and ensure Python 3.12 compatibility.
```bash
conda create -n osl python=3.12 pip
conda activate osl
```
#### Step 3: Install in Editable Mode
Install the base package or include optional dependencies for specific tasks like localization:
```bash
# Install core package in editable mode
pip install -e .
```

#### Step 4: Setup Environment (PyTorch, CUDA aware & Optional Dependencies)
```bash
# Install PyTorch (CPU/GPU auto-detected)
opensportslib setup

# Optional: install PyTorch Geometric support
opensportslib setup --pyg

# Optional: install for DALI support
opensportslib setup --dali

# Optional: install the X-VARS-compatible VQA dependency profile
opensportslib setup --vqa_xvars

# Optional: install the Qwen-compatible VQA dependency profile
opensportslib setup --vqa_qwen
```

## 2. Branching and Merging - Daily workflow for developers

#### Branches
*main* → stable, production-ready
*dev* → active development integration branch
*dev-<name>* → developer personal branch
*feature-<name>* → new features
*fix-<name>* → bug fixes

#### Rules
- ❌ Never push directly to `main`
- ❌ Never commit directly to `dev`
- ✅ Always create a feature branch from `dev`
- ✅ Always use Pull Requests
- ✅ PRs must target `dev`, NOT `main`

### 1. Sync Repo
Verify your current branch is `dev` and pull the latest changes before starting work.
```bash
git checkout dev
git pull origin dev
```

### 2. Create Feature Branch
Create a new branch from the `dev` source using descriptive naming conventions.
```bash
git checkout -b feature-<feature_name>
```
Naming Examples:
- *feature-model*
- *feature-new-dataset*

### 3. Work Locally
Commit your work often using the following commit style guidelines:

- *feat:* New feature
- *fix:* Bug fix
- *refactor:* Code cleanup
- *docs:* Documentation update

Example commit:
```bash
git add . 
or 
git add -u

git commit -m "feat: add model registry"
```

### 4. Push Branch (just once)
Push your feature branch to the remote repository.
```bash
git push origin feature/your-feature-name
```

### 5. Open Pull Request (PR) → dev
Raise a Pull Request (PR) to merge your branch back into the `dev` branch.

Package versions are managed by GitHub Actions. Do not change the root
`pyproject.toml` package version or the OpenSportsLib dependency pin in
`server/pyproject.toml` in a PR to `dev`; the required Version Integrity check
will reject those edits. Maintainers should follow the
[release-management guide](developer/release-management.md) for feature
release-line preparation and stable releases.

Every GitHub-linked commit author must accept the Individual CLA when prompted
by the `CLA check`. Post the exact signing phrase configured in
`.github/cla.yml`; see `.github/CLA.md` for the agreement. Run the supported
test entry point before opening the PR:

```bash
bash scripts/run_tests.sh
```

✅ PR Checklist:
- [ ] Tests Pass: All existing logic remains functional.
- [ ] Runs on GPU: Code is compatible with CUDA environments.
- [ ] Config Works: YAML configurations resolve correctly.
- [ ] Docs Updated: Relevant documentation reflects your changes.

## Research catalog contributions

Dataset additions require a [dataset card](datasets/template.md) under
`docs/datasets/<task>/<dataset>/index.md`; user-facing methods require a
[method card](methods/template.md) under `docs/methods/<method>/index.md`.
Credit original authors/papers and later annotations/conversions separately. Pin
source revisions, document exact sample/event/media counts and units, and separate
paper, artifact-card and measured reproduction scores. Keep machine-specific paths,
allocation commands and job-script references in
[Ibex reproducibility/testing](reproducibility/ibex/index.md). Update catalog
indexes, navigation and legacy links, validate portable download examples, build
docs strictly and run the repository test entrypoint before opening a PR.

Research catalogs are grouped by classification, localization/spotting and VQA.
Nest dataset cards inside their task folders. Give cross-task collections a
card per task with links between views; methods can retain one shared family
page linked from each applicable task group. Tracking inputs do not by themselves
make a classifier or event detector a trajectory-tracking method.

Reproduction procedures follow `docs/reproductions/<task>/<method>/index.md`.
Add the procedure to its task overview and navigation, link it from the method
card, and state experiment scope, recipes, metric/seed contracts and available
evidence. Shared methods can have task-specific procedures. Keep machine paths,
allocation commands and job-script references in the common Ibex section.
