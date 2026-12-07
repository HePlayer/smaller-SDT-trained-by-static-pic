+# Repository Guidelines

## Project Structure & Module Organization

The repository keeps three standalone experiments:

- `baseline1/`: compact SDT trained from static-image pseudo-trajectories.
- `baseline2/`: raster-ink generation and its training pipeline.
- `baseline3/`: handwriting-guided SDT inference, draft registration, and auxiliary release fitting.

Each baseline has a `src/handwrittenstyletransfer/` package, its own `train.py` and `infer.py`, YAML configuration, README, algorithm walkthrough, and curated demo outputs. Keep datasets under an external or ignored `data/` directory; write runs and checkpoints under ignored `runs/` or `outputs/` directories. Do not commit private handwriting references, dataset files, credentials, or local run outputs.

## Build, Test, and Development Commands

Use Python 3.10+ and install the requirements for the baseline being used:

```powershell
python -m pip install -r baseline1/requirements.txt
python baseline1/train.py --inspect
python baseline1/infer.py --reference path/to/reference.jpg --text "汉字" --structure-dir path/to/StructDataset --output runs/demo
```

Baseline2 and Baseline3 provide separate commands in their READMEs. Set dataset roots in the relevant YAML or pass the documented CLI option. No repository-wide test suite is currently defined; do not assume one baseline's environment or configuration applies to the others.

## Coding Style & Naming Conventions

Use four-space indentation and PEP 8. Name Python modules, functions, and variables with `snake_case`, classes with `PascalCase`, and constants with `UPPER_SNAKE_CASE`. Keep public functions typed where practical. Document image shape, channel order, coordinate conventions, and value ranges at module boundaries. Keep each baseline independently runnable and avoid cross-baseline imports unless that dependency is deliberate and documented.

## Testing Guidelines

There is no shared automated test suite or coverage threshold. For changes to image geometry, trajectory encoding, or decoding, validate with small synthetic images and record the baseline, configuration, seed, and checkpoint used. Do not commit generated checkpoints or experiment output as test fixtures.

## Commit & Pull Request Guidelines

Use concise imperative commit subjects, for example `Clarify trajectory point-budget handling`. A pull request should explain the problem, the implementation, and how it was validated; link related issues when applicable. Include before-and-after demo images for visual changes and note the baseline and configuration. Keep private handwriting, datasets, model checkpoints, credentials, and generated run artifacts out of commits.

## Security & Configuration

Keep dataset paths portable (for example `./data` or a CLI argument) and never commit machine-specific absolute paths, access tokens, or private author names. Large datasets and checkpoints should be obtained or stored separately from the source repository.

