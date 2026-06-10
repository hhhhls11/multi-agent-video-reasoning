# Contributing

Thanks for considering a contribution. This repository is a research-oriented codebase, so clarity and reproducibility matter more than adding features quickly.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,video]"
```

## Before submitting changes

Run the lightweight checks:

```bash
make compile
make quality
```

Please avoid committing datasets, checkpoints, generated outputs, logs, or local cluster paths. Use environment variables in shell scripts for machine-specific paths.

## Pull request expectations

- Explain the motivation and the affected module.
- Include the command you used for verification.
- Keep algorithm changes separate from formatting-only changes when possible.
