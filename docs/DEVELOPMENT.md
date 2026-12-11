# Development

Use Python 3.11 and Node.js 22. Create an isolated virtual environment, install requirements.txt and run the suite with python -m pytest -q. The optional package metadata supports local installation via python -m pip install -e .; package build verification remains separate.

Keep changes small and preserve class ordering, raw pixel contracts and validation/test independence. Use synthetic data for ordinary regression tests. The explicit experiment request under .github/experiments/full-training.json triggers expensive real training only when that file changes on main. Routine changes do not retrain the dataset.

For frontend work, serve website/ from a local HTTP server. Validate JavaScript syntax, numerical parity and Chromium behavior. Avoid remote runtime dependencies and never invent metrics. Generated run files and private original material remain outside version control.

Before merging, inspect the actual commit checks and dependency compatibility. Update model documentation whenever evaluation conditions change.
