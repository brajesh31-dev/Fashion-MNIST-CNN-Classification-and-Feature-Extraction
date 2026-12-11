# Training and evaluation guide

Use Python 3.11 and install requirements.txt from the project root. The official Fashion-MNIST dataset is downloaded by Keras. Record the environment, repository commit, dataset provenance, seed and run configuration. Do not publish credentials or private paths.

## Local execution

```bash
python -m src.train --epochs 10 --seed 42 --output runs/single
python -m src.train --epochs 10 --seed 42 --double-normalize --output runs/double
python -m src.compare runs/single runs/double --output runs/comparison.json
python -m src.evaluate runs/single
python -m src.visualization runs/single
python -m src.visualization runs/double
```

Use fresh run directories. The comparator checks matching metadata and selects epochs by validation loss. The standard model is predeclared for held-out evaluation; the double-normalization variant is a negative control, not a deployment candidate. Report validation and test scores separately. A seed does not guarantee identical floating-point results across environments.

## GitHub Actions

Open the Train and evaluate Fashion-MNIST workflow, choose main, select Run workflow, and enter the epoch count (1–20). The workflow runs the regression suite, trains both variants, compares validation results, evaluates the standard checkpoint and uploads the selected model and reports as a time-limited artifact. The workflow is prepared but has not yet been dispatched. A successful smoke test is not full dataset training.

Review the generated metadata, classification report, confusion matrix, validation curves and artifact provenance before any publication. Browser inference must use the same preprocessing and class ordering, with a numerical parity test against Keras. No browser model export is currently verified.
