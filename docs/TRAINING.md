# Training and evaluation guide

This guide covers the reproducible comparison between one normalization pass and the intentionally double-normalized control. It is separate from the public browser demo: training creates a new local result, while the deployed laboratory uses an already-reviewed checkpoint export. Neither route requires modifying the published release.

## Prepare a clean run

Use Python 3.11, a fresh virtual environment, and the `requirements.txt` from the commit being tested. Install it from the repository root. Keras downloads Fashion-MNIST through its dataset loader; see the [dataset card](../DATASET_CARD.md) for provenance, licensing and limitations. Do not substitute data from a user upload for the official held-out set.

Record the git commit, Python and TensorFlow versions, device type, seed, epoch budget, batch size, normalization strategy and output directory. Keep the runs in different directories and avoid reusing a directory with an existing checkpoint. Device kernels and numeric libraries can differ even with the same seed and deterministic operations requested.

## Train, compare and evaluate

```bash
python -m src.train --epochs 10 --seed 42 --output runs/single
python -m src.train --epochs 10 --seed 42 --double-normalize --output runs/double
python -m src.compare runs/single runs/double --output runs/comparison.json
python -m src.evaluate runs/single
python -m src.visualization runs/single
python -m src.visualization runs/double
```

```mermaid
flowchart LR
  Train["Official train split"] --> Split["54,000 train / 6,000 validation"]
  Split --> Single["One normalization pass"]
  Split --> Double["Double-normalized control"]
  Single --> Compare["Compare validation histories"]
  Double --> Compare
  Compare --> Selected["Predeclared standard checkpoint"]
  Test["Official 10,000 held-out examples"] --> Eval["Independent evaluation"]
  Selected --> Eval
  Selected --> Export["Export and verify browser parity"]
```

The comparator checks matching run metadata and selects by minimum validation loss. Use the control to assess the effect of scaling on validation; it is not a second independent test result. The standard checkpoint is the only variant evaluated on the held-out set in the documented experiment. Read per-class recall, macro F1 and the confusion matrix alongside accuracy; don't tune on the official test examples and then call that partition independent.

| File | What to look for |
| --- | --- |
| `runs/comparison.json` | Both variants, their validation histories and selected epochs. |
| `runs/single/metadata.json` and `history.json` | Seed, split, runtime and recorded training values. |
| `runs/single/test_metrics.json` | Held-out test count, fixed class labels and independent standard-model scores. |
| `runs/single/best.keras` | Checkpoint selected by validation loss; verify its hash before comparing artifacts. |
| `runs/single/browser_parity.json` | Checkpoint/export numerical agreement on deterministic synthetic inputs; not a second accuracy test. |

## Export only after verifying the checkpoint

```bash
python -m src.error_analysis runs/single
python -m src.export_browser runs/single --output runs/single/browser-model.json
python -m src.verify_export runs/single
```

Review [explainability](EXPLAINABILITY.md) before interpreting Grad-CAM. Error overlays can contain dataset images; they are local diagnostic outputs, not automatically cleared release media. Preserve the upstream notice where it applies. A parity failure should block using the export even if the Keras evaluation succeeded: check that the export came from the standard checkpoint, class order and preprocessing match, and trusted inputs have the expected shape.

## GitHub Actions and reference evidence

The [training workflow](../.github/workflows/train.yml) accepts 1–20 epochs on manual dispatch and also runs when the committed experiment request changes. Ordinary Markdown edits do not start full training. Workflow artifacts are time-limited, so record the run ID and hashes, and use the permanent archive linked from [verified experiment results](EXPERIMENT-RESULTS.md) to inspect the reviewed candidate. A successful smoke test is not a substitute for full training or independent evaluation.

The [verified experiment](EXPERIMENT-RESULTS.md) measured 89.91% held-out accuracy for the standard model, and browser parity passed for its trained export. Those results belong to that recorded checkpoint, not to every new build or to arbitrary photographs.
