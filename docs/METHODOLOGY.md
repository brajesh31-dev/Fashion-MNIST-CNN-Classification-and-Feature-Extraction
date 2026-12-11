# Experimental methodology

The baseline uses the original task and layer dimensions: 32-filter convolution, pooling, 64-filter convolution, pooling, 64-filter convolution, flatten, 64-unit dense layer and ten-class softmax. The expected parameter count is 93,322. The new implementation uses an explicit input layer and sparse categorical cross-entropy with Adam.

## Controlled experiment

Train both variants using the same seed, split, initialization, batch size, epoch budget and checkpoint selection criterion:

```bash
python -m src.train --epochs 10 --seed 42 --output runs/single
python -m src.train --epochs 10 --seed 42 --double-normalize --output runs/double
```

The only intended difference is input scaling: raw pixels divided by 255 once, versus a second division for the negative control. Compare validation histories before consulting the official test set. Each run selects the checkpoint with minimum validation loss. Deterministic operations are requested; exact equivalence across hardware and TensorFlow builds is not guaranteed.

After model selection, evaluate the standard normalization checkpoint:
```bash
python -m src.evaluate runs/single
```

The evaluation records accuracy, per-class precision/recall/F1 and confusion matrix with fixed label order. Do not optimize against the test results or treat softmax scores as calibrated uncertainty. Saved outputs in the original notebook used the test partition as validation; they are historical observations, not independently reproduced held-out results.

The repository smoke tests use synthetic arrays and do not train on the real dataset. No accuracy claim is made until a full run is recorded.
