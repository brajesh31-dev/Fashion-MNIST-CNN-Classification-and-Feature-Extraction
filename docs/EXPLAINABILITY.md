# Explainability and error analysis

Grad-CAM computes the gradient of a selected class logit with respect to a convolutional activation tensor. The spatially averaged gradients weight the channels, after which positive responses are normalized to the range zero to one. The default last convolution has only a 3 by 3 spatial grid. Upsampling or overlaying it on an input image does not add spatial evidence.

Run after completing the standard checkpoint and committing to the evaluation protocol:

```bash
python -m src.error_analysis runs/single
```

The error summary reports off-diagonal confusion counts and a deterministic selection of incorrect predictions ranked by maximum softmax score. These scores are not calibrated confidence. The local plot contains dataset images and Grad-CAM overlays; preserve applicable upstream notices before redistributing it. The training workflow archives the numerical summary, not the image overlay.

The analysis is descriptive, not a causal explanation or proof that a particular pixel determined the class. Do not tune hyperparameters using the held-out error examples and then claim that the same test partition is independent. Use validation errors for iterative development.

Synthetic regression tests verify map shape, boundedness and error aggregation. They do not establish explanation quality for a trained model. No trained attribution results are published yet.
