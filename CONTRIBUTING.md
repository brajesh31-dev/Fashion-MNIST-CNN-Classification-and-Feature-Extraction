# Contributing

Keep changes focused and preserve the original Fashion-MNIST task, class order, model input contract and independent test partition. Run the regression suite before submitting changes. Update the methodology and model card when changing training assumptions. Compare models using validation data; do not tune against official test outcomes.

Use synthetic fixtures for routine CI. Never present synthetic inference or untrained network output as trained-model evidence. Attach measured results and the experiment configuration for performance claims. Preserve external license notices and do not commit private notebook content, data or checkpoints without clearance.

For browser changes, run the Chromium regression checks, verify keyboard navigation and narrow viewport behavior, and test numerical parity with the Python implementation. See docs/TRAINING.md and website/README.md.
