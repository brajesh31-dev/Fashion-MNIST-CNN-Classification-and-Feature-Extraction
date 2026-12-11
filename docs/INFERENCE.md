# Browser inference and model export

## Model contract
The exporter accepts a standard-normalization baseline checkpoint and its recorded held-out evaluation. It produces a JSON file containing the fixed architecture's five weighted layers, their tensor shapes, class order, normalization rule, checkpoint SHA-256 and reported experiment metadata. The JSON file is not a signed attestation.

The browser expects five kernel/bias pairs in Keras channels-last order. Convolution is valid with stride one, pooling is 2 × 2 with stride two, and the final softmax subtracts the maximum logit before exponentiation. The browser validates tensor lengths, finite values and the ten-class order.

## Local usage

```bash
python -m src.export_browser runs/single --output runs/single/browser-model.json
python -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open localhost:8000 and load the JSON and a trusted image. No trained model is bundled. Images are resized with aspect ratio preserved, padded black, converted to grayscale and optionally inverted. The resulting 784 raw pixels are normalized once. Arbitrary photos are outside the dataset distribution.

## Verification
The Node.js numerical parity test compares Keras and the JavaScript forward pass using identical initialized weights and synthetic input arrays. The browser test uses intentionally synthetic weights to verify control behavior. These tests are not a measure of trained model accuracy. Verify actual trained-artifact parity before publishing a model. The browser cannot independently authenticate reported provenance or test accuracy.

Model files must be obtained through a trusted channel; do not load arbitrary checkpoints. See SECURITY.md.
