# FashionVision browser laboratory

Run from the repository root:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:8000. The category and architecture explorers work without a model. To use the classifier, complete the standard CNN training and held-out evaluation, then export:

```bash
python -m src.export_browser runs/single --output runs/single/browser-model.json
```

Load that JSON file and an image using the two file controls. The browser resizes with aspect-ratio preservation, black padding and grayscale conversion to 28 by 28. Invert manually where appropriate. The fixed CNN normalizes once and computes actual forward inference with the supplied weights. No model or image is uploaded to a server. No trained weights are bundled.

The JSON format checks dimensions, finite values, class order, normalization and required self-reported provenance. This is not cryptographic authentication of the model's training history. Use artifacts from a trusted recorded experiment. Softmax scores are not calibrated certainty and arbitrary photos may be out of distribution. Browser and Keras parity testing uses synthetic inputs and initialized weights, not a full trained model; trained-artifact verification remains required.

The public website is a static research interface with no inference service, database or API key. GitHub Pages deployment is pending.
