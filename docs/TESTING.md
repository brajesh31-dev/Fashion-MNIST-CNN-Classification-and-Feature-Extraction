# Quality verification

Run from the repository root with Python 3.11 and Node.js 22:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m compileall -q src tests
node --check website/cnn.js
node --check website/app.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python tests/browser_check.py
```

The Python tests cover shape and label validation, deterministic stratification, normalization control, CNN parameter count, activation sizes, training and serialization smoke tests, comparison metadata and Keras/JavaScript numerical parity. Browser checks verify model rejection, image preparation, synthetic inference, class scores, architecture selection, focus and overflow in two Chromium viewports.

Use Ubuntu 24.04 for the pinned browser environment. Routine CI does not download Fashion-MNIST or train the full model. Full experiments and trained checkpoint verification are separate. Record run IDs and exact commit hashes. A passed smoke test does not establish test-set accuracy or accessibility conformance.

Before release, also review licensing, dependency findings, model provenance, Pages artifact contents and live site behavior.
