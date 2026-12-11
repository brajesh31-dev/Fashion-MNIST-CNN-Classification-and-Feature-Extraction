"""Export the fixed CNN architecture to a dependency-free browser weight format."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.model import build_model
from src.preprocessing import CLASS_NAMES

def export_model(model, *, provenance):
    reference = build_model()
    if model.get_config()["layers"] != reference.get_config()["layers"]:
        # Names may differ after multiple model builds; verify computational configuration.
        def signature(m):
            return [(type(l).__name__, {k:v for k,v in l.get_config().items()
                     if k not in ("name","trainable","dtype","kernel_initializer","bias_initializer")})
                    for l in m.layers]
        if signature(model) != signature(reference):
            raise ValueError("Unexpected model architecture")
    layers = []
    for layer in model.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        if not all(np.isfinite(w).all() for w in weights):
            raise ValueError("Nonfinite model parameters")
        layers.append([{"shape": list(w.shape), "values": w.astype(np.float32).ravel().tolist()} for w in weights])
    return {"format":"fashionvision-cnn-v1", "classes":list(CLASS_NAMES),
            "normalization":"uint8_div_255", "provenance":provenance, "layers":layers}

def export_run(run, output):
    run, output = Path(run), Path(output)
    meta = json.loads((run/"metadata.json").read_text())
    if meta["normalization"] != "single" or meta["parameters"] != 93322:
        raise ValueError("Only standard normalization baseline checkpoints are supported")
    metrics = json.loads((run/"test_metrics.json").read_text())
    if metrics["test_count"] != 10000 or not 0 <= metrics["accuracy"] <= 1:
        raise ValueError("Expected recorded held-out evaluation")
    checkpoint = run/"best.keras"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if metrics.get("checkpoint_sha256") != digest:
        raise ValueError("Evaluation does not identify this checkpoint")
    model = tf.keras.models.load_model(checkpoint, safe_mode=True)
    payload = export_model(model, provenance={"kind":"trained_checkpoint",
        "checkpoint_sha256":digest,
        "metadata":meta, "test_accuracy":metrics["accuracy"], "test_count":metrics["test_count"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",",":"), allow_nan=False)
    return output

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    print(export_run(a.run, a.output))
