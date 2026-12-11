"""Evaluate a selected single-normalization checkpoint on held-out test data."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.dataset import load_test
from src.preprocessing import CLASS_NAMES

def evaluate(run):
    run = Path(run)
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if metadata["normalization"] != "single":
        raise ValueError("Select the standard normalization model before held-out evaluation")
    model = tf.keras.models.load_model(run / "best.keras", safe_mode=True)
    x_test, y_test = load_test()
    scores = model.predict(x_test, verbose=0)
    predicted = np.argmax(scores, axis=1)
    result = {"checkpoint_sha256": hashlib.sha256((run / "best.keras").read_bytes()).hexdigest(), "test_count": len(y_test), "accuracy": float(accuracy_score(y_test, predicted)),
              "classification_report": classification_report(y_test, predicted, labels=list(range(10)),
                   target_names=list(CLASS_NAMES), output_dict=True, zero_division=0),
              "confusion_matrix": confusion_matrix(y_test, predicted, labels=list(range(10))).tolist()}
    (run / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    print(json.dumps(evaluate(parser.parse_args().run), indent=2))
