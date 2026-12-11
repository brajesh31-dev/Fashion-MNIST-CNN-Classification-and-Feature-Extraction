"""Compare validation histories without touching the held-out test set."""
import argparse
import json
from pathlib import Path

def compare(single, double):
    records = []
    for path, expected in [(single, "single"), (double, "double_control")]:
        path = Path(path)
        meta = json.loads((path / "metadata.json").read_text())
        history = json.loads((path / "history.json").read_text())
        if meta["normalization"] != expected:
            raise ValueError("Run normalization does not match comparison role")
        losses = history["val_loss"]
        acc = history["val_accuracy"]
        if not losses or len(losses) != len(acc) or len(losses) != meta["epochs"]:
            raise ValueError("Invalid validation history")
        best = min(range(len(losses)), key=losses.__getitem__)
        records.append({"metadata": meta, "selected_epoch": best+1,
                        "selected_val_loss": losses[best],
                        "selected_val_accuracy": acc[best],
                        "peak_val_accuracy": max(acc)})
    for key in ["seed","epochs","batch_size","training_count","validation_count","tensorflow","parameters","selection"]:
        if records[0]["metadata"][key] != records[1]["metadata"][key]:
            raise ValueError(f"Uncontrolled difference: {key}")
    return {"single": records[0], "double_control": records[1],
            "selection_metric": "validation loss", "test_data_used": False}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("single")
    p.add_argument("double")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    Path(a.output).write_text(json.dumps(compare(a.single, a.double), indent=2), encoding="utf-8")
