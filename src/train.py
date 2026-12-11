"""Train an experiment without consulting the official test set."""
import argparse
import json
from pathlib import Path
import tensorflow as tf
from src.dataset import load_training
from src.model import build_model

def train(output, *, epochs=10, seed=42, double_normalize=False):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    x_train, x_val, y_train, y_val = load_training(seed=seed, double_normalize=double_normalize)
    model = build_model(seed=seed)
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=epochs, batch_size=128, shuffle=True,
                        callbacks=[tf.keras.callbacks.ModelCheckpoint(
                            str(output / "best.keras"), monitor="val_loss", save_best_only=True)])
    metadata = {"seed": seed, "epochs": epochs, "batch_size": 128,
                "training_count": len(x_train), "validation_count": len(x_val),
                "normalization": "double_control" if double_normalize else "single",
                "tensorflow": tf.__version__, "parameters": model.count_params(),
                "selection": "minimum validation loss"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    return metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--double-normalize", action="store_true")
    args = parser.parse_args()
    train(args.output, epochs=args.epochs, seed=args.seed, double_normalize=args.double_normalize)
