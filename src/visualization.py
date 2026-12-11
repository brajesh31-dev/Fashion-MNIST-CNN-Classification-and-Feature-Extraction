"""Save actual run plots and convolutional feature maps locally."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from src.preprocessing import CLASS_NAMES

def plot_history(history, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        for key, label in [(metric, "Training"), ("val_"+metric, "Validation")]:
            values = history[key]
            ax.plot(range(1,len(values)+1), values, label=label)
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)

def plot_confusion(matrix, output):
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(np.asarray(matrix), annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(xlabel="Predicted class", ylabel="True class", title="Held-out confusion matrix")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)

def plot_feature_maps(activations, output_dir, *, max_channels=16):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for layer, values in activations.items():
        values = np.asarray(values)
        count = min(max_channels, values.shape[-1])
        fig, axes = plt.subplots((count+3)//4,4,figsize=(9,2.2*((count+3)//4)),squeeze=False)
        for i, ax in enumerate(axes.flat):
            ax.axis("off")
            if i < count:
                ax.imshow(values[0,:,:,i], cmap="magma")
                ax.set_title(f"Channel {i+1}")
        fig.suptitle(layer + " activations (individual color scales)")
        fig.tight_layout()
        fig.savefig(output_dir / (layer+".png"), dpi=140)
        plt.close(fig)

def generate(run):
    run = Path(run)
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    plot_history(json.loads((run/"history.json").read_text()), figures/"training.png")
    metrics = run/"test_metrics.json"
    if metrics.exists():
        plot_confusion(json.loads(metrics.read_text())["confusion_matrix"], figures/"confusion.png")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    generate(p.parse_args().run)
