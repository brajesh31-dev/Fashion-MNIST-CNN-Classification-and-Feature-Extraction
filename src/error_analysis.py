"""Generate held-out error summaries and local diagnostic plots."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from src.preprocessing import CLASS_NAMES, normalize_images
from src.explain import gradcam

def summarize_errors(labels, scores, limit=12):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if scores.shape != (len(labels),10) or labels.ndim != 1:
        raise ValueError("Invalid score or label shape")
    if not np.issubdtype(labels.dtype,np.integer) or np.any((labels<0)|(labels>9)):
        raise ValueError("Invalid labels")
    if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)) or not np.allclose(scores.sum(axis=1),1,atol=1e-5):
        raise ValueError("Expected finite normalized class scores")
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    predicted = scores.argmax(axis=1)
    errors = np.flatnonzero(predicted != labels)
    ordered = sorted(errors.tolist(), key=lambda i:(-float(scores[i,predicted[i]]),i))
    matrix = np.zeros((10,10),dtype=int)
    np.add.at(matrix,(labels,predicted),1)
    pairs = [{"true_class":CLASS_NAMES[i],"predicted_class":CLASS_NAMES[j],"count":int(matrix[i,j])}
             for i in range(10) for j in range(10) if i!=j and matrix[i,j]]
    pairs.sort(key=lambda r:(-r["count"],r["true_class"],r["predicted_class"]))
    return {"test_count":len(labels),"error_count":len(errors),"confused_pairs":pairs,
            "examples":[{"index":i,"true_class":CLASS_NAMES[labels[i]],
                         "predicted_class":CLASS_NAMES[predicted[i]],
                         "max_softmax_score":float(scores[i,predicted[i]])} for i in ordered[:limit]]}

def analyze(run):
    run = Path(run)
    meta = json.loads((run/"metadata.json").read_text())
    if meta["normalization"] != "single":
        raise ValueError("Only the standard model is supported")
    model = tf.keras.models.load_model(run/"best.keras",safe_mode=True)
    _, (raw,labels) = fashion_mnist.load_data()
    scores = model.predict(normalize_images(raw),verbose=0)
    summary = summarize_errors(labels,scores)
    (run/"error_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # Render maps locally. These plots contain upstream dataset images and require
    # applicable dataset notices before redistribution.
    figures=run/"figures"
    figures.mkdir(exist_ok=True)
    examples=summary["examples"][:6]
    if examples:
        fig, axes = plt.subplots(len(examples),2,figsize=(6,2.8*len(examples)),squeeze=False)
        for axes_row,item in zip(axes,examples):
            image=raw[item["index"]]
            heat,selected=gradcam(model,image)
            axes_row[0].imshow(image,cmap="gray",vmin=0,vmax=255)
            axes_row[0].set_title("True: "+item["true_class"])
            axes_row[1].imshow(image,cmap="gray",vmin=0,vmax=255)
            axes_row[1].imshow(heat,cmap="magma",alpha=.5,extent=(-.5,27.5,27.5,-.5),vmin=0,vmax=1)
            axes_row[1].set_title("Grad-CAM: "+CLASS_NAMES[selected])
            for ax in axes_row: ax.axis("off")
        fig.tight_layout()
        fig.savefig(figures/"errors_gradcam.png",dpi=140)
        plt.close(fig)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    analyze(p.parse_args().run)
