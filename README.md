# FashionVision AI — Fashion-MNIST CNN Classification and Feature Extraction

A reproducible Python/TensorFlow computer vision laboratory for Fashion-MNIST classification, preprocessing experiments, convolutional activations and evaluation.

Maintained by [Brajesh Kumar](https://github.com/brajesh31-dev) · [Portfolio](https://brajesh31.com/)

## Current scope
This is an independently implemented research pipeline based on the analytical goals of the supplied notebook. The original notebook is retained privately pending redistribution permission; its saved accuracy is not a result of this repository. No trained weights or published website are currently supplied.

## Setup
Use Python 3.11 and install the dependencies:
```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.train --epochs 10 --output runs/baseline
```
Training downloads Fashion-MNIST from its official distribution through Keras. Keep the original 10,000-image test set separate from validation. The default pipeline normalizes raw uint8 pixels exactly once. See the dataset and methodology guides as they are added.

## Roadmap
Controlled preprocessing comparison, feature maps, notebook, actual model export, browser inference, premium documentation, GitHub Pages and verified release.
