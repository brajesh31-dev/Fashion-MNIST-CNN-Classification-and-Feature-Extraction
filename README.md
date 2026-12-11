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
Training downloads Fashion-MNIST from its official distribution through Keras. Keep the original 10,000-image test set separate from validation. The default pipeline normalizes raw uint8 pixels exactly once. See the [dataset guide](data/README.md), [methodology](docs/METHODOLOGY.md), [training guide](docs/TRAINING.md), [architecture](docs/ARCHITECTURE.md) and [model card](MODEL_CARD.md).

## Research notebook and experiments
[Open the new FashionVision research notebook](notebooks/fashionvision_research.ipynb). It includes the training-partition gallery, input scaling, baseline architecture, opt-in training, validation plots, held-out evaluation and learned activation visualization.

The [training workflow](.github/workflows/train.yml) is prepared for manual dispatch. No full training results have been generated yet. Initial CI run [48846060254](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48846060254) passed nine synthetic-input tests, before the additional comparison tests were added.

## Roadmap
Controlled preprocessing comparison, feature maps, notebook, actual model export, browser inference, premium documentation, GitHub Pages and verified release.
