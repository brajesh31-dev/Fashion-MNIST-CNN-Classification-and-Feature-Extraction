<div align="center">

<img src="assets/banners/fashionvision.svg" alt="FashionVision AI — Fashion-MNIST CNN classification and feature extraction" width="100%">

# FashionVision AI

**Fashion-MNIST · Computer Vision · Deep Learning · Reproducible Research · Browser Inference**

A modular research laboratory for convolutional neural network classification, controlled image preprocessing experiments, feature extraction and local browser inference.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-CNN-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](src/model.py)
[![Jupyter](https://img.shields.io/badge/Jupyter-Research-F37626?style=for-the-badge&logo=jupyter)](notebooks/fashionvision_research.ipynb)
[![JavaScript](https://img.shields.io/badge/JavaScript-Browser%20ML-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)](website/)
[![MIT](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)](LICENSE)

[![CI](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/ci.yml)
[![Browser](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/browser.yml/badge.svg?branch=main)](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/browser.yml)
[![Security](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/workflows/security.yml)

[🖥 Live laboratory](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/) · [🚀 Quick start](#quick-start) · [Research notebook](notebooks/fashionvision_research.ipynb) · [Model card](MODEL_CARD.md) · [📊 Verified experiment](docs/EXPERIMENT-RESULTS.md) · [📚 Documentation](#documentation-center)

Maintained by **[Brajesh Kumar](https://github.com/brajesh31-dev)** · [Official portfolio](https://brajesh31.com/)

</div>

> **Development status:** The CNN, experiment pipeline, local-input browser classifier and research notebook are implemented. A full Fashion-MNIST training run is recorded in [experiment run 48850267144](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48850267144); verify its final result and artifacts before citing any metrics. The verified model is deployed on [GitHub Pages](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/). Live browser checks passed; [v0.1.0-rc.1](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/releases/tag/v0.1.0-rc.1) is publicly available as a research prerelease. The supplied original notebook is excluded pending redistribution permission.

---

## Contents

| Research foundations | Implementation | Quality and governance |
| --- | --- | --- |
| [Overview](#overview) | [Architecture](#architecture) | [Testing](#testing) |
| [Problem statement](#problem-statement) | [Technology stack](#technology-stack) | [Verification evidence](#verification-evidence) |
| [Objectives](#objectives) | [Repository structure](#repository-structure) | [Accessibility](#accessibility) |
| [Project at a glance](#project-at-a-glance) | [Quick start](#quick-start) | [Security and privacy](#security-and-privacy) |
| [Dataset](#dataset) | [Input contract](#input-contract) | [Performance](#performance) |
| [Class labels](#class-labels) | [CNN architecture](#cnn-architecture) | [Continuous integration](#continuous-integration) |
| [Feature matrix](#feature-matrix) | [Training protocol](#training-protocol) | [Deployment](#deployment) |
| [Research notebook](#research-notebook) | [Controlled experiments](#controlled-experiments) | [Documentation center](#documentation-center) |
| [Browser laboratory](#browser-laboratory) | [Evaluation](#evaluation) | [Troubleshooting](#troubleshooting) |
| [Design system](#design-system) | [Feature extraction](#feature-extraction) | [Roadmap](#roadmap) |
| [Usage boundaries](#usage-boundaries) | [Model export](#model-export) | [Release readiness](#release-readiness) |
| [Maintainer](#maintainer) | [Python API](#python-api) | [License](#license) |

---

## Overview

FashionVision AI studies how convolutional neural networks represent and classify small grayscale images of apparel. The project combines a reusable TensorFlow/Keras pipeline with a notebook and a static browser interface. Its emphasis is on reproducibility, clear preprocessing contracts, controlled validation comparisons and accurate reporting of what has actually been measured.

The baseline preserves the layer sizes and ten-category classification task of the supplied original project. Newly developed modules separate dataset handling, model construction, training, evaluation, visualization and export. The original notebook is not republished or relicensed; its historical metrics are not presented as results of the new implementation.

The browser laboratory implements a fixed CNN forward pass directly in JavaScript. It accepts an exported weight artifact and local image input. Without a compatible artifact it deliberately displays no prediction. This makes the educational interface usable before a trained model is available without inventing confidence scores.

## Problem statement

Small changes in preprocessing can materially affect an image classification experiment. Repeated normalization reduces the input signal and can change optimization behavior. Using the official test set as validation can compromise its independence when model selection is performed repeatedly. A single headline accuracy also conceals variation across garment categories.

The research pipeline addresses these issues by enforcing an explicit raw-pixel input contract, reserving a stratified validation partition from the training data, defining a deliberately double-normalized negative control, selecting checkpoints by validation loss and retaining an independent test set for evaluation of the predeclared standard model.

## Objectives

| Objective | Implementation |
| --- | --- |
| Preserve the original classification task | Ten Fashion-MNIST classes and the original CNN layer dimensions |
| Prevent accidental duplicate scaling | Raw uint8 input validation and one-time normalization |
| Improve experimental controls | Matching split, seed, batch size, initialization and epoch budget |
| Separate validation from testing | Stratified 54,000/6,000 split and untouched official 10,000-image test partition during training |
| Support reproducible evaluation | Checkpoint metadata, loss/accuracy histories and fixed-order confusion matrix |
| Analyze intermediate representations | Convolutional activation extraction and plotting |
| Enable local inference | Browser-compatible JSON weights and dependency-free JavaScript CNN |
| Verify engineering behavior | Python tests, Keras/JavaScript numerical parity and Chromium regression |
| Publish a static laboratory | Verified GitHub Pages deployment with the reviewed browser export |

## Project at a glance

| Dimension | Value |
| --- | --- |
| Official dataset size | 70,000 grayscale images |
| Image shape | 28 × 28 × 1 |
| Class count | 10 |
| Baseline trainable parameters | 93,322 |
| Convolutional stages | 3 |
| Max-pooling stages | 2 |
| Dense stages | 2 |
| Default training configuration | Adam, 10 epochs, batch size 128, seed 42 |
| Checkpoint selection | Minimum validation loss |
| Python target | 3.11 |
| Model artifact | Keras checkpoint; JSON browser export |
| Website | HTML, CSS and vanilla JavaScript |
| Hosting | GitHub Pages: reviewed static laboratory |
| License | MIT for newly developed repository software |

The model parameter count is verified by the synthetic regression suite. The official dataset dimensions are documented upstream. Neither fact represents a newly measured classification score.

## Dataset

Fashion-MNIST is distributed by [Zalando Research](https://github.com/zalandoresearch/fashion-mnist). It contains labeled grayscale apparel images, and Keras provides a convenient dataset loader. The upstream repository specifies MIT licensing. Its notice must be retained when redistributing upstream material; the local software license does not replace it.

| Partition | Images | Purpose |
| --- | ---: | --- |
| Official training | 60,000 | Source for training and validation |
| Derived training | 54,000 | Fit model weights |
| Derived validation | 6,000 | Compare histories and select checkpoints |
| Official test | 10,000 | Independent evaluation of the predeclared standard model |

The derived training and validation rows together equal the official training partition, not an additional 60,000 images. The official test partition is not supplied to model.fit. The split is stratified with a configurable seed and validation fraction; the default fraction is 0.1.

```mermaid
flowchart TD
 A[Fashion-MNIST 70000] --> B[Official training 60000]
 A --> C[Official test 10000]
 B --> D[Stratified training 54000]
 B --> E[Validation 6000]
 D --> F[Fit CNN]
 E --> G[Select checkpoint by validation loss]
 F --> G
 G --> H[Predeclared standard checkpoint]
 C --> I[Independent test evaluation]
 H --> I
```

No dataset binaries are bundled. Routine CI uses synthetic inputs instead of downloading the dataset. See [dataset instructions](data/README.md).

## Class labels

Class order is a contract shared by the data loader, model, evaluation report and browser engine.

| ID | Category | ID | Category |
| ---: | --- | ---: | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

Changing the order without retraining and updating evaluation and inference code would invalidate class interpretation. The browser model validator rejects artifacts with incompatible class order.

## Feature matrix

| Capability | Python | Browser |
| --- | :---: | :---: |
| Data loading from Fashion-MNIST | Yes | No |
| Input normalization | Yes | Yes |
| Controlled training experiments | Yes | No |
| Checkpoint selection | Yes | No |
| Classification | With trained checkpoint | With compatible supplied JSON |
| Class distribution gallery | Notebook | Label cards only |
| Accuracy and loss curves | Yes, from run history | Local history table |
| Confusion matrix and per-class metrics | Yes, after evaluation | Local confusion matrix and reported accuracy |
| Convolutional activation plotting | Yes | Interactive channel explorer |
| Architecture inspection | Model summary | Interactive layer explorer |
| Grad-CAM | Implemented locally | Interactive class-specific 3 × 3 map |
| Image resizing and grayscale inversion | Not part of dataset loader | Yes |

The source checkout runs the interface without bundled weights. The [reviewed Pages deployment](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/) includes the verified export from the [recorded experiment](docs/EXPERIMENT-RESULTS.md).

## Research notebook

[Open the FashionVision research notebook](notebooks/fashionvision_research.ipynb).

The independently developed notebook explores the training partition, shows sample images by class, inspects normalization and the CNN architecture, and provides opt-in training and held-out evaluation. When completed local experiment histories are available, it plots actual validation results. Learned activations are visualized only after a checkpoint exists.

| Section | Research activity |
| --- | --- |
| Dataset gallery | One training example per label and class counts |
| Preprocessing | Compare standard and deliberately repeated normalization |
| Architecture | Display Keras model summary |
| Training | Run both variants using fresh local directories |
| Validation curves | Read actual recorded histories |
| Test evaluation | Explicit opt-in evaluation of standard checkpoint |
| Feature maps | Inspect learned convolutional activations |
| Interpretation | Discuss limitations and separate historical from reproduced results |

All seven notebook code cells executed successfully against Fashion-MNIST and the reviewed checkpoint, generating five plots in [run 48853230705](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48853230705). Training and test evaluation are disabled by default to avoid accidental expensive runs or repeated test-set consultation.

## Browser laboratory

[Website source](website/index.html) · [Usage guide](website/README.md) · [Inference documentation](docs/INFERENCE.md)

FashionVision is a buildless web interface that exposes local model and image loading, a grayscale canvas preview, the ten category labels and an interactive layer explorer. The model and image are processed by local JavaScript; no inference API is required.

### Workspace guide

| Section | Interaction |
| --- | --- |
| Classifier | Select an exported JSON and a PNG, JPEG or WebP image |
| Preprocessing | Preview the 28 × 28 grayscale image; optionally invert |
| Model validation | Check architecture format, class order, tensor shapes and metadata |
| Prediction | Run the actual forward pass after both inputs are accepted |
| Scores | Read the ten sorted softmax values and highest-scoring class |
| Dataset | Inspect label names and partition counts |
| Architecture | Select a layer to view its output shape and operation |
| Research | Load local history and evaluation JSON files; inspect reported metrics |
| Features | Compute convolutional channel maps and class-specific Grad-CAM from the supplied weights |

The source checkout does not bundle the checkpoint. The live deployment provides the exact verified experiment model with SHA-256 checking; local file upload remains supported. Artifact provenance is self-reported and must be checked independently. An arbitrary photograph is not equivalent to a Fashion-MNIST test image.

## Design system

| Element | Design decision |
| --- | --- |
| Visual identity | FashionVision AI |
| Primary background | Deep charcoal violet |
| Accent | Lavender and aqua |
| Header | Compact brand and section navigation |
| Hero | Large responsive typography |
| Research cards | Clear borders and consistent spacing |
| Preview | Pixelated grayscale canvas |
| Interaction | Native controls, labeled inputs and explicit status |
| Branding | [Repository-local SVG banner](assets/banners/fashionvision.svg) |

The banner is an architecture schematic, not a prediction, dataset sample or captured screenshot. The browser workflow now captures actual desktop and mobile screenshots as run artifacts; repository-local PNG publication remains separate.

## Usage boundaries

The project is intended for educational research and Fashion-MNIST-like inputs. It is not a production fashion catalog classifier, fashion recommendation service, person recognition model or calibrated uncertainty estimator. Do not use it to infer attributes of people. Accuracy, latency and robustness claims require measured evidence from an identified model and evaluation dataset.

---

## Architecture

```mermaid
flowchart LR
 A[Official dataset] --> B[Dataset split and preprocessing]
 B --> C[Standard CNN]
 B --> D[Normalization control]
 C --> E[Validation histories]
 D --> E
 E --> F[Controlled comparison]
 C --> G[Selected checkpoint]
 G --> H[Independent test evaluation]
 H --> I[Metrics and confusion matrix]
 G --> J[Activation extraction]
 G --> K[JSON export]
 H --> K
 K --> L[Local browser CNN]
 M[User-selected image] --> L
 L --> N[Class scores]
```

| Layer | Responsibility | Source |
| --- | --- | --- |
| Preprocessing | Validate raw pixels and labels | src/preprocessing.py |
| Dataset | Stratified split and official test loader | src/dataset.py |
| Model | Fixed Keras baseline | src/model.py |
| Training | Checkpoints and history | src/train.py |
| Comparison | Validate experiment controls | src/compare.py |
| Evaluation | Independent classification metrics | src/evaluate.py |
| Feature analysis | Convolutional activations | src/feature_extraction.py |
| Visualization | Run plots and feature maps | src/visualization.py |
| Export | Fixed weight format and metadata | src/export_browser.py |
| Inference | Dependency-free JavaScript forward pass | website/cnn.js |
| Interface | Local file handling and user interaction | website/app.js |

See [architecture guide](docs/ARCHITECTURE.md).

## Technology stack

| Technology | Role |
| --- | --- |
| Python | Research orchestration and utilities |
| TensorFlow / Keras | Neural network implementation and training |
| NumPy | Array preparation and numerical operations |
| scikit-learn | Stratified splitting and evaluation metrics |
| Matplotlib / Seaborn | Training, confusion and activation visualization |
| Jupyter | Interactive research environment |
| HTML5 / CSS3 | Semantic responsive static interface |
| JavaScript / Node.js | Browser forward pass and parity verification |
| Pytest | Regression and model smoke tests |
| Playwright / Chromium | Desktop and mobile verification |
| pip-audit | Known dependency vulnerability auditing |
| GitHub Actions | Automated checks and manual training |
| GitHub Pages | Hosts the verified static browser laboratory |

## Repository structure

```text
.
├── .github/
│   ├── workflows/
│   │   ├── ci.yml
│   │   ├── browser.yml
│   │   ├── security.yml
│   │   └── train.yml
│   ├── ISSUE_TEMPLATE/
│   ├── dependabot.yml
│   └── PULL_REQUEST_TEMPLATE.md
├── assets/banners/fashionvision.svg
├── data/README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── INFERENCE.md
│   ├── LICENSING.md
│   ├── METHODOLOGY.md
│   ├── TESTING.md
│   └── TRAINING.md
├── notebooks/fashionvision_research.ipynb
├── src/
│   ├── preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── compare.py
│   ├── evaluate.py
│   ├── feature_extraction.py
│   ├── visualization.py
│   └── export_browser.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   ├── test_compare.py
│   ├── test_browser_parity.py
│   └── browser_check.py
├── website/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── cnn.js
│   └── README.md
├── ACCESSIBILITY.md
├── CHANGELOG.md
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── MODEL_CARD.md
├── README.md
├── ROADMAP.md
├── SECURITY.md
├── SUPPORT.md
└── requirements.txt
```

This tree highlights the maintained files. Local run directories, raw input and generated checkpoints are excluded from version control.

## Quick start

### Clone

```bash
git clone https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction.git
cd Fashion-MNIST-CNN-Classification-and-Feature-Extraction
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install and check

Install Python 3.11 and Node.js 22. Then run:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Node.js is required for numerical parity testing. TensorFlow installation and CPU training have significant resource requirements.

### Preview the website

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open http://127.0.0.1:8000. The architecture explorer works without weights. To classify an image, complete the training, evaluation and export steps below.

### Open Jupyter

```bash
python -m jupyter notebook notebooks/fashionvision_research.ipynb
```

## Input contract

| Field | Requirement |
| --- | --- |
| Raw image array | uint8 |
| Batch shape | N × 28 × 28 or N × 28 × 28 × 1 |
| Model input | float32, N × 28 × 28 × 1 |
| Standard range | 0 to 1 |
| Labels | Integer class IDs 0 through 9 |

For a raw pixel p:

```math
x=\frac{p}{255}
```

The negative control deliberately applies a second division:

```math
x_{control}=\frac{p}{255^2}
```

The maximum control value is 1/255, about 0.00392. The standard preprocessor rejects already-normalized float inputs. Double normalization is available only as an explicit experimental option.

## CNN architecture

| Stage | Output shape | Parameters |
| --- | --- | ---: |
| Input | 28 × 28 × 1 | 0 |
| Conv2D 32, 3 × 3, ReLU | 26 × 26 × 32 | 320 |
| Max pooling 2 × 2 | 13 × 13 × 32 | 0 |
| Conv2D 64, 3 × 3, ReLU | 11 × 11 × 64 | 18,496 |
| Max pooling 2 × 2 | 5 × 5 × 64 | 0 |
| Conv2D 64, 3 × 3, ReLU | 3 × 3 × 64 | 36,928 |
| Flatten | 576 | 0 |
| Dense 64, ReLU | 64 | 36,928 |
| Dense 10, softmax | 10 | 650 |
| **Total** | | **93,322** |

For valid convolution with kernel size k and unit stride, each spatial output dimension is input size minus k plus one. A convolution layer with input channels C and output filters F has:

```math
(k^2 C+1)F
```

trainable parameters including bias. Dense layers include one bias per output unit. Max pooling reduces the spatial dimensions without learned weights.

The final softmax transforms logits into ten nonnegative scores that sum to one. The browser subtracts the largest logit before exponentiation for numerical stability.

## Training protocol

| Setting | Default |
| --- | --- |
| Seed | 42 |
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Epoch budget | 10 |
| Batch size | 128 |
| Validation fraction | 0.1 |
| Checkpoint criterion | Minimum validation loss |
| Determinism | TensorFlow deterministic operations requested |

Training refuses to overwrite an existing run directory. Each run records history, configuration and the best checkpoint. A fixed seed helps reproducibility but does not guarantee identical results across hardware and library builds.

```bash
python -m src.train --epochs 10 --seed 42 --output runs/single
```

The official test partition does not enter model.fit.

## Controlled experiments

The normalization comparison uses the same intended architecture, seed, epoch budget, batch size and split. The explicit treatment difference is a second division by 255. The comparison module rejects mismatched recorded configuration fields.

```bash
python -m src.train --epochs 10 --seed 42 --double-normalize --output runs/double
python -m src.compare runs/single runs/double --output runs/comparison.json
```

The comparator reports selected epoch, selected validation loss, selected validation accuracy and peak validation accuracy for both runs. It does not consult the official test set. Metadata matching does not independently establish exact dataset bytes, hardware or initialization equivalence; record those for stronger experimental evidence.

## Evaluation

After committing to the standard-normalization model:

```bash
python -m src.evaluate runs/single
python -m src.visualization runs/single
python -m src.visualization runs/double
```

| Metric | Interpretation |
| --- | --- |
| Accuracy | Fraction of correctly classified test examples |
| Precision | Fraction of predicted class members that belong to that class |
| Recall | Fraction of true class members correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | True class by predicted class counts |
| Macro average | Equal class weighting |
| Weighted average | Weight by observed class support |

```math
F_1=\frac{2PR}{P+R}
```

The evaluation module fixes class order and handles undefined precision/recall cases with zero_division=0. Report the test count and checkpoint identity alongside metrics. The completed experiment recorded **89.91% test accuracy**, macro F1 **0.899402**, and best validation accuracy **91.4833%**. See [verified results](docs/EXPERIMENT-RESULTS.md) and the [permanent research archive](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/releases/tag/v0.1.0-rc.1). See [model card](MODEL_CARD.md).

## Feature extraction

Convolutional feature maps are intermediate activation arrays. The three convolutional stages produce 26 × 26 × 32, 11 × 11 × 64 and 3 × 3 × 64 responses.

```python
import tensorflow as tf
from src.feature_extraction import feature_maps
from src.visualization import plot_feature_maps

model = tf.keras.models.load_model("runs/single/best.keras", safe_mode=True)
# raw_images must contain trusted raw uint8 Fashion-MNIST-like images.
# maps = feature_maps(model, raw_images)
# plot_feature_maps(maps, "runs/single/features")
```

Activation plots show channel responses with individual color scales. They are not causal explanations or class-specific attribution maps. Grad-CAM is implemented in src/explain.py and the local error analysis CLI. The default 3 × 3 attribution map is spatially coarse. See [explainability](docs/EXPLAINABILITY.md) for the method and limits.

```bash
python -m src.error_analysis runs/single
```

The error summary reports off-diagonal class counts and high-score incorrect predictions. Do not use held-out errors to tune the model and then claim test independence.

## Model export

```bash
python -m src.export_browser runs/single --output runs/single/browser-model.json
```

The exporter requires standard normalization metadata and recorded evaluation on 10,000 test images. It checks the supported architecture and finite weights. The JSON artifact includes the class order, five kernel/bias pairs, checkpoint SHA-256, reported run metadata and recorded accuracy.

The browser validates format and metadata but cannot authenticate the underlying training process. Obtain weights from a trusted experiment and independently verify the hash and metrics. The model artifact is not a signed attestation.

```mermaid
sequenceDiagram
 participant K as Keras training
 participant E as Exporter
 participant U as User browser
 participant J as JavaScript CNN
 K->>E: Standard checkpoint and evaluation metadata
 E-->>U: Local JSON artifact
 U->>U: Validate model and prepare image
 U->>J: Raw uint8 pixels and weights
 J->>J: Normalize once and execute forward pass
 J-->>U: Ten softmax scores
```

The browser uses channels-last kernel order and supports the fixed architecture only. No TensorFlow.js dependency or server is needed. Initialized-weight parity passed. Run `python -m src.verify_export runs/single` after export to verify the actual checkpoint on deterministic synthetic inputs; this is included in the manual training workflow. The reviewed trained export passed numerical parity; see [experiment results](docs/EXPERIMENT-RESULTS.md) for the exact artifact and tolerances.

## Python API

| Function | Responsibility |
| --- | --- |
| normalize_images | Validate raw image arrays and scale pixels |
| validate_labels | Enforce class ID range and label count |
| split_training | Reproducible stratified split |
| build_model | Construct and compile baseline CNN |
| train | Fit the model and record checkpoints/history |
| compare | Compare validation histories and metadata |
| evaluate | Produce independent test metrics |
| feature_maps | Return convolutional activations |
| plot_history | Save measured learning curves |
| plot_confusion | Save confusion matrix |
| export_run | Export a compatible checkpoint with metadata |

### Synthetic input example

```python
import numpy as np
from src.preprocessing import normalize_images
from src.model import build_model

raw = np.zeros((2, 28, 28), dtype=np.uint8)
x = normalize_images(raw)
model = build_model(seed=42)
scores = model(x, training=False).numpy()
print(scores.shape)
print(scores.sum(axis=1))
```

This verifies output mechanics for an initialized network. Its scores do not demonstrate learned fashion recognition.

---

## Testing

```bash
python -m pytest -q
python -m compileall -q src tests
node --check website/cnn.js
node --check website/app.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python tests/browser_check.py
```

| Test module | Coverage |
| --- | --- |
| test_preprocessing.py | Input shape, labels, scaling and stratification |
| test_model.py | Parameters, output shape, activations, smoke training and serialization |
| test_compare.py | Metadata controls and validation-based selection |
| test_browser_parity.py | Same initialized weights and synthetic inputs in Keras and JavaScript |
| browser_check.py | File validation, synthetic inference, architecture, focus and responsive layout |

Routine CI intentionally avoids full training and dataset downloads. The manual training workflow is separate.

## Verification evidence

The historical baseline is commit [54b64c0](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/commit/54b64c0058617ffa2cfdd78f9bd34f924fadb792).

| Check | Result | Source |
| --- | --- | --- |
| Python regression suite | 12 passed, 1 warning, 7.29 seconds | [CI run 48847331353](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48847331353) |
| Keras/JavaScript parity | Passed on initialized weights | Same CI run |
| Desktop Chromium | Passed at 1280 × 800 | [Browser run 48847331531](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48847331531) |
| Mobile Chromium | Passed at 375 × 812 | Same browser run |
| Full model training | Completed successfully | [Experiment run](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48850267144) |
| Trained checkpoint parity | Passed; maximum absolute difference 4.6266e-7 | [Experiment results](docs/EXPERIMENT-RESULTS.md) |
| Dependency audit | Workflow added; verify latest result | Actions |
| Live hosting | Verified | [GitHub Pages](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/) |

A later baseline, [cc00a22](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/commit/cc00a2212065be267ede28b8db575ad392104528), passed 16 tests (2 warnings), including Grad-CAM and error summary regression, along with browser and security workflows. See [CI run 48849220956](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48849220956). The final commit requires separate verification.

The numerical tolerance used by the parity test is rtol=1e-4 and atol=1e-5. These results do not establish trained-model accuracy, scientific validity beyond the tested contracts, full accessibility compliance or production readiness. Check the workflow badges and exact commit runs for new revisions.

## Accessibility

Native labels, keyboard focus indicators, a skip link, status announcements, architecture selection states and text class scores support accessible interaction. Both desktop and mobile Chromium smoke checks passed at the historical baseline.

Manual contrast, zoom, screen-reader, alternate-browser and file-input usability checks remain necessary. The canvas preview is a visual representation with an accessible label; it is not a complete equivalent description of an arbitrary uploaded image. See [accessibility guide](ACCESSIBILITY.md).

## Security and privacy

The browser performs local inference with user-selected files. It does not require an account or send inputs to an inference server. Model files are limited to 8 MB and image files to 5 MB, with an additional decoded image dimension check. Tensor dimensions, finite numeric values and class ordering are validated.

Use trusted checkpoints. File-size limits and safe-mode loading do not establish complete security. The dependency audit reports known package vulnerabilities, and the restricted-path check detects selected disallowed tracked files. Neither is a comprehensive secret scanner. See [security policy](SECURITY.md).

## Performance

The fixed architecture contains 93,322 trainable parameters. JavaScript implements convolution, pooling and dense layers with typed arrays and stable softmax. No backend or external runtime library is required.

Actual execution speed depends on browser, CPU, image handling and artifact size. The current UI executes inference on the main thread. No latency, throughput, memory benchmark or Lighthouse score has been measured. Future optimization should preserve numerical parity and be benchmarked on representative hardware.

## Continuous integration

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| [CI](.github/workflows/ci.yml) | Push, PR, manual | Python tests, compilation and JavaScript syntax |
| [Browser verification](.github/workflows/browser.yml) | Push, PR, manual | Chromium desktop and mobile |
| [Security audit](.github/workflows/security.yml) | Push, PR, schedule, manual | Dependency and tracked-path checks |
| [Training](.github/workflows/train.yml) | Manual or versioned experiment request | Full experiments and time-limited artifact |
| [Pages](.github/workflows/pages.yml) | Confirmed manual dispatch or explicit publication request | Scoped static hosting |
| Native CodeQL default setup | GitHub-managed | Enabled according to CodeQL upload diagnostics; native alerts still require inspection |

```mermaid
flowchart TD
 A[Code changes] --> B[Regression and parity]
 A --> C[Browser smoke tests]
 A --> D[Dependency audit]
 B --> E[Review quality evidence]
 C --> E
 D --> E
 E --> F[Manual training when authorized]
 F --> G[Review model and evaluation artifacts]
 G --> H[Verify export and trained parity]
 H --> I[Publication review]
```

Dependabot proposes dependency updates. Review interpreter compatibility, full test outcomes and security findings before merging. The training workflow accepts manual dispatch or an explicit committed experiment request; [the first full run](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48850267144) was triggered through the latter.

## Deployment

[GitHub Pages](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/) is the deployed static website. It cannot execute TensorFlow training or a Python server. The interface performs browser inference locally using compatible supplied weights. Both source previews and the Pages preview retain `noindex`; the deployment does not submit or publish a sitemap.

The [publication workflow](.github/workflows/pages.yml) packages the verified checkpoint, aggregate reports and notices with the static interface. [Run 48852334028](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48852334028) passed verification, deployment and live desktop/mobile browser checks. No Render service is deployed.

## Documentation center

| Document | Topic |
| --- | --- |
| [Dataset](data/README.md) | Upstream provenance and split |
| [Architecture](docs/ARCHITECTURE.md) | CNN and research flow |
| [Methodology](docs/METHODOLOGY.md) | Controlled experiments and evaluation |
| [Training](docs/TRAINING.md) | Local commands and GitHub workflow |
| [Inference](docs/INFERENCE.md) | Export format, browser contract and limitations |
| [Testing](docs/TESTING.md) | Regression and browser evidence |
| [Explainability](docs/EXPLAINABILITY.md) | Grad-CAM and error analysis |
| [Deployment guide](docs/DEPLOYMENT.md) | Scoped Pages publication |
| [Model card](MODEL_CARD.md) | Intended use and unmeasured limitations |
| [Website](website/README.md) | Local static preview |
| [Licensing](docs/LICENSING.md) | Software and external source rights |
| [Accessibility](ACCESSIBILITY.md) | Accessible design and pending checks |
| [Security](SECURITY.md) | Model and image handling |
| [Contributing](CONTRIBUTING.md) | Engineering and research review |
| [Conduct](CODE_OF_CONDUCT.md) | Participation expectations |
| [Support](SUPPORT.md) | Reporting and troubleshooting |
| [Roadmap](ROADMAP.md) | Milestones and future scope |
| [Changelog](CHANGELOG.md) | Published candidate and changes |
| [Verified experiment results](docs/EXPERIMENT-RESULTS.md) | Actual metrics, class results and artifact hashes |
| [Dataset card](DATASET_CARD.md) | Composition, provenance and limitations |
| [Development](docs/DEVELOPMENT.md) | Environment and maintenance |
| [API reference](docs/API-REFERENCE.md) | Python and inference contracts |
| [Performance](docs/PERFORMANCE.md) | Measurement methodology |
| [Release gates](docs/RELEASE-BLOCKERS.md) | Publication requirements |
| [Repository settings](docs/REPOSITORY-SETTINGS.md) | Metadata and activation |
| [Release notes](RELEASE_NOTES.md) | Candidate scope and evidence |
| [Citation](CITATION.cff) | Software citation metadata |

## Troubleshooting

| Problem | Possible cause | Action |
| --- | --- | --- |
| TensorFlow installation fails | Unsupported interpreter or platform | Use the documented Python 3.11 target and inspect dependency resolution |
| Dataset download fails | Network or upstream access | Check official dataset availability and retry without changing test partition |
| Raw input rejected | Float pixels or wrong dimensions | Provide uint8 arrays in the documented shape |
| Run directory already exists | Overwrite protection | Use a new run path |
| Comparison rejected | Recorded configurations differ | Re-run with matching experiment controls |
| Export fails | Missing evaluation or unsupported checkpoint | Evaluate the standard checkpoint first |
| Model rejected in browser | Invalid structure, metadata or size | Export from a trusted standard run |
| No classification result | Model or image not loaded | Supply both valid inputs |
| Scores look implausible | Out-of-distribution image or poor model | Review preprocessing, provenance and evaluation |
| Browser installation fails | Unsupported OS or package mirror | Inspect workflow logs; use documented Ubuntu runner |
| Website not available publicly | Pages not activated | Use local preview until deployment is confirmed |

## Roadmap

| Milestone | Status |
| --- | --- |
| Preprocessing, CNN and partition correction | Implemented |
| Training, comparison and evaluation | Implemented |
| Research notebook | Executed successfully using reviewed experiment |
| Feature-map visualization | Implemented |
| Browser model export and forward pass | Implemented; synthetic parity passed |
| Responsive interface | Implemented; historical browser tests passed |
| Premium README and branding | Added |
| Full training and recorded model metrics | Completed: 89.91% independent test accuracy |
| Trained artifact parity and distribution | Parity passed; published research prerelease |
| Grad-CAM and local prediction error analysis | Implemented, including browser activation and attribution explorer |
| GitHub Pages deployment | Deployed and live-browser verified |
| Public research prerelease | Published v0.1.0-rc.1; stable release not claimed |

## Release readiness

- [x] New software modules and scoped MIT license committed.
- [x] Historical 12-test regression and numerical parity baseline passed.
- [x] Historical desktop and mobile browser checks passed.
- [x] Complete full Fashion-MNIST experiments and independent evaluation.
- [x] Verify actual trained artifact export and numerical parity at the experiment commit.
- [ ] Inspect latest dependency audit and native security findings.
- [x] Verify there are no open PRs and only `main` remains for this maintenance pass.
- [x] Activate and verify actual GitHub Pages deployment.
- [ ] Verify redistribution rights before any future inclusion of the original supplied notebook. It remains outside the current release.
- [x] Inspect release archives and publish only verified research scope.

## Contribution and governance

Follow [CONTRIBUTING.md](CONTRIBUTING.md), preserve test independence and class order, and use synthetic fixtures for routine changes. Any empirical model performance claim should include dataset partition, checkpoint, environment and evaluation evidence. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## Maintainer

<div align="center">

**Brajesh Kumar**

Computer vision · Deep learning · Python · Full-stack development

[![GitHub](https://img.shields.io/badge/GitHub-brajesh31--dev-181717?style=for-the-badge&logo=github)](https://github.com/brajesh31-dev)
[![Portfolio](https://img.shields.io/badge/Portfolio-brajesh31.com-7053BC?style=for-the-badge)](https://brajesh31.com/)

</div>

Repository maintainer: Brajesh Kumar (GitHub: brajesh31-dev; branding handle: brajesh31). Maintenance does not assert ownership of separately supplied source material.

## License

New repository software and documentation are distributed under the [MIT License](LICENSE), copyright 2026 Brajesh Kumar, to the extent of the copyright holder's rights. Fashion-MNIST is a separate upstream dataset from Zalando Research with its own license notice. The original supplied notebook and saved outputs are excluded pending redistribution permission. External dependencies retain their own terms. See [licensing scope](docs/LICENSING.md).

---

<div align="center">

**FASHIONVISION AI**

*Beyond pixels. Understanding fashion. Reproducing evidence.*

[Back to top](#fashionvision-ai) · [Repository](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction) · [Documentation](#documentation-center)

</div>
