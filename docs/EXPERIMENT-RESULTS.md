# Verified FashionVision experiment

Run [48850267144](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48850267144), commit 66a56696555808a51f07d6d998ad822d17724a37, completed successfully. Both normalization variants used TensorFlow 2.20.0, seed 42, 10 epochs, batch size 128, 54,000 training and 6,000 validation examples. The official 10,000 test examples were reserved for the standard checkpoint.

| Metric | Standard | Double-normalization control |
| --- | ---: | ---: |
| Best validation accuracy | 91.4833% | 82.2500% |
| Selected epoch | 7 | 10 |
| Minimum validation loss | 0.240107 | 0.484674 |
| Independent test accuracy | 89.91% | Not evaluated |

The standard checkpoint correctly classified 8,991 of 10,000 held-out images. Macro precision is 0.900520, macro recall 0.899100 and macro F1 0.899402. The class supports are balanced, so each support-weighted average equals its corresponding macro average, to the reported precision.

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| T-shirt/top | 0.8817 | 0.805 | 0.8416 |
| Trouser | 0.9869 | 0.981 | 0.9840 |
| Pullover | 0.8455 | 0.854 | 0.8498 |
| Dress | 0.9168 | 0.881 | 0.8985 |
| Coat | 0.8118 | 0.880 | 0.8445 |
| Sandal | 0.9828 | 0.969 | 0.9758 |
| Shirt | 0.7000 | 0.721 | 0.7103 |
| Sneaker | 0.9402 | 0.974 | 0.9568 |
| Bag | 0.9711 | 0.974 | 0.9725 |
| Ankle boot | 0.9685 | 0.952 | 0.9602 |

The most frequent confusion was T-shirt/top predicted as Shirt (149). Shirt was the lowest-F1 class. These are descriptive findings from one independent evaluation, not grounds to tune on the test partition.

## How to read these results

The 91.4833% value is the peak validation accuracy, not the held-out headline and not the criterion for selecting checkpoint weights. The weights were selected by minimum validation loss. The 89.91% test result is specific to the standard checkpoint and to the official held-out Fashion-MNIST set; no held-out comparison exists for the control.

Confusion counts are directional: 149 T-shirt/top images were predicted as Shirt, not necessarily the other way around. Shirt recall of 0.721 means 721 of its 1,000 true test images were labeled correctly. The model's score for a prediction is not a calibrated probability. The test results identify a limit to report, not examples to use when tuning the model. See the [training and evaluation guide](TRAINING.md) for a clean reproduction and [explainability](EXPLAINABILITY.md) for reading the local visualizations.

## Provenance
- Checkpoint SHA-256: `653d9dcff8a033d9ac85bb75078b9723cb220ecf4c5da251ea7548980b18ef27`
- Browser JSON SHA-256: `d3ce52a02094c2052a4892d2c235cfbee5e0b867883bdb5886c26a138d7b86e1`
- Archive SHA-256: `3676cc2ec2e208bc9d8966014ff09208fb240a504f0a92c9a9cf272f70d3cba4`
- [Experiment artifact](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48850267144/artifacts/16558930950), 13 files, 2,122,854 bytes; expires December 25, 2026.
- Actual checkpoint/browser prediction parity passed on eight deterministic synthetic inputs (maximum absolute difference 4.6265641817644365e-7, rtol 1e-4, atol 1e-5).

The [v0.1.0-rc.1 research prerelease](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/releases/tag/v0.1.0-rc.1) provides a permanent verified experiment archive after the Actions artifact expires. The separate site archive is the browser distribution, not a training dataset.

The archive and checkpoint hashes were independently checked against the downloaded artifact. Its reported metrics are not calibrated probabilities or measurements on arbitrary clothing photographs. The dataset notice remains separate from the repository software license.
