# FashionVision baseline model card

Status: standard CNN trained and independently evaluated in run 48850267144; artifact available for review, not a stable public release.

Intended use: educational classification of Fashion-MNIST-like grayscale apparel images and analysis of convolutional activations. The model expects 28 × 28 × 1 normalized float32 images and outputs ten softmax scores in the class order defined in src/preprocessing.py.

Training protocol: stratified validation within the official training partition, fixed seed, Adam, sparse categorical cross-entropy and selection by validation loss. Independent test accuracy was 89.91% (8,991/10,000), macro F1 0.899402. Selected epoch 7 achieved 91.4833% validation accuracy and loss 0.240107.

Limitations: Fashion-MNIST is not representative of arbitrary photographs, retail catalog images or people. Softmax outputs need not be calibrated. The architecture smoke tests do not measure classification quality or generalization. The trained checkpoint and JSON export were archived; parity passed on eight deterministic synthetic inputs with maximum absolute difference 4.6265641817644365e-7. Fairness, arbitrary-photo generalization, and latency benchmarks are unverified.

License: repository software is MIT where the named copyright holder has rights. Upstream dataset terms and any model artifact terms must be reviewed separately.

See [verified experiment results](docs/EXPERIMENT-RESULTS.md) for source run and exact hashes.
