# FashionVision baseline model card

Status: architecture implemented; trained model not published.

Intended use: educational classification of Fashion-MNIST-like grayscale apparel images and analysis of convolutional activations. The model expects 28 × 28 × 1 normalized float32 images and outputs ten softmax scores in the class order defined in src/preprocessing.py.

Training protocol: stratified validation within the official training partition, fixed seed, Adam, sparse categorical cross-entropy and selection by validation loss. Evaluation on the official independent test set is pending.

Limitations: Fashion-MNIST is not representative of arbitrary photographs, retail catalog images or people. Softmax outputs need not be calibrated. The architecture smoke tests do not measure classification quality or generalization. No trained weights, fairness evaluation, latency benchmark or browser parity result is available yet.

License: repository software is MIT where the named copyright holder has rights. Upstream dataset terms and any model artifact terms must be reviewed separately.
