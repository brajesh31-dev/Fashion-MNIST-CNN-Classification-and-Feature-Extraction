# Architecture

FashionVision separates dataset preparation, CNN construction, experiment orchestration, evaluation and visualization. Each stage is reusable independently.

```mermaid
flowchart LR
 A[Official training partition] --> B[Stratified split]
 B --> C[Single normalization]
 B --> D[Double normalization control]
 C --> E[Baseline CNN]
 D --> F[Same CNN]
 E --> G[Validation history]
 F --> G
 G --> H[Compare validation behavior]
 I[Official test partition] --> J[Predeclared standard checkpoint evaluation]
 E --> J
 J --> K[Metrics and confusion matrix]
 E --> L[Convolutional activations]
```

The model uses valid 3x3 convolutions with 32, 64 and 64 filters, two 2x2 max-pooling stages, a flatten operation, a 64-unit dense layer and ten-way softmax. The input is NHWC float32 with shape (N,28,28,1). The core contract expects raw uint8 pixels at the preprocessing boundary. The double-normalized negative control is explicitly separate from standard inference.

The planned static browser application will require a verified model export. GitHub Pages cannot run a Python backend; browser inference must run client-side. Until a trained artifact and parity evidence exist, any architecture illustration must be labeled as an educational preview.
