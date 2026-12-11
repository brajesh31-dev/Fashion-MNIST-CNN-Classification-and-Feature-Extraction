"""Explicit input contract for 28×28 grayscale images."""
import numpy as np

CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")

def normalize_images(images, *, double_normalize=False):
    """Accept only raw uint8 arrays; return float32 NHWC tensors."""
    raw = np.asarray(images)
    if raw.dtype != np.uint8:
        raise ValueError("Expected raw uint8 pixels; do not normalize twice")
    if raw.ndim == 3 and raw.shape[1:] == (28, 28):
        raw = raw[..., None]
    elif raw.ndim != 4 or raw.shape[1:] != (28, 28, 1):
        raise ValueError("Expected (N,28,28) or (N,28,28,1)")
    scaled = raw.astype(np.float32) / np.float32(255)
    if double_normalize:
        # Deliberate negative control, never the default inference path.
        scaled /= np.float32(255)
    return scaled

def validate_labels(labels, count):
    values = np.asarray(labels)
    if values.shape != (count,) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Expected one integer label per image")
    if np.any((values < 0) | (values >= len(CLASS_NAMES))):
        raise ValueError("Label outside Fashion-MNIST class range")
    return values.astype(np.int64)
