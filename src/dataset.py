"""Train/validation split independent of the official test partition."""
from sklearn.model_selection import train_test_split
from src.preprocessing import normalize_images, validate_labels

def split_training(images, labels, *, seed=42, validation_fraction=0.1, double_normalize=False):
    labels = validate_labels(labels, len(images))
    x = normalize_images(images, double_normalize=double_normalize)
    return train_test_split(x, labels, test_size=validation_fraction, random_state=seed, stratify=labels)

def load_training(*, seed=42, validation_fraction=0.1, double_normalize=False):
    from tensorflow.keras.datasets import fashion_mnist
    (raw, labels), _ = fashion_mnist.load_data()
    return split_training(raw, labels, seed=seed, validation_fraction=validation_fraction, double_normalize=double_normalize)

def load_test(*, double_normalize=False):
    from tensorflow.keras.datasets import fashion_mnist
    _, (raw, labels) = fashion_mnist.load_data()
    return normalize_images(raw, double_normalize=double_normalize), validate_labels(labels, len(raw))
