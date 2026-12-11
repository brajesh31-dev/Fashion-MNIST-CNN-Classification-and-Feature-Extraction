import numpy as np
import pytest
from src.preprocessing import normalize_images, validate_labels
from src.dataset import split_training

def test_normalization():
    raw = np.full((2, 28, 28), 255, dtype=np.uint8)
    x = normalize_images(raw)
    assert x.shape == (2, 28, 28, 1)
    assert x.dtype == np.float32 and x.max() == 1

def test_double_control():
    raw = np.full((1, 28, 28, 1), 255, dtype=np.uint8)
    assert np.isclose(normalize_images(raw, double_normalize=True).max(), 1/255)

def test_reject_already_scaled():
    with pytest.raises(ValueError):
        normalize_images(np.zeros((1, 28, 28), dtype=np.float32))

def test_reject_shape():
    with pytest.raises(ValueError):
        normalize_images(np.zeros((1, 29, 28), dtype=np.uint8))

def test_label_validation():
    with pytest.raises(ValueError):
        validate_labels([10], 1)

def test_split_is_reproducible():
    raw = np.arange(100*28*28, dtype=np.int64).reshape(100, 28, 28).astype(np.uint8)
    labels = np.repeat(np.arange(10), 10)
    a = split_training(raw, labels, validation_fraction=.2)
    b = split_training(raw, labels, validation_fraction=.2)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert np.array_equal(np.bincount(a[3]), np.full(10,2))
