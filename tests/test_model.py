import numpy as np
import tensorflow as tf
from src.model import build_model
from src.feature_extraction import feature_maps

def test_model_shape_and_parameter_count():
    model = build_model()
    assert model.count_params() == 93322
    scores = model(np.zeros((2,28,28,1), dtype=np.float32), training=False).numpy()
    assert scores.shape == (2,10)
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)

def test_feature_shapes():
    maps = feature_maps(build_model(), np.zeros((1,28,28), dtype=np.uint8))
    assert {key: value.shape for key,value in maps.items()} == {
        "conv_1": (1,26,26,32), "conv_2": (1,11,11,64), "conv_3": (1,3,3,64)}

def test_training_and_roundtrip(tmp_path):
    model = build_model()
    x = np.zeros((2,28,28,1), dtype=np.float32)
    metrics = model.train_on_batch(x, np.array([0,1]))
    assert np.isfinite(np.asarray(metrics)).all()
    path = tmp_path / "smoke.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, safe_mode=True)
    np.testing.assert_allclose(model(x).numpy(), restored(x).numpy(), atol=1e-6)
