"""Class-specific Grad-CAM for the fixed FashionVision CNN."""
import numpy as np
import tensorflow as tf
from src.preprocessing import normalize_images

def gradcam(model, raw_image, class_id=None, layer_name="conv_3"):
    """Return a normalized spatial attribution map and the selected class ID."""
    x = normalize_images(np.asarray(raw_image)[None, ...])
    layer = model.get_layer(layer_name)
    if not isinstance(layer, tf.keras.layers.Conv2D):
        raise ValueError("Expected a convolutional layer")
    if class_id is not None and (not isinstance(class_id, (int, np.integer)) or not 0 <= class_id < 10):
        raise ValueError("Invalid class ID")
    extractor = tf.keras.Model(model.inputs, layer.output)
    tail = model.layers[model.layers.index(layer)+1:]
    # Compute pre-softmax logits from the final Dense weights.
    with tf.GradientTape() as tape:
        activation = extractor(x, training=False)
        tape.watch(activation)
        h = activation
        for downstream in tail[:-1]:
            h = downstream(h)
        final = tail[-1]
        logits = tf.matmul(h, final.kernel) + final.bias
        selected = int(tf.argmax(logits[0]).numpy()) if class_id is None else int(class_id)
        target = logits[0, selected]
    gradient = tape.gradient(target, activation)
    if gradient is None:
        raise ValueError("No gradient for selected layer")
    weights = tf.reduce_mean(gradient, axis=(1,2))
    heat = tf.nn.relu(tf.reduce_sum(activation[0] * weights[0], axis=-1))
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
    result = heat.numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite attribution map")
    return result, selected
