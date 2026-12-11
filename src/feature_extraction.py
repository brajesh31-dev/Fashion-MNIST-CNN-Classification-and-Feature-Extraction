"""Extract convolutional activations from an initialized or trained model."""
import tensorflow as tf
from src.preprocessing import normalize_images

def feature_maps(model, raw_images):
    inputs = normalize_images(raw_images)
    layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    if not layers:
        raise ValueError("Model has no convolutional layers")
    extractor = tf.keras.Model(inputs=model.inputs, outputs=[layer.output for layer in layers])
    outputs = extractor(inputs, training=False)
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]
    return {layer.name: output.numpy() for layer, output in zip(layers, outputs)}
