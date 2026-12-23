"""Custom Keras layers."""
import numpy as np
from tensorflow import keras


@keras.utils.register_keras_serializable()
class PositionalEncoding(keras.layers.Layer):
    """Add sinusoidal frame-position information to (batch, T, D)."""

    def call(self, x):
        t, d = x.shape[1], x.shape[2]
        angle = np.arange(t)[:, None] / 10000 ** (2 * (np.arange(d)[None] // 2) / d)
        angle[:, 0::2] = np.sin(angle[:, 0::2])
        angle[:, 1::2] = np.cos(angle[:, 1::2])
        return x + angle.astype("float32")
