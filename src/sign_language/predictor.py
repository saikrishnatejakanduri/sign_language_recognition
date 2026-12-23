"""Sliding-window inference, smoothing and sentence building."""
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np


def load_model(model_dir):
    from tensorflow import keras
    from . import layers  # noqa: F401  (registers custom layers)

    d = Path(model_dir)
    model = keras.models.model_from_json((d / "model_architecture.json").read_text())
    with np.load(d / "model_weights.npz") as w:
        model.set_weights([w["arr_{}".format(i)] for i in range(len(w.files))])
    labels = json.loads((d / "labels.json").read_text())
    import tensorflow as tf

    fast = tf.function(lambda x: model(x, training=False))
    return (lambda x: fast(x).numpy()), labels


class SignSession:
    """State for one user. Feed normalized (258,) frames to push()."""

    def __init__(self, predict, labels, threshold=0.7, smooth=5, every=3):
        self.predict, self.labels = predict, labels
        self.threshold, self.every = threshold, every
        self.frames = deque(maxlen=30)
        self.votes = deque(maxlen=smooth)
        self.words, self.last, self.count = [], None, 0

    def clear(self):
        self.words, self.last = [], None
        self.frames.clear()
        self.votes.clear()

    def _state(self, word=None, confidence=0.0):
        return {"word": word, "confidence": round(confidence, 3), "sentence": " ".join(self.words)}

    def push(self, features):
        self.frames.append(features)
        self.count += 1
        if len(self.frames) < 30 or self.count % self.every:
            return self._state()
        window = np.stack(self.frames).astype(np.float32)
        # no hands: never guess; allow the same word again afterwards
        if np.any(window[:, :126] != 0, axis=1).sum() < 15:
            self.votes.clear()
            self.last = None
            return self._state()
        probs = self.predict(window[None])[0]
        i = int(probs.argmax())
        word, conf = self.labels[i], float(probs[i])
        self.votes.append(word if conf >= self.threshold else None)
        stable, n = Counter(self.votes).most_common(1)[0]
        if stable and n > self.votes.maxlen // 2 and stable != self.last:
            self.last = stable
            if stable == "CLEAR":
                self.words = []
            elif stable != "SPACE":  # SPACE only separates repeated words
                self.words.append(stable)
        return self._state(word, conf)
