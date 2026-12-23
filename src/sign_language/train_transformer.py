"""Member 2: train and evaluate a GRU sign classifier on Member 1's landmark data.

Input contract (docs/feature_schema.md): each sample is a (30, 258) float32
array of normalized landmarks. Layout per frame:
    0-62    left hand  (21 landmarks x xyz)
    63-125  right hand (21 landmarks x xyz)
    126-257 pose       (33 landmarks x xyz + visibility)

Usage (from the project root, with PYTHONPATH=src):
    python -m sign_language.train_sequence_model --data-dir data/dataset
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FRAMES = 30
FEATURES = 258
HAND_SIZE = 63
POSE_START = 126
POSE_COUNT = 33
MIN_HAND_FRAMES = 15

# Under a left-right mirror, MediaPipe pose landmark i swaps with its partner.
_POSE_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30),
    (31, 32),
]
_POSE_PERM = np.arange(POSE_COUNT)
for _a, _b in _POSE_PAIRS:
    _POSE_PERM[_a], _POSE_PERM[_b] = _b, _a

_X_FLIP = np.array([-1.0, 1.0, 1.0], dtype=np.float32)

# Columns that hold spatial coordinates (not pose visibility) - jitter/scale only these.
_COORD_MASK = np.zeros(FEATURES, dtype=bool)
_COORD_MASK[:POSE_START] = True
for _i in range(POSE_COUNT):
    _COORD_MASK[POSE_START + 4 * _i : POSE_START + 4 * _i + 3] = True


def load_dataset(data_dir: Path, min_samples: int = 3):
    """Load every label folder. Folders with fewer than min_samples are skipped."""
    X, y = [], []
    for label_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        files = sorted(label_dir.glob("sample_*.npy"))
        if len(files) < min_samples:
            print(
                "WARNING: skipping label '{}' ({} sample(s), need >= {})".format(
                    label_dir.name, len(files), min_samples
                )
            )
            continue
        files = [p for p in files if np.any(np.load(p)[:, :126] != 0, axis=1).sum() >= MIN_HAND_FRAMES]
        if len(files) < min_samples:
            print("WARNING: skipping label '{}' (too few samples with hands)".format(label_dir.name))
            continue
        for path in files:
            sample = np.load(path)
            if sample.shape != (FRAMES, FEATURES):
                raise ValueError("{}: expected {}, got {}".format(path, (FRAMES, FEATURES), sample.shape))
            if not np.isfinite(sample).all():
                raise ValueError("{}: contains non-finite values".format(path))
            X.append(sample.astype(np.float32))
            y.append(label_dir.name)
    if not X:
        raise RuntimeError("No usable samples found in {}".format(data_dir))
    return np.stack(X), np.array(y)


def mirror(x: np.ndarray) -> np.ndarray:
    """Swap left and right hands and reflect x. Works on (T, 258) or (N, T, 258)."""
    lead = x.shape[:-1]
    out = np.empty_like(x)
    left = x[..., 0:63].reshape(*lead, 21, 3)
    right = x[..., 63:126].reshape(*lead, 21, 3)
    pose = x[..., POSE_START:].reshape(*lead, POSE_COUNT, 4)
    out[..., 0:63] = (right * _X_FLIP).reshape(*lead, 63)
    out[..., 63:126] = (left * _X_FLIP).reshape(*lead, 63)
    pose_m = pose[..., _POSE_PERM, :].copy()
    pose_m[..., :3] *= _X_FLIP
    out[..., POSE_START:] = pose_m.reshape(*lead, 132)
    return out


def jitter_scale(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small gaussian noise and a global scale on coordinate columns only."""
    out = x.copy()
    noise = rng.normal(0.0, 0.01, size=x.shape).astype(np.float32)
    out[..., _COORD_MASK] = out[..., _COORD_MASK] * rng.uniform(0.9, 1.1) + noise[..., _COORD_MASK]
    # small in-plane rotation (+/- 10 degrees) of every (x, y) pair
    a = rng.uniform(-0.17, 0.17)
    xs = np.r_[0:126:3, POSE_START:FEATURES:4]
    px, py = out[..., xs].copy(), out[..., xs + 1].copy()
    out[..., xs] = np.cos(a) * px - np.sin(a) * py
    out[..., xs + 1] = np.sin(a) * px + np.cos(a) * py
    # missing hands must stay exactly zero
    for s in (slice(0, 63), slice(63, 126)):
        out[..., s] *= np.any(x[..., s] != 0, axis=-1, keepdims=True)
    return out


def time_warp(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Speed the sign up or down by 0.8x-1.2x, then resample back to 30 frames."""
    length = max(2, int(round(FRAMES * rng.uniform(0.8, 1.2))))
    stretched = x[np.round(np.linspace(0, FRAMES - 1, length)).astype(int)]
    return stretched[np.round(np.linspace(0, length - 1, FRAMES)).astype(int)]


def augment_train_set(X: np.ndarray, y: np.ndarray, copies: int, seed: int):
    """Expand a TRAINING set only. Each sample gives: original, mirror, and random variants."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for sample, label in zip(X, y):
        Xs += [sample, mirror(sample)]
        ys += [label, label]
        for _ in range(copies):
            base = sample if rng.random() < 0.5 else mirror(sample)
            variant = time_warp(jitter_scale(base, rng), rng)
            Xs.append(variant)
            ys.append(label)
    return np.stack(Xs).astype(np.float32), np.array(ys)


from .layers import PositionalEncoding


def build_model(num_classes: int):
    from tensorflow.keras import Input, Model, layers

    inp = Input(shape=(FRAMES, FEATURES))
    x = layers.Dense(32)(inp)
    x = PositionalEncoding()(x)
    attn = layers.MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = layers.LayerNormalization()(x + attn)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inp, out)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sign sequence classifier.")
    parser.add_argument("--data-dir", default="data/dataset")
    parser.add_argument("--out-dir", default="models/gru_v1")
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--copies", type=int, default=10, help="augmented copies per training sample")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    import tensorflow as tf

    tf.random.set_seed(args.seed)

    X, y_raw = load_dataset(Path(args.data_dir), args.min_samples)
    classes = sorted(set(y_raw.tolist()))
    if len(classes) < 2:
        raise SystemExit(
            "Need at least 2 sign classes to train a classifier; found {}. "
            "Collect more labels with dataset_collector first.".format(classes)
        )
    label_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([label_to_id[c] for c in y_raw])
    print("Classes:", {c: int((y_raw == c).sum()) for c in classes})

    # Split BEFORE augmentation so variants of one recording never reach the test set.
    counts = np.bincount(y)
    stratify = y if counts.min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=stratify
    )
    X_tr, y_tr = augment_train_set(X_tr, y_tr, args.copies, args.seed)
    print("Train (augmented): {}  Test (original only): {}".format(len(X_tr), len(X_te)))

    model = build_model(len(classes))
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=12, restore_best_weights=True
    )
    model.fit(
        X_tr, y_tr,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early],
        verbose=2,
    )

    probs = model.predict(X_te, verbose=0)
    pred = probs.argmax(1)
    report = classification_report(
        y_te, pred, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_te, pred, labels=list(range(len(classes))))

    # Single-window latency, the number the rubric and real-time target care about.
    sample = X_te[:1]
    model.predict(sample, verbose=0)
    t0 = time.perf_counter()
    for _ in range(50):
        model(sample, training=False)
    latency_ms = (time.perf_counter() - t0) / 50 * 1000

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Keras save functions fail with this NumPy/Keras pair, so store the weights as plain
    # NumPy arrays and the architecture as JSON.
    weights = [np.asarray(w) for w in model.get_weights()]
    np.savez(out / "model_weights.npz", *weights)
    (out / "model_architecture.json").write_text(model.to_json())
    (out / "labels.json").write_text(json.dumps(classes, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(xticks_rotation=45).figure_.savefig(
        out / "confusion_matrix.png", bbox_inches="tight")
    errors = [{"true": classes[t], "predicted": classes[p]} for t, p in zip(y_te, pred) if t != p]

    metrics = {
        "errors": errors,
        "parameters": int(model.count_params()),
        "size_kb": round((out / "model_weights.npz").stat().st_size / 1024, 1),
        "test_accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in classes},
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "test_samples": int(len(y_te)),
        "latency_ms_per_window_cpu": round(latency_ms, 2),
        "note": "Tiny dataset: treat these numbers as a smoke test, not a result.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "macro_f1", "test_samples", "latency_ms_per_window_cpu")}, indent=2))
    print("Saved to", out)


if __name__ == "__main__":
    main()

    