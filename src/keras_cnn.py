"""An equivalent MNIST CNN implemented in TensorFlow/Keras.

The architecture deliberately mirrors ``pytorch_cnn.MnistCNN`` (two conv-bn-relu
blocks with pooling and dropout, then a dense head) so the two frameworks can be
compared on a like-for-like model. Trained a few epochs it reaches accuracy
comparable to the PyTorch version.

Tunables live at the top of the file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Keep TensorFlow quiet and CPU-friendly; MNIST is tiny so this is plenty fast.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from . import data as data_mod  # noqa: E402
from . import plotting  # noqa: E402

# ---- Tunables --------------------------------------------------------------
EPOCHS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
SUBSET_TRAIN: int | None = None
SUBSET_TEST: int | None = None
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "keras_cnn.keras"


def build_model():
    """Construct and compile the Keras CNN (channels-last, input 28x28x1)."""
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(64, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(10),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def train(epochs: int = EPOCHS, verbose: bool = True) -> Dict:
    """Train the Keras CNN and return model, history and test predictions.

    Returned dict keys: ``model``, ``history``, ``test_acc``, ``y_true``,
    ``y_pred``.
    """
    import keras

    keras.utils.set_random_seed(SEED)

    x_train, y_train, x_test, y_test = data_mod.make_keras_arrays(
        subset_train=SUBSET_TRAIN, subset_test=SUBSET_TEST)

    model = build_model()
    fit = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs, batch_size=BATCH_SIZE,
        verbose=2 if verbose else 0,
    )

    # Normalize Keras history into the same shape our plotter expects.
    history = {
        "train_acc": [float(v) for v in fit.history["accuracy"]],
        "test_acc": [float(v) for v in fit.history["val_accuracy"]],
        "train_loss": [float(v) for v in fit.history["loss"]],
        "test_loss": [float(v) for v in fit.history["val_loss"]],
    }

    logits = model.predict(x_test, verbose=0)
    y_pred = logits.argmax(axis=1)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    return {
        "model": model,
        "history": history,
        "test_acc": history["test_acc"][-1],
        "y_true": np.asarray(y_test),
        "y_pred": np.asarray(y_pred),
    }


def save_artifacts(result: Dict) -> None:
    """Write the Keras training curve and confusion matrix into ``results/``."""
    plotting.save_training_curve(
        result["history"], "Keras CNN", "keras_training_curve.png")
    plotting.save_confusion_matrix(
        result["y_true"], result["y_pred"], "Keras CNN",
        "keras_confusion_matrix.png")


if __name__ == "__main__":
    res = train()
    save_artifacts(res)
    print(f"[keras] final test accuracy: {res['test_acc']:.4f}")
