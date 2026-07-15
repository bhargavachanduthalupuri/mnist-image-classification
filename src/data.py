"""Dataset loading and normalization for both frameworks.

MNIST is downloaded once (via torchvision) into ``data/`` and cached. Both the
PyTorch and Keras loaders read from the *same* on-disk copy so the two models
train and evaluate on identical pixels — that is what makes the accuracy
comparison in ``demo.py`` fair.

The classic per-channel normalization constants for MNIST are mean=0.1307 and
std=0.3081; these are computed over the full training set and are reused
everywhere so the two pipelines are numerically equivalent.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# MNIST global statistics (well-known constants, computed over the train split).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

NUM_CLASSES = 10
IMAGE_SIZE = 28


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_numpy(subset_train: int | None = None,
               subset_test: int | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST as raw ``uint8`` numpy arrays via torchvision.

    Downloads the dataset into ``data/`` on first use and caches it there.
    Returns ``(x_train, y_train, x_test, y_test)`` with images shaped
    ``(N, 28, 28)`` and integer labels shaped ``(N,)``.

    Args:
        subset_train: If given, keep only the first ``subset_train`` training
            examples (used to keep the demo fast).
        subset_test: If given, keep only the first ``subset_test`` test examples.
    """
    _ensure_data_dir()
    from torchvision import datasets

    train = datasets.MNIST(root=str(DATA_DIR), train=True, download=True)
    test = datasets.MNIST(root=str(DATA_DIR), train=False, download=True)

    x_train = train.data.numpy().astype("uint8")
    y_train = train.targets.numpy().astype("int64")
    x_test = test.data.numpy().astype("uint8")
    y_test = test.targets.numpy().astype("int64")

    if subset_train is not None:
        x_train, y_train = x_train[:subset_train], y_train[:subset_train]
    if subset_test is not None:
        x_test, y_test = x_test[:subset_test], y_test[:subset_test]

    return x_train, y_train, x_test, y_test


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale ``uint8`` pixels to [0, 1] then standardize with MNIST stats.

    Args:
        images: Array of ``uint8`` pixel values in ``[0, 255]``.

    Returns:
        ``float32`` array with the same shape, standardized to ~zero mean/unit
        variance using the global MNIST constants.
    """
    x = images.astype("float32") / 255.0
    return (x - MNIST_MEAN) / MNIST_STD


def make_torch_loaders(batch_size: int = 128,
                       subset_train: int | None = None,
                       subset_test: int | None = None):
    """Build PyTorch ``DataLoader``s for the train and test splits.

    Images are shaped ``(N, 1, 28, 28)`` (channel-first) as PyTorch expects.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    x_train, y_train, x_test, y_test = load_numpy(subset_train, subset_test)

    def to_tensor(x: np.ndarray) -> "torch.Tensor":
        arr = normalize(x)[:, None, :, :]  # add channel dim -> (N, 1, 28, 28)
        return torch.from_numpy(arr)

    train_ds = TensorDataset(to_tensor(x_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(to_tensor(x_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def make_keras_arrays(subset_train: int | None = None,
                      subset_test: int | None = None):
    """Return normalized numpy arrays for Keras, shaped ``(N, 28, 28, 1)``.

    Keras/TF convention is channels-last, so the channel dimension is appended.
    """
    x_train, y_train, x_test, y_test = load_numpy(subset_train, subset_test)
    x_train = normalize(x_train)[..., None]  # -> (N, 28, 28, 1)
    x_test = normalize(x_test)[..., None]
    return x_train, y_train, x_test, y_test
