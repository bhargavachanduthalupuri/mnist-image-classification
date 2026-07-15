"""Lightweight tests: normalization math and model output shapes.

These do not download MNIST or train — they exercise the pure functions and the
model's forward pass on synthetic input, so they run in a second or two.
"""
import numpy as np
import torch

from src import data as data_mod
from src.pytorch_cnn import MnistCNN


def test_normalize_matches_closed_form():
    """normalize() must equal (pixel/255 - mean)/std elementwise."""
    imgs = np.array([[[0, 255], [128, 64]]], dtype="uint8")
    out = data_mod.normalize(imgs)
    expected = (imgs.astype("float32") / 255.0
                - data_mod.MNIST_MEAN) / data_mod.MNIST_STD
    assert out.dtype == np.float32
    assert np.allclose(out, expected)


def test_normalize_zero_and_max_values():
    """A pure-black pixel maps below zero, a pure-white pixel above zero."""
    black = data_mod.normalize(np.zeros((1, 1, 1), dtype="uint8"))
    white = data_mod.normalize(np.full((1, 1, 1), 255, dtype="uint8"))
    assert black.item() < 0.0
    assert white.item() > 0.0


def test_cnn_output_shape():
    """The CNN maps a batch of 28x28 images to (batch, 10) logits."""
    model = MnistCNN().eval()
    batch = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (4, 10)


def test_cnn_parameter_count_is_small():
    """Sanity check: the model stays compact (well under 1M params)."""
    model = MnistCNN()
    n_params = sum(p.numel() for p in model.parameters())
    assert 0 < n_params < 1_000_000
