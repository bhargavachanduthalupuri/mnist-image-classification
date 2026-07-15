"""End-to-end demo: train both CNNs, compare them, and save all artifacts.

Run from the repo root with::

    /Users/bhargavachandu/IdeaProjects/portfolio/.venv/bin/python -m src.demo

It will (1) train the PyTorch CNN on MPS/CPU, (2) train the equivalent Keras
CNN, (3) print a side-by-side accuracy comparison, and (4) write training
curves, confusion matrices, a sample-predictions grid, a comparison bar chart
and ``results/metrics.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import data as data_mod
from . import keras_cnn, plotting, pytorch_cnn

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _sample_grid_from_pytorch(result: dict, n: int = 25) -> None:
    """Save a grid of raw test digits annotated with the PyTorch predictions."""
    # Reload the raw (unnormalized) test images purely for display.
    _, _, x_test, _ = data_mod.load_numpy(
        subset_test=pytorch_cnn.SUBSET_TEST)
    plotting.save_predictions_grid(
        x_test[:n], result["y_true"][:n], result["y_pred"][:n],
        "sample_predictions.png", n=n)


def main() -> dict:
    """Train both models, emit all artifacts, and return the metrics dict."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 62)
    print("MNIST image classification — PyTorch vs. TensorFlow/Keras")
    print("=" * 62)

    t0 = time.time()
    print("\n>>> Training PyTorch CNN ...")
    pt = pytorch_cnn.train()
    pytorch_cnn.save_artifacts(pt)
    pt_time = time.time() - t0

    t1 = time.time()
    print("\n>>> Training Keras CNN ...")
    ks = keras_cnn.train()
    keras_cnn.save_artifacts(ks)
    ks_time = time.time() - t1

    # Extra combined artifacts.
    _sample_grid_from_pytorch(pt)
    plotting.save_comparison_bar(
        pt["test_acc"], ks["test_acc"], "accuracy_comparison.png")

    metrics = {
        "dataset": "MNIST (60k train / 10k test, 28x28 grayscale)",
        "epochs": {"pytorch": pytorch_cnn.EPOCHS, "keras": keras_cnn.EPOCHS},
        "pytorch": {
            "test_accuracy": round(float(pt["test_acc"]), 4),
            "final_test_loss": round(float(pt["history"]["test_loss"][-1]), 4),
            "device": pt["device"],
            "train_seconds": round(pt_time, 1),
        },
        "keras": {
            "test_accuracy": round(float(ks["test_acc"]), 4),
            "final_test_loss": round(float(ks["history"]["test_loss"][-1]), 4),
            "device": "cpu/gpu (tensorflow-managed)",
            "train_seconds": round(ks_time, 1),
        },
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Side-by-side comparison table.
    print("\n" + "=" * 62)
    print("RESULTS — final test accuracy")
    print("=" * 62)
    print(f"{'framework':<12}{'test acc':>12}{'test loss':>12}{'train (s)':>12}")
    print("-" * 48)
    print(f"{'PyTorch':<12}{metrics['pytorch']['test_accuracy']:>12.4f}"
          f"{metrics['pytorch']['final_test_loss']:>12.4f}"
          f"{metrics['pytorch']['train_seconds']:>12.1f}")
    print(f"{'Keras':<12}{metrics['keras']['test_accuracy']:>12.4f}"
          f"{metrics['keras']['final_test_loss']:>12.4f}"
          f"{metrics['keras']['train_seconds']:>12.1f}")
    print("-" * 48)
    diff = abs(metrics['pytorch']['test_accuracy']
               - metrics['keras']['test_accuracy'])
    print(f"absolute accuracy gap: {diff:.4f}")
    print(f"\nArtifacts written to: {RESULTS_DIR}")
    for p in sorted(RESULTS_DIR.glob("*.png")):
        print(f"  - {p.name}")
    print("  - metrics.json")
    return metrics


if __name__ == "__main__":
    main()
