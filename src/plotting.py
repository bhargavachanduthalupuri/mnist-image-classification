"""Shared plotting helpers used by both model trainers and the demo.

Everything writes PNGs into ``results/`` (created relative to the project root
via ``__file__`` so the output location does not depend on the current working
directory).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend; safe for CI / no display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _ensure_results() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_training_curve(history: dict, title: str, filename: str) -> Path:
    """Plot train/test accuracy and loss per epoch and save to ``results/``.

    Args:
        history: Dict with keys ``train_acc``, ``test_acc``, ``train_loss``,
            ``test_loss`` (each a list indexed by epoch).
        title: Plot title (usually the framework name).
        filename: Output file name inside ``results/``.
    """
    _ensure_results()
    epochs = range(1, len(history["train_acc"]) + 1)

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 4))

    ax_acc.plot(epochs, history["train_acc"], "o-", label="train")
    ax_acc.plot(epochs, history["test_acc"], "s-", label="test")
    ax_acc.set_title(f"{title} — accuracy")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(0.9, 1.0)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    ax_loss.plot(epochs, history["train_loss"], "o-", label="train")
    ax_loss.plot(epochs, history["test_loss"], "s-", label="test")
    ax_loss.set_title(f"{title} — loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    fig.tight_layout()
    out = RESULTS_DIR / filename
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def save_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int],
                          title: str, filename: str) -> Path:
    """Compute and save a 10x10 confusion-matrix heatmap."""
    _ensure_results()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                square=True, ax=ax)
    ax.set_title(f"{title} — confusion matrix")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    out = RESULTS_DIR / filename
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def save_predictions_grid(images: np.ndarray, y_true: Sequence[int],
                          y_pred: Sequence[int], filename: str,
                          n: int = 25) -> Path:
    """Save an ``n``-image grid of test digits with predicted/true labels.

    Correct predictions are titled in green, mistakes in red.

    Args:
        images: ``(N, 28, 28)`` raw (unnormalized) images for display.
        y_true: Ground-truth labels.
        y_pred: Model predictions.
        filename: Output file name inside ``results/``.
        n: Number of images to show (rendered on a square-ish grid).
    """
    _ensure_results()
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.7))
    axes = np.array(axes).reshape(-1)

    for i in range(rows * cols):
        ax = axes[i]
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(images[i], cmap="gray")
        correct = int(y_true[i]) == int(y_pred[i])
        ax.set_title(f"p={int(y_pred[i])} t={int(y_true[i])}",
                     color="green" if correct else "red", fontsize=9)

    fig.suptitle("Sample predictions (PyTorch model)", y=1.0)
    fig.tight_layout()
    out = RESULTS_DIR / filename
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def save_comparison_bar(pytorch_acc: float, keras_acc: float,
                        filename: str) -> Path:
    """Save a two-bar chart comparing final test accuracy of both models."""
    _ensure_results()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    names = ["PyTorch", "Keras"]
    accs = [pytorch_acc, keras_acc]
    colors = ["#ee4c2c", "#d00000"]
    bars = ax.bar(names, accs, color=colors, width=0.55)
    ax.set_ylim(0.95, 1.0)
    ax.set_ylabel("test accuracy")
    ax.set_title("Final test accuracy")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.0008,
                f"{acc:.4f}", ha="center", va="bottom", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / filename
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
