"""A small modern CNN for MNIST, implemented in PyTorch.

Architecture (conv-bn-relu blocks + dropout + a small classifier head):

    input (1x28x28)
      -> [Conv3x3(1->32) - BN - ReLU] x2 -> MaxPool2 -> Dropout
      -> [Conv3x3(32->64) - BN - ReLU] x2 -> MaxPool2 -> Dropout
      -> Flatten -> Linear(64*7*7 -> 128) - BN - ReLU - Dropout
      -> Linear(128 -> 10)

Trained a few epochs on Apple MPS (falling back to CPU) it reaches ~99% test
accuracy. All tunables live at the top of the file so the run is trivially
scalable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as data_mod
from . import plotting

# ---- Tunables (keep training real but fast) --------------------------------
EPOCHS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
SUBSET_TRAIN: int | None = None  # None = full 60k train set
SUBSET_TEST: int | None = None   # None = full 10k test set
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "pytorch_cnn.pt"


def get_device() -> torch.device:
    """Return the MPS device if available, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MnistCNN(nn.Module):
    """Compact VGG-style CNN with batch-norm and dropout regularization."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 28 -> 14
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 14 -> 7
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.classifier(self.features(x))


def _run_epoch(model: MnistCNN, loader, device: torch.device,
               optimizer: torch.optim.Optimizer | None) -> Tuple[float, float]:
    """Run one pass over ``loader``; train if ``optimizer`` is given, else eval.

    Returns ``(average_loss, accuracy)``.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0
    torch.set_grad_enabled(is_train)
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)
    torch.set_grad_enabled(True)
    return total_loss / total, correct / total


def train(epochs: int = EPOCHS, verbose: bool = True) -> Dict:
    """Train the CNN and return a dict with the model, history and predictions.

    The returned dict has keys: ``model``, ``history``, ``test_acc``,
    ``y_true``, ``y_pred`` and ``device``.
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()

    train_loader, test_loader = data_mod.make_torch_loaders(
        batch_size=BATCH_SIZE, subset_train=SUBSET_TRAIN, subset_test=SUBSET_TEST)

    model = MnistCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history: Dict[str, list] = {
        "train_acc": [], "test_acc": [], "train_loss": [], "test_loss": []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, device, optimizer)
        te_loss, te_acc = _run_epoch(model, test_loader, device, None)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        if verbose:
            print(f"[pytorch] epoch {epoch}/{epochs} "
                  f"train_acc={tr_acc:.4f} test_acc={te_acc:.4f} "
                  f"test_loss={te_loss:.4f}")

    y_true, y_pred = _collect_predictions(model, test_loader, device)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    return {
        "model": model,
        "history": history,
        "test_acc": history["test_acc"][-1],
        "y_true": y_true,
        "y_pred": y_pred,
        "device": str(device),
    }


def _collect_predictions(model: MnistCNN, loader,
                         device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_pred)`` numpy arrays over the whole loader."""
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            trues.append(yb.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def save_artifacts(result: Dict) -> None:
    """Write the PyTorch training curve and confusion matrix into ``results/``."""
    plotting.save_training_curve(
        result["history"], "PyTorch CNN", "pytorch_training_curve.png")
    plotting.save_confusion_matrix(
        result["y_true"], result["y_pred"], "PyTorch CNN",
        "pytorch_confusion_matrix.png")


if __name__ == "__main__":
    res = train()
    save_artifacts(res)
    print(f"[pytorch] final test accuracy: {res['test_acc']:.4f} "
          f"(device={res['device']})")
