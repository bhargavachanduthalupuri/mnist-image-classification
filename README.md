# MNIST Image Classification — PyTorch vs. TensorFlow/Keras

> The same small convolutional network, built twice — once in PyTorch and once in Keras — trained on the classic MNIST digits and compared side by side. Both reach ~99% test accuracy in three epochs.

## Overview

This project implements a compact, modern CNN for handwritten-digit recognition in **both** major deep-learning frameworks and runs them head-to-head. The point isn't to beat a leaderboard — it's to show the same architecture expressed idiomatically in each framework, trained on identical data, and evaluated with the same metrics and plots. One command trains both models and produces a clean comparison.

The PyTorch model trains on the Apple **MPS** GPU when available (CPU otherwise); the Keras model uses TensorFlow's own device management.

## Dataset

- **MNIST** — 70,000 grayscale 28×28 images of handwritten digits 0–9 (60,000 train / 10,000 test).
- **Source:** downloaded automatically via `torchvision.datasets.MNIST` into `data/` (gitignored) on first run. Both frameworks read from that single cached copy, so the comparison is genuinely like-for-like.

## Approach

Both models share one architecture — a VGG-style stack of `conv → batch-norm → ReLU` blocks with max-pooling and dropout, followed by a small dense classifier:

```
input 1×28×28
  → [Conv3×3(→32) · BN · ReLU] ×2 → MaxPool → Dropout(0.25)
  → [Conv3×3(→64) · BN · ReLU] ×2 → MaxPool → Dropout(0.25)
  → Flatten → Dense(128) · BN · ReLU · Dropout(0.5)
  → Dense(10) logits
```

- **Optimizer:** Adam (lr = 1e-3)
- **Loss:** cross-entropy on logits (`SparseCategoricalCrossentropy(from_logits=True)` in Keras)
- **Normalization:** pixels scaled to [0, 1] then standardized with the canonical MNIST statistics (mean 0.1307, std 0.3081) — applied identically in both pipelines
- **Regularization:** batch-norm + dropout keep three epochs from overfitting

Epoch count, batch size and optional data subsets are constants at the top of each module, so scaling the run up or down is a one-line change.

## Results

Three epochs each, full 60k/10k split (numbers from `results/metrics.json`):

| Framework | Test accuracy | Test loss | Device | Train time |
|-----------|---------------|-----------|--------|------------|
| PyTorch   | **0.9931**    | 0.0195    | MPS    | ~75 s      |
| Keras     | **0.9918**    | 0.0254    | CPU/GPU (TF-managed) | ~247 s |

Absolute accuracy gap between the two frameworks: **0.0013** — as expected for the same architecture on the same data.

**Accuracy comparison**

![Accuracy comparison](results/accuracy_comparison.png)

**Training curves**

![PyTorch training curve](results/pytorch_training_curve.png)
![Keras training curve](results/keras_training_curve.png)

**Confusion matrices**

![PyTorch confusion matrix](results/pytorch_confusion_matrix.png)
![Keras confusion matrix](results/keras_confusion_matrix.png)

**Sample predictions** (green = correct, red = mistake)

![Sample predictions](results/sample_predictions.png)

## Running it

From the repository root:

```bash
# Train both models, compare, and write all artifacts to results/
/Users/bhargavachandu/IdeaProjects/portfolio/.venv/bin/python -m src.demo

# Run the tests (no download / no training required)
/Users/bhargavachandu/IdeaProjects/portfolio/.venv/bin/python -m pytest tests/ -q

# Train an individual model
/Users/bhargavachandu/IdeaProjects/portfolio/.venv/bin/python -m src.pytorch_cnn
/Users/bhargavachandu/IdeaProjects/portfolio/.venv/bin/python -m src.keras_cnn
```

The first run downloads MNIST (~11 MB) into `data/`. Subsequent runs reuse the cache.

## Project structure

```
mnist-image-classification/
├── src/
│   ├── __init__.py
│   ├── data.py          # MNIST download, normalization, framework-specific loaders
│   ├── pytorch_cnn.py   # PyTorch CNN + training loop (MPS/CPU)
│   ├── keras_cnn.py     # equivalent Keras CNN + training
│   ├── plotting.py      # training curves, confusion matrices, prediction grid
│   └── demo.py          # entry point: trains both, compares, saves everything
├── tests/
│   └── test_shapes.py   # normalization math + model shape/param checks
├── results/             # committed PNGs + metrics.json
├── data/                # MNIST cache (gitignored)
├── requirements.txt
├── README.md
├── DOCUMENTATION.md
└── LICENSE
```

## Tech stack

Python · PyTorch 2.8 (Apple MPS) · torchvision · TensorFlow 2.20 / Keras 3.10 · scikit-learn · NumPy · Matplotlib · seaborn · pytest

## Using the real dataset

MNIST *is* the real dataset here and it downloads automatically — there is no synthetic fallback needed. If `torchvision`'s mirror is ever unreachable, the same files can be fetched manually and dropped into `data/MNIST/raw/`; the canonical source is Yann LeCun's page (http://yann.lecun.com/exdb/mnist/) or the mirror used by `torchvision.datasets.MNIST`.
