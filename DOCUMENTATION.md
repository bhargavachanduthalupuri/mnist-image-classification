# How it works — a plain-English deep dive

This document explains what the project actually does, and *why* each piece is
there. It assumes no prior machine-learning background.

---

## 1. The problem

We have small pictures of handwritten digits — each is a 28×28 grid of gray
pixels — and we want a program that looks at a picture and says which digit
(0–9) it is. That's **image classification**: input a picture, output one of ten
labels.

MNIST is the standard "hello world" dataset for this: 60,000 labelled images to
learn from (the *training set*) and 10,000 held-out images we never learn from,
used only to grade ourselves honestly (the *test set*).

---

## 2. Turning pixels into numbers the model likes

Each pixel is a whole number from 0 (black) to 255 (white). Neural networks
train much more smoothly when their inputs are small and centered around zero,
so `data.py` does two steps:

1. **Scale** every pixel to the range 0–1 (divide by 255).
2. **Standardize**: subtract the dataset's average pixel value (0.1307) and
   divide by its spread/standard deviation (0.3081).

After this, a typical pixel sits near zero with a spread of about one. These two
constants are famous, precomputed values for MNIST. Crucially, **both** the
PyTorch and Keras pipelines use the exact same normalization, so neither model
gets an unfair advantage — that's what makes the final comparison meaningful.

One small bookkeeping detail: PyTorch expects images shaped
`(batch, channel, height, width)` while TensorFlow/Keras expects
`(batch, height, width, channel)`. MNIST is grayscale so there's just one
channel; the loaders simply put it in the position each framework wants.

---

## 3. What a convolutional neural network (CNN) is

A plain neural network would flatten the image into a long list of 784 numbers
and lose all sense of *where* things are. A **convolutional** network keeps the
2-D layout and learns small pattern detectors called **filters**.

Think of a filter as a tiny 3×3 stencil that slides across the image. At each
position it checks "does the patch under me look like the thing I'm tuned for?"
— maybe a vertical edge, a curve, a corner. Sliding one filter across the whole
image produces a new grid (a *feature map*) that lights up wherever that pattern
appears. We use many filters per layer (32, then 64), so the network builds up a
vocabulary of shapes.

Stacking convolutional layers lets later layers combine simple patterns (edges)
into complex ones (loops, junctions) — which is exactly what distinguishes a 3
from an 8.

### The building blocks used here

Each convolutional block is **conv → batch-norm → ReLU**:

- **Conv** (the filters described above) finds patterns.
- **Batch-norm** re-centers and re-scales each layer's outputs during training.
  This keeps the numbers in a healthy range so training is faster and more
  stable — like continuously re-tuning the volume so nothing clips or fades.
- **ReLU** ("rectified linear unit") is the nonlinearity: it simply replaces
  negative values with zero. Without a nonlinearity, stacking layers would
  collapse into a single linear step and the network couldn't learn curved
  decision boundaries.

Between blocks we use:

- **Max-pooling (2×2)**: shrink the grid by half by keeping only the strongest
  response in each little 2×2 window. This makes the representation smaller,
  faster, and a bit robust to the digit being shifted a pixel or two.
- **Dropout**: during training, randomly switch off a fraction of the units
  (25% after conv blocks, 50% in the dense head). This stops the network from
  leaning too hard on any single feature and is our main defense against
  **overfitting** (memorizing the training set instead of learning to
  generalize).

### The full architecture

```
input 1×28×28
  → [Conv(→32) · BN · ReLU] ×2 → MaxPool → Dropout   # 28×28 → 14×14
  → [Conv(→64) · BN · ReLU] ×2 → MaxPool → Dropout   # 14×14 → 7×7
  → Flatten (64×7×7 = 3136 numbers)
  → Dense(128) · BN · ReLU · Dropout(0.5)
  → Dense(10)  → ten "scores" (logits), one per digit
```

The last layer outputs ten raw scores called **logits**. The predicted digit is
whichever score is highest.

---

## 4. How the model learns

Learning is repeated guess-and-correct:

1. **Forward pass** — feed a batch of images through the network to get its ten
   scores per image.
2. **Loss** — measure how wrong it is with **cross-entropy**, which compares the
   model's predicted probabilities (the logits after a softmax) against the true
   answer. It is small when the model is confidently right and large when it is
   confidently wrong.
3. **Backpropagation** — calculus (the chain rule) tells us, for every one of
   the model's weights, which direction would reduce the loss.
4. **Optimizer step** — **Adam** nudges each weight a little in that
   improving direction. Adam adapts the step size per weight using a running
   memory of recent gradients, which makes it fast and forgiving of the learning
   rate.

One sweep through all 60,000 training images is an **epoch**. We do three. After
each epoch we evaluate on the 10,000 test images to see how well the model
generalizes to data it never trained on.

Two details worth noting in the code:
- Dropout and batch-norm behave differently during training vs. evaluation, so
  the code explicitly switches the model between `train` and `eval` modes.
- Test evaluation runs with gradients turned off — we're only measuring, not
  learning, so there's no need to spend memory tracking derivatives.

---

## 5. Why build it twice (PyTorch *and* Keras)?

PyTorch and TensorFlow/Keras are the two dominant deep-learning frameworks.
They express the *same* ideas with different APIs. Implementing one identical
architecture in both — same layers, same optimizer, same data, same metrics —
demonstrates that the result is a property of the *model and data*, not of a
particular library. The final accuracy gap between them (~0.001) confirms this.

Practical differences you'll see in the code:

| | PyTorch | Keras |
|---|---|---|
| Model definition | subclass `nn.Module`, write `forward()` | stack layers in `Sequential` |
| Training loop | written by hand (`_run_epoch`) | one call to `model.fit(...)` |
| Image layout | channels-first `(N,1,28,28)` | channels-last `(N,28,28,1)` |
| Device | explicit `.to("mps")` | managed by TensorFlow |

---

## 6. What the outputs mean

`demo.py` saves everything to `results/`:

- **Training curves** — accuracy and loss per epoch for train vs. test. If the
  train line climbs while the test line stalls or dips, that's overfitting; here
  the two track closely, which is what we want.
- **Confusion matrices** — a 10×10 grid where cell (row *i*, col *j*) counts how
  often a true *i* was predicted as *j*. A near-perfect model is almost entirely
  diagonal; the few off-diagonal cells reveal the genuinely tricky pairs (e.g.
  4↔9, 3↔5).
- **Sample-predictions grid** — 25 test digits with the model's guess and the
  truth, colored green (correct) or red (wrong), so you can eyeball the kinds of
  mistakes it makes.
- **Accuracy comparison bar chart** — the two final test accuracies next to each
  other.
- **`metrics.json`** — the machine-readable summary (accuracy, loss, device,
  training time) that the README table is drawn from.

---

## 7. Making it faster or bigger

All the knobs live at the top of `pytorch_cnn.py` and `keras_cnn.py`:

- `EPOCHS` — more epochs → slightly higher accuracy, longer runtime.
- `SUBSET_TRAIN` / `SUBSET_TEST` — set to a number (e.g. 5000) to train on a
  slice of the data for a near-instant smoke test; leave `None` for the full
  dataset.
- `BATCH_SIZE`, `LEARNING_RATE` — standard tuning dials.

Because these are plain module constants, scaling the experiment up or down is a
one-line edit with no other code changes.
