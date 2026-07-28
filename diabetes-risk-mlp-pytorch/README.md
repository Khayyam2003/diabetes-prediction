# Diabetes Risk Prediction — Neural Network from Scratch

A small PyTorch feed-forward network built and tuned from the ground up on a binary
classification problem (diabetes diagnosis from 8 clinical measurements), with a
logistic regression baseline for comparison.

This was a first-neural-network exercise: pick a problem, split the data three ways,
preprocess, build and train an MLP, tune it deliberately (one change at a time, with
results logged), and evaluate once — honestly — on a held-out test set.

## TL;DR

The tuned network and the logistic regression baseline land on **identical test
accuracy (69.3%)**, and both predict "no diabetes" for every single test example.
That's not a bug — it's what a quick correlation / mutual information check up front
would have predicted. See [What actually happened](#what-actually-happened) below.
That finding, plus a clean overfitting demonstration and its fix, is the actual
deliverable of this project — not a leaderboard number.

## Dataset

`data/diabetes.csv` — 1,000 rows, 8 numeric features (`Pregnancies`, `Glucose`,
`BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`),
binary target `Diagnosis` (~30.6% positive). Modeled on the classic Pima Indians
Diabetes dataset structure, but this particular CSV (pulled from Kaggle) appears to be
synthetically generated — no missing values, unusually clean float precision, and a
few physically-impossible values (negative ages).

## Project structure

```
diabetes-risk-mlp-pytorch/
├── data/
│   └── diabetes.csv
├── notebooks/
│   └── diabetes_neural_network.ipynb   # full, executed, end-to-end workflow
├── results/
│   ├── experiment_log.csv              # every tuning run: config -> outcome
│   ├── final_test_metrics.csv          # NN vs. logistic regression vs. majority baseline
│   ├── loss_curve.png                  # final model: train/val loss + early-stop point
│   ├── confusion_matrices.png          # NN vs. logistic regression, side by side
│   └── final_model_weights.pt          # trained weights for the final MLP
├── requirements.txt
└── README.md
```

Open `notebooks/diabetes_neural_network.ipynb` for the full walkthrough — it's already
executed, so all outputs, plots, and tables are visible without re-running anything.

## Method

**Split:** 70% train / 15% validation / 15% test, stratified on the label. The scaler
is fit on train only; the test set is touched exactly once, at the very end.

**Preprocessing:** `StandardScaler` (zero mean, unit variance) on all 8 features,
fit on train statistics only. No missing values or categorical columns in this
dataset, so that's the whole preprocessing pipeline.

**Baseline:** `sklearn.linear_model.LogisticRegression`, same train/scale pipeline,
evaluated on the same validation and test splits as the network.

**Architecture:** a configurable MLP class — a stack of `Linear -> ReLU (-> Dropout)`
blocks ending in a single raw logit, paired with `BCEWithLogitsLoss` (fused
sigmoid + binary cross-entropy — never apply sigmoid separately before this loss).
Started with a single hidden layer of 16 units per "start simple," widened during
tuning to check whether extra capacity actually helped (it didn't — see below).

**Optimizer:** Adam, starting at `lr=1e-3`, the standard reach-for-it-first default.

**Training loop:** the usual five steps per batch — zero grad, forward, loss,
backward, step — with train/validation loss recorded every epoch.

## Tuning — what was tried

Every run below is logged in full in `results/experiment_log.csv`. Summary:

| What was varied | Range tried | Takeaway |
|---|---|---|
| Learning rate | 1.0 → 0.0001 | `1.0` barely learns (steps too big, bounces around a flat loss). `0.01` fits training data fastest but has the worst train/val gap. `~1e-3` is the most balanced. |
| Hidden layers / width | `[8]` → `[64,32,16]` | Training accuracy climbs to **100%** as capacity increases; validation accuracy **drops** from ~0.68 to ~0.55. Textbook overfitting — more parameters than ~700 training rows can support, with no real signal to spend that capacity on. |
| Batch size | 8 → 128 | Smaller effect than LR or architecture. Smaller batches → noisier gradients, slightly larger train/val gap. Settled on 32. |
| Epochs / early stopping | up to 250, no regularization | Validation loss bottoms out within the first ~10 epochs, then climbs steadily while training loss goes to ~0. Early stopping (patience=20 on val loss) would have — and in the final model, does — completely avoid this. |
| Regularization | dropout 0.3 / 0.5, weight decay 1e-3 / 1e-2, combinations | Dropout 0.5 or weight decay 1e-2 pulls the `[64,32,16]` net's training accuracy back down from 100% to roughly train/val parity — it stops active memorization, even though it can't manufacture signal that isn't there. |

**Final configuration:** hidden layers `[16, 8]`, dropout `0.4`, Adam `lr=1e-3`,
weight decay `1e-4`, batch size 32, up to 200 epochs with early stopping
(patience 20 on validation loss, best weights restored).

## Results

Evaluated once, on the held-out test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Neural Network (MLP `[16,8]`, dropout 0.4) | 0.693 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.693 | 0.000 | 0.000 | 0.000 |
| Majority-class baseline (always predict "no diabetes") | 0.693 | — | — | — |

Both trained models produce **the exact same confusion matrix** — every positive
case in the test set gets classified as negative. See
`results/confusion_matrices.png`.

## What actually happened

Before any of the tuning above, a quick correlation and mutual-information check
against the label (in the notebook, §2) showed every feature within ±0.06 Pearson
correlation of zero, and mutual information at noise level across the board
(max ≈ 0.009 nats). **No feature in this file has a detectable linear or non-linear
relationship with the diagnosis label.**

Given that, the loss-minimizing strategy for any classifier — linear or not — is to
just always predict the majority class, which is exactly the ~69.3% ceiling every
configuration converged toward, however it was tuned. The tied result between the
neural network and logistic regression isn't a coincidence or a training failure;
it's the expected outcome once you know there's nothing there to learn.

This lines up with the brief's own framing that a baseline beating (or tying) the
neural network is "a genuinely useful finding, not a failure." The genuinely useful
parts of this exercise ended up being:

1. **The overfitting demo** (`[64,32,16]`, 250 epochs, no regularization) — solid,
   reproducible evidence that unchecked capacity on small tabular data actively hurts,
   and that dropout / weight decay / early stopping aren't optional extras.
2. **The lesson to check for signal before tuning against it** — a one-minute
   correlation/MI pass would have set expectations correctly before a full afternoon
   of hyperparameter sweeps.

If picked up again, next step would be swapping in the original (non-synthetic) Pima
Indians Diabetes dataset, which has known real relationships between features like
`Glucose` and the outcome, and treating this file specifically as a pipeline stress
test rather than a real modeling target.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/diabetes_neural_network.ipynb
```

CPU only — nothing here needs a GPU; the whole notebook runs in well under a minute.
