# Handling Imbalanced & Messy Real-World Data

Real-world classification problems (fraud, disease, churn) almost never have
balanced classes. This project shows what happens when you ignore that fact,
and how to fix it.

## Dataset note

The task asks for Kaggle's **Credit Card Fraud Detection** dataset
(~285,000 transactions, only 0.17% fraud). That dataset requires a Kaggle
account + API key and is too large to download in this environment, so this
project generates a **synthetic dataset with `sklearn.make_classification`**
that mirrors the real dataset's key challenge: **50,000 transactions, only
~0.22% fraud** — nearly the same extreme imbalance ratio as the real Kaggle
data, with anonymized numeric features (`V1`...`V19`) and an `Amount` column,
just like the original. If you have the real `creditcard.csv`, you can drop
it in and change the `load_data()` function to read it — the rest of the
pipeline (balancing, training, comparison) works unchanged.

## How to run

```bash
pip install -r requirements.txt
python train_imbalanced.py
```

Outputs are saved as:
- `class_balance.png` — bar chart of class distribution
- `confusion_matrices.png` — baseline vs SMOTE side-by-side
- `comparison_table.csv` — full metrics before/after

## Class Balance

![Class Balance](class_balance.png)

Out of 50,000 simulated transactions, only **112 (0.22%)** are fraud. This
is the same order of imbalance seen in the real Kaggle dataset (0.17% fraud).

## Why "Accuracy" Would Be a Misleading Metric Here

If a model simply predicted "Normal" for every single transaction, it would
be **99.78% accurate** while catching **zero fraud cases** — the exact
problem the business actually cares about. With classes this imbalanced,
accuracy mostly measures how well the model predicts the majority class, and
tells you almost nothing about whether it can detect the rare, important
minority class (fraud). This is why **Precision, Recall, and F1-score on the
fraud class** are the metrics that actually matter here — especially Recall,
since a missed fraud case is usually far more costly to a business than a
false alarm.

## Before vs After Comparison

| Approach | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) |
|---|---|---|---|---|
| Baseline (Imbalanced, no fix) | 0.9995 | 1.0000 | 0.7727 | 0.8718 |
| `class_weight='balanced'` | 0.9775 | 0.0788 | 0.8636 | 0.1445 |
| SMOTE Oversampling | 0.9883 | 0.1429 | 0.8636 | 0.2452 |

**Confusion matrices (Baseline vs SMOTE):**

![Confusion Matrices](confusion_matrices.png)

### What actually happened

- The **baseline** model (trained directly on imbalanced data) looks great
  on accuracy (99.95%) but **missed 5 out of 22 fraud cases** in the test
  set — it was biased toward predicting "Normal" because that's 99.78% of
  what it saw during training.
- After applying **SMOTE** (which synthetically generates new minority-class
  samples so the training set has a 50/50 class balance) and **class
  weighting** (which penalizes the model more heavily for misclassifying the
  rare fraud class), **recall improved** — the SMOTE model caught 19 out of
  22 fraud cases, missing only 3.
- The trade-off: **precision dropped** — the balanced models flag many more
  normal transactions as suspicious (114 false alarms with SMOTE, vs 0 for
  the baseline). In a real fraud system this is usually an acceptable
  trade-off, since a false alarm can be manually reviewed, but a missed
  fraud case is money lost outright — but the "right" balance point always
  depends on the actual business cost of false positives vs false negatives.

## Techniques Used

1. **`class_weight='balanced'`** (scikit-learn) — automatically re-weights
   the loss function so misclassifying the minority class is penalized more,
   without changing the actual data.
2. **SMOTE** (`imbalanced-learn`) — Synthetic Minority Oversampling
   Technique. Instead of just duplicating existing fraud examples, it
   creates new synthetic fraud samples by interpolating between existing
   minority-class neighbors, applied **only to the training set** (never to
   the test set, to avoid data leakage).

## Files

```
imbalanced-data-handling/
├── train_imbalanced.py
├── requirements.txt
├── README.md
├── class_balance.png
├── confusion_matrices.png
└── comparison_table.csv
```
