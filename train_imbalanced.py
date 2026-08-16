"""
Handling Imbalanced & Messy Real-World Data
Dataset: Simulated Credit Card Fraud dataset.

NOTE ON DATASET:
The original task asks for Kaggle's "Credit Card Fraud Detection" dataset.
This dataset (~150MB, ~285,000 transactions, only 0.17% fraud) requires a
Kaggle account + API key to download. To keep this project fully
reproducible for anyone (no login/API key needed), we generate a synthetic
dataset with sklearn.datasets.make_classification that mimics the SAME
structure as the real Kaggle dataset:
    - Same extreme imbalance (~99.8% normal vs ~0.2% fraud)
    - Same type of features (anonymized numeric features, like the PCA
      features V1-V28 in the real dataset, plus Amount)
    - Same modeling challenge (rare positive class)

If you have the real Kaggle CSV, you can swap it in — just replace the
`load_data()` function to read creditcard.csv, keeping the 'Class' column
name, and everything else in this script works unchanged.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42

# ---------------------------------------------------------
# 1. Load / Generate Dataset
# ---------------------------------------------------------
def load_data():
    X, y = make_classification(
        n_samples=50000,
        n_features=20,
        n_informative=10,
        n_redundant=4,
        n_clusters_per_class=1,
        weights=[0.998, 0.002],   # ~0.2% fraud, matches real Kaggle dataset ratio
        flip_y=0.0005,
        class_sep=1.4,
        random_state=RANDOM_STATE,
    )
    cols = [f"V{i+1}" for i in range(X.shape[1] - 1)] + ["Amount"]
    df = pd.DataFrame(X, columns=cols)
    df["Amount"] = np.abs(df["Amount"]) * 250   # make "Amount" look like real money values
    df["Class"] = y
    return df

df = load_data()
X = df.drop(columns=["Class"])
y = df["Class"]

print(f"Total transactions: {len(df)}")
print(f"Fraud cases: {y.sum()} ({y.mean()*100:.3f}%)")
print(f"Normal cases: {(y==0).sum()} ({(1-y.mean())*100:.3f}%)")

# ---------------------------------------------------------
# 2. Visualize Class Balance
# ---------------------------------------------------------
plt.figure(figsize=(6, 5))
counts = y.value_counts().sort_index()
bars = plt.bar(["Normal (0)", "Fraud (1)"], counts.values, color=["steelblue", "crimson"])
plt.title("Class Balance: Normal vs Fraud Transactions")
plt.ylabel("Number of Transactions")
for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, val, f"{val}\n({val/len(y)*100:.2f}%)",
              ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig("results/class_balance.png", dpi=150)
plt.close()
print("Saved: results/class_balance.png")

# ---------------------------------------------------------
# 3. Train/Test Split (stratified to preserve ratio in both sets)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------
# 4. BEFORE: Baseline model on imbalanced data (no correction)
# ---------------------------------------------------------
baseline_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
baseline_model.fit(X_train, y_train)
y_pred_baseline = baseline_model.predict(X_test)

# ---------------------------------------------------------
# 5. AFTER (Technique 1): class_weight='balanced'
# ---------------------------------------------------------
weighted_model = LogisticRegression(
    max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
)
weighted_model.fit(X_train, y_train)
y_pred_weighted = weighted_model.predict(X_test)

# ---------------------------------------------------------
# 6. AFTER (Technique 2): SMOTE oversampling (only on training data!)
# ---------------------------------------------------------
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\nBefore SMOTE - training class counts:\n{y_train.value_counts()}")
print(f"After SMOTE  - training class counts:\n{pd.Series(y_train_smote).value_counts()}")

smote_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
smote_model.fit(X_train_smote, y_train_smote)
y_pred_smote = smote_model.predict(X_test)

# ---------------------------------------------------------
# 7. Compare Precision / Recall / F1 / Accuracy - Before vs After
# ---------------------------------------------------------
def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Fraud)": precision_score(y_true, y_pred, zero_division=0),
        "Recall (Fraud)": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score (Fraud)": f1_score(y_true, y_pred, zero_division=0),
    }

results = {
    "Baseline (Imbalanced, no fix)": get_metrics(y_test, y_pred_baseline),
    "class_weight='balanced'": get_metrics(y_test, y_pred_weighted),
    "SMOTE Oversampling": get_metrics(y_test, y_pred_smote),
}

results_df = pd.DataFrame(results).T.round(4)
results_df.index.name = "Approach"
print("\n=== Before vs After Comparison ===")
print(results_df)
results_df.to_csv("results/comparison_table.csv")

# ---------------------------------------------------------
# 8. Confusion matrices (baseline vs SMOTE) for the README
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, preds, title in zip(
    axes, [y_pred_baseline, y_pred_smote], ["Baseline (No Fix)", "After SMOTE"]
):
    cm = confusion_matrix(y_test, preds)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Fraud"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Fraud"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=12)
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=150)
plt.close()
print("Saved: results/confusion_matrices.png")

print("\nSaved: results/comparison_table.csv")
print("\nClassification report (SMOTE model):")
print(classification_report(y_test, y_pred_smote, target_names=["Normal", "Fraud"]))
