"""
model_botiot_balanced.py: Train models on cleaned Bot-IoT, WITHOUT vs WITH SMOTE.
Uses a sensible balancing target so it runs fast and is easy to defend:
  - huge classes (DDoS, DoS) are trimmed DOWN to a cap,
  - tiny classes (Normal, Theft) are lifted UP by SMOTE,
  everything meeting in the middle at TARGET rows per class.
Put next to botiot_clean.csv. Needs: pip install scikit-learn imbalanced-learn

Saves (in a results/ folder):
  - smote_comparison.csv         accuracy / balanced accuracy / macro-F1 / weighted-F1,
                                 WITHOUT vs WITH SMOTE
  - smote_report_without.csv     per-class precision/recall/F1 (original training data)
  - smote_report_with.csv        per-class precision/recall/F1 (balanced training data)
  - balanced_training_set.csv    the balanced training data itself, with an
                                 is_synthetic column (1 = row created by SMOTE)
"""
import os
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, f1_score,
                             accuracy_score, balanced_accuracy_score)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

TARGET = 50_000   # rows per class after balancing (training set only)
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

# 1. Load cleaned data; split into inputs (X) and answer (y).
df = pd.read_csv("botiot_clean.csv")
X = df.drop(columns=["category"])
y = df["category"]

# 2. Split FIRST. The test set stays at the real, imbalanced distribution.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

# SMOTE needs complete rows, so fill blanks (learned on training data only).
imp = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imp.fit_transform(X_train), columns=X.columns)
X_test  = pd.DataFrame(imp.transform(X_test),  columns=X.columns)

# 3. Balance the TRAINING set to TARGET per class:
#    - under-sample any class above TARGET (down to TARGET)
#    - then SMOTE any class below TARGET (up to TARGET)
counts = Counter(y_train)
under = {c: min(n, TARGET) for c, n in counts.items()}          # trim big classes
over  = {c: TARGET for c in counts}                              # lift all to TARGET
balance = Pipeline([
    ("under", RandomUnderSampler(sampling_strategy=under, random_state=42)),
    ("smote", SMOTE(sampling_strategy=over, k_neighbors=5, random_state=42)),
])
print("Before balancing:", dict(counts))
X_bal, y_bal = balance.fit_resample(X_train, y_train)
print("After  balancing:", dict(Counter(y_bal)))

# 4. Train the SAME model two ways; grade both on the SAME real test set.
#    Each run prints its scorecard and saves its per-class report as a CSV.
def train_and_score(X_tr, y_tr, label, tag):
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_test)
    macro = f1_score(y_test, pred, average='macro')
    print(f"\n===== {label} =====")
    print("Macro F1:", round(macro, 3))
    print(classification_report(y_test, pred))
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().round(4).to_csv(f"{OUTDIR}/smote_report_{tag}.csv")
    return {"training_data": label,
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "macro_f1": macro,
            "weighted_f1": f1_score(y_test, pred, average="weighted")}

rows = [train_and_score(X_train, y_train, "WITHOUT SMOTE (original training data)", "without"),
        train_and_score(X_bal,   y_bal,   "WITH SMOTE (balanced training data)",    "with")]

# 5. Save the before/after comparison as a table.
pd.DataFrame(rows).round(4).to_csv(f"{OUTDIR}/smote_comparison.csv", index=False)
print(f"\nSaved -> {OUTDIR}/smote_comparison.csv, "
      f"smote_report_without.csv, smote_report_with.csv")

# 6. Save the balanced training set, marking which rows SMOTE created.
#    SMOTE keeps the real (under-sampled) rows first and adds its synthetic rows
#    after them, so every row past the real ones is synthetic.
n_real = sum(under.values())                    # rows left after under-sampling
balanced = pd.DataFrame(np.asarray(X_bal), columns=X.columns)
balanced["category"] = np.asarray(y_bal)
balanced["is_synthetic"] = (np.arange(len(balanced)) >= n_real).astype(int)

summary = balanced.groupby("category")["is_synthetic"].agg(["size", "sum"])
summary.columns = ["total_rows", "synthetic_rows"]
summary["real_rows"] = summary["total_rows"] - summary["synthetic_rows"]
# safety check: real rows per class must match what under-sampling kept
assert summary["real_rows"].to_dict() == under, "real/synthetic labelling check failed"

balanced.to_csv(f"{OUTDIR}/balanced_training_set.csv", index=False)
print("\nReal vs synthetic rows in the balanced training set:")
print(summary[["real_rows", "synthetic_rows", "total_rows"]].to_string())
print(f"Saved -> {OUTDIR}/balanced_training_set.csv")
