"""
model_botiot_balanced.py: the class-imbalance experiment.

What it does
  Trains each of the 3 models in 4 different ways (12 runs in total) and grades
  every run on the same test set, so the results can be compared fairly.

  The 4 ways of handling class imbalance:
    none      No balancing. The original training data; every row counts equally.
    weighted  Class weighting. The original training data, but rows of rare
              classes count for more (the "balanced" formula).
    under     Under-sampling only. Big classes are cut down to TARGET rows;
              small classes are kept as they are. No synthetic rows.
    smote     Under-sampling + SMOTE. The same cut-down data, then the small
              classes are filled up to TARGET rows with synthetic SMOTE rows.

  Comparing "under" with "smote" shows the effect of the synthetic rows alone.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python -u model_botiot_balanced.py 2>&1 | Tee-Object -FilePath experiment_log.txt

What it saves (in results/imbalance/)
  imbalance_comparison.csv             all 12 runs (saved again after every run)
  grid_macro_f1.csv / .png             macro-F1 as a model x approach table
  grid_balanced_accuracy.csv / .png    balanced accuracy as a model x approach table
  macro_f1_by_approach.png             bar chart of the macro-F1 table
  report_<model>_<approach>.csv        precision, recall and F1 per class (12 files)
  confusion_<model>_<approach>.csv     confusion matrix, exact counts (12 files)
  predictions_<model>_<approach>.npz   test-set predictions and probabilities (12 files)
  test_labels.npz                      the true test labels and the class names
  balanced_training_set.csv            the SMOTE training set; is_synthetic = 1 marks
                                       a row created by SMOTE
"""
import os
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

import shared

TARGET = 50_000                      # rows per class after under-sampling / SMOTE
OUTDIR = "results/imbalance"
APPROACH_NAMES = {
    "none": "No balancing",
    "weighted": "Class weighting",
    "under": "Under-sampling only",
    "smote": "Under-sampling + SMOTE",
}

os.makedirs(OUTDIR, exist_ok=True)
print(f"Started {datetime.now():%Y-%m-%d %H:%M}")


# ----------------------------------------------------------------------
# STEP 1: Load the data and split it into training and test sets
# ----------------------------------------------------------------------
# The split happens first, so the test set keeps the real, imbalanced class mix
# and never contains resampled or synthetic rows.
X, y, class_names = shared.load_data()
X_train, X_test, y_train, y_test = shared.split_data(X, y)
X_train, X_test = shared.fill_blanks(X_train, X_test)

# Save the true test labels (as numbers, with the class names to decode them)
class_number = {c: i for i, c in enumerate(class_names)}
np.savez_compressed(f"{OUTDIR}/test_labels.npz",
                    y_true=y_test.map(class_number).values.astype(np.int8),
                    class_names=np.array(class_names))


# ----------------------------------------------------------------------
# STEP 2: Build the two resampled training sets
# ----------------------------------------------------------------------
rows_per_class = Counter(y_train)
print("Training rows per class:", dict(rows_per_class))

under_target = {}            # big classes cut down to TARGET; small classes unchanged
smote_target = {}            # every class filled up to TARGET
for class_name, count in rows_per_class.items():
    under_target[class_name] = min(count, TARGET)
    smote_target[class_name] = TARGET

# "under": under-sampling only (real rows, no synthetic data)
undersampler = RandomUnderSampler(sampling_strategy=under_target, random_state=shared.SEED)
X_under, y_under = undersampler.fit_resample(X_train, y_train)
print("Under-sampled set:      ", dict(Counter(y_under)))

# "smote": the same under-sampling, then SMOTE fills the small classes up to TARGET
under_then_smote = Pipeline([
    ("under", RandomUnderSampler(sampling_strategy=under_target, random_state=shared.SEED)),
    ("smote", SMOTE(sampling_strategy=smote_target, k_neighbors=5, random_state=shared.SEED)),
])
X_smote, y_smote = under_then_smote.fit_resample(X_train, y_train)
print("SMOTE training set:     ", dict(Counter(y_smote)))

# Safety check: the SMOTE set must start with exactly the under-sampled rows,
# so "under" and "smote" differ only by the synthetic rows added after them.
n_real_rows = len(X_under)
assert np.allclose(np.asarray(X_smote)[:n_real_rows], np.asarray(X_under)), \
    "The under-sampled rows do not match the start of the SMOTE set"

training_sets = {
    "none": (X_train, y_train),
    "weighted": (X_train, y_train),
    "under": (X_under, pd.Series(np.asarray(y_under))),
    "smote": (X_smote, pd.Series(np.asarray(y_smote))),
}


# ----------------------------------------------------------------------
# STEP 3: Train and grade all 12 combinations
# ----------------------------------------------------------------------
def run_one(model_name, approach):
    """Train one model with one approach, grade it, and save everything about it."""
    X_tr, y_tr = training_sets[approach]
    weighted = (approach == "weighted")
    model = shared.make_model(model_name, weighted)

    start = time.time()
    shared.train_model(model, model_name, X_tr, y_tr, weighted, class_names)
    seconds = time.time() - start

    predictions = shared.predict_classes(model, model_name, X_test, class_names)
    probabilities = model.predict_proba(X_test)        # one column per class

    tag = f"{model_name}_{approach}"
    shared.save_report(y_test, predictions, f"{OUTDIR}/report_{tag}.csv")
    shared.save_confusion(y_test, predictions, class_names, f"{OUTDIR}/confusion_{tag}.csv")
    np.savez_compressed(f"{OUTDIR}/predictions_{tag}.npz",
                        y_pred=pd.Series(predictions).map(class_number).values.astype(np.int8),
                        proba=probabilities.astype(np.float32))

    # Logistic Regression only: how many iterations it needed (the limit is 2000)
    if model_name == "LogisticRegression":
        lr_iterations = int(np.max(model[-1].n_iter_))
    else:
        lr_iterations = None

    row = {
        "model": model_name,
        "approach": APPROACH_NAMES[approach],
        "training_rows": len(X_tr),
        "train_seconds": round(seconds, 1),
        "lr_iterations": lr_iterations,
    }
    row.update(shared.score(y_test, predictions))
    return row


all_rows = []
run_number = 0
for model_name in shared.MODELS:
    for approach in APPROACH_NAMES:
        run_number += 1
        print(f"\n[{run_number}/12] {model_name} / {APPROACH_NAMES[approach]} "
              f"({datetime.now():%H:%M}) ...", flush=True)
        row = run_one(model_name, approach)
        all_rows.append(row)

        # Save after every run, so a crash late on never loses the earlier results
        pd.DataFrame(all_rows).round(4).to_csv(f"{OUTDIR}/imbalance_comparison.csv",
                                               index=False)
        print(f"      macro-F1 {row['macro_f1']:.4f} | balanced accuracy "
              f"{row['balanced_accuracy']:.4f} | trained in {row['train_seconds']:.0f} s",
              flush=True)


# ----------------------------------------------------------------------
# STEP 4: Summary tables (model x approach) and a bar chart
# ----------------------------------------------------------------------
comparison = pd.DataFrame(all_rows).round(4)
column_order = list(APPROACH_NAMES.values())

grid_f1 = comparison.pivot(index="model", columns="approach", values="macro_f1")
grid_f1 = grid_f1[column_order]
grid_ba = comparison.pivot(index="model", columns="approach", values="balanced_accuracy")
grid_ba = grid_ba[column_order]

grid_f1.to_csv(f"{OUTDIR}/grid_macro_f1.csv")
grid_ba.to_csv(f"{OUTDIR}/grid_balanced_accuracy.csv")
print("\n===== MACRO-F1 (rows = model, columns = approach) =====")
print(grid_f1.to_string())
print("\n===== BALANCED ACCURACY =====")
print(grid_ba.to_string())

shared.save_table_png(shared.format_numbers(grid_f1, 4).reset_index(),
                      f"{OUTDIR}/grid_macro_f1.png",
                      "Macro-F1 by model and imbalance approach")
shared.save_table_png(shared.format_numbers(grid_ba, 4).reset_index(),
                      f"{OUTDIR}/grid_balanced_accuracy.png",
                      "Balanced accuracy by model and imbalance approach")

# Bar chart: one group of 4 bars per model, one bar per approach
fig, ax = plt.subplots(figsize=(9, 4.5))
bar_width = 0.2
group_centres = np.arange(len(grid_f1))
for i, approach_name in enumerate(column_order):
    positions = group_centres + (i - 1.5) * bar_width
    values = grid_f1[approach_name].values
    ax.bar(positions, values, bar_width, label=approach_name, color=shared.COLOURS[i])
    for position, value in zip(positions, values):
        ax.text(position, value + 0.01, f"{value:.3f}", ha="center", fontsize=7)
ax.set_xticks(group_centres)
ax.set_xticklabels(grid_f1.index)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Macro-F1")
ax.set_title("Macro-F1 by model and imbalance approach")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)   # outside the bars
fig.savefig(f"{OUTDIR}/macro_f1_by_approach.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved results, tables and chart -> {OUTDIR}/")


# ----------------------------------------------------------------------
# STEP 5: Save the SMOTE training set, marking which rows SMOTE created
# ----------------------------------------------------------------------
# The real (under-sampled) rows come first, so every row after them is synthetic.
balanced = pd.DataFrame(np.asarray(X_smote), columns=X.columns)
balanced["category"] = np.asarray(y_smote)
balanced["is_synthetic"] = (np.arange(len(balanced)) >= n_real_rows).astype(int)

summary = balanced.groupby("category")["is_synthetic"].agg(["size", "sum"])
summary.columns = ["total_rows", "synthetic_rows"]
summary["real_rows"] = summary["total_rows"] - summary["synthetic_rows"]

# Safety check: the real rows per class must match what under-sampling kept
assert summary["real_rows"].to_dict() == under_target, "Real/synthetic labelling check failed"

balanced.to_csv(f"{OUTDIR}/balanced_training_set.csv", index=False)
print("\nReal vs synthetic rows in the SMOTE training set:")
print(summary[["real_rows", "synthetic_rows", "total_rows"]].to_string())
print(f"Saved -> {OUTDIR}/balanced_training_set.csv")
print(f"Finished {datetime.now():%Y-%m-%d %H:%M}")
