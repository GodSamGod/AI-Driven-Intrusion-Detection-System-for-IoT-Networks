"""
cross_validate.py: 5-fold stratified cross-validation of the final setup.

Why
  One train/test split tests on only 20 Theft and 119 Normal flows, so the
  rare-class scores are fragile (one missed theft = 5 points of recall).
  Cross-validation splits ALL the data into 5 parts ("folds") with the same class
  mix. Each model is trained 5 times, each time tested on a different fold, so
  every one of the 3,668,522 flows (all 79 Theft and 477 Normal) is tested exactly
  once. We report the average and the spread of each score across the 5 folds.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python -u cross_validate.py 2>&1 | Tee-Object -FilePath cv_log.txt
  This is slow: 15 trainings on about 2.9 million rows each.
  The imbalance approach for each model comes from APPROACH in shared.py.

What it saves (in results/cv/)
  cv_folds.csv               every model and fold: accuracy, balanced accuracy,
                             macro-F1, weighted-F1, F1 per class, training time
                             (saved again after every fold)
  cv_summary.csv             mean and standard deviation per model and score
  cv_confusion_<model>.csv   confusion matrix of all 5 folds' predictions together
                             (every flow, tested once)
  cv_report_<model>.csv      precision, recall and F1 per class on those predictions
"""
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

import shared

N_FOLDS = 5
OUTDIR = "results/cv"

os.makedirs(OUTDIR, exist_ok=True)
print(f"Started {datetime.now():%Y-%m-%d %H:%M} | {N_FOLDS} folds | {shared.APPROACH}")


# ----------------------------------------------------------------------
# STEP 1: Load the data and make the 5 folds
# ----------------------------------------------------------------------
X, y, class_names = shared.load_data()
print("All flows per class:", y.value_counts().to_dict())

# The same 5 folds are used for every model
splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=shared.SEED)
folds = list(splitter.split(X, y))


# ----------------------------------------------------------------------
# STEP 2: Cross-validate each model
# ----------------------------------------------------------------------
fold_rows = []
for model_name, approach in shared.APPROACH.items():
    weighted = (approach == "weighted")
    all_predictions = np.empty(len(y), dtype=object)   # filled in fold by fold

    for fold_number, (train_rows, test_rows) in enumerate(folds, start=1):
        print(f"\n{model_name} ({approach}) fold {fold_number}/{N_FOLDS} "
              f"at {datetime.now():%H:%M} ...", flush=True)
        X_tr = X.iloc[train_rows]
        y_tr = y.iloc[train_rows]
        X_te = X.iloc[test_rows]
        y_te = y.iloc[test_rows]
        # Blanks are filled with medians learned from this fold's training rows only
        X_tr, X_te = shared.fill_blanks(X_tr, X_te)

        model = shared.make_model(model_name, weighted)
        start = time.time()
        shared.train_model(model, model_name, X_tr, y_tr, weighted, class_names)
        seconds = time.time() - start

        predictions = shared.predict_classes(model, model_name, X_te, class_names)
        all_predictions[test_rows] = predictions

        row = {"model": model_name, "approach": approach, "fold": fold_number,
               "test_rows": len(test_rows)}
        row.update(shared.score(y_te, predictions))
        f1_per_class = f1_score(y_te, predictions, labels=class_names,
                                average=None, zero_division=0)
        for class_name, value in zip(class_names, f1_per_class):
            row[f"f1_{class_name}"] = value
        row["train_seconds"] = round(seconds, 1)
        fold_rows.append(row)

        # Save after every fold, so a crash never loses the earlier folds
        pd.DataFrame(fold_rows).round(4).to_csv(f"{OUTDIR}/cv_folds.csv", index=False)
        print(f"      macro-F1 {row['macro_f1']:.4f} | Theft F1 {row['f1_Theft']:.4f} | "
              f"Normal F1 {row['f1_Normal']:.4f} | trained in {seconds:.0f} s", flush=True)

    # Every flow has now been tested once: score all the predictions together
    shared.save_confusion(y, all_predictions, class_names,
                          f"{OUTDIR}/cv_confusion_{model_name}.csv")
    shared.save_report(y, all_predictions, f"{OUTDIR}/cv_report_{model_name}.csv")


# ----------------------------------------------------------------------
# STEP 3: Summary (mean and standard deviation of every score across the folds)
# ----------------------------------------------------------------------
folds_table = pd.DataFrame(fold_rows)
not_scores = ["model", "approach", "fold", "test_rows", "train_seconds"]
score_columns = [c for c in folds_table.columns if c not in not_scores]

summary = folds_table.groupby(["model", "approach"])[score_columns].agg(["mean", "std"])
summary = summary.round(4)
# Give the columns simple names such as "macro_f1_mean" and "macro_f1_std"
summary.columns = [f"{score}_{statistic}" for score, statistic in summary.columns]
summary.to_csv(f"{OUTDIR}/cv_summary.csv")

print("\n===== MEAN (STANDARD DEVIATION) ACROSS FOLDS =====")
for (model_name, approach), r in summary.iterrows():
    print(f"{model_name:20s} macro-F1 {r['macro_f1_mean']:.4f} ({r['macro_f1_std']:.4f}) | "
          f"Theft F1 {r['f1_Theft_mean']:.4f} ({r['f1_Theft_std']:.4f}) | "
          f"Normal F1 {r['f1_Normal_mean']:.4f} ({r['f1_Normal_std']:.4f})")
print(f"\nSaved -> {OUTDIR}/")
print(f"Finished {datetime.now():%Y-%m-%d %H:%M}")
