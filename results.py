"""
results.py: the main model comparison, saved as report-ready tables and charts.

What it does
  Trains the three models on the full training data, each with the imbalance
  approach chosen in shared.py (APPROACH), and grades them on the same test set.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python -u results.py 2>&1 | Tee-Object -FilePath results_log.txt

What it saves (in results/)
  model_comparison.csv / _table.png   imbalance handling, accuracy, balanced accuracy,
                                      macro-F1, weighted-F1, training time
  report_<model>.csv                  precision, recall and F1 per class
  confusion_<model>.csv / .png        confusion matrix: exact counts and a heatmap
  per_class_f1.csv / _table.png       F1 for each class (rows) and model (columns)
  per_class_f1.png                    bar chart of per-class F1
  comparison_macroF1.png              bar chart of macro-F1 and weighted-F1
"""
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import shared

OUTDIR = "results"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"

# How each model's imbalance handling is written in the comparison table
HANDLING = {
    "LogisticRegression": 'class_weight="balanced"',
    "RandomForest": 'class_weight="balanced_subsample"',
    "XGBoost": 'sample_weight="balanced"',
}

os.makedirs(OUTDIR, exist_ok=True)
for model_name, approach in shared.APPROACH.items():
    assert approach in ("weighted", "none"), \
        f"APPROACH for {model_name} in shared.py must be 'weighted' or 'none'"
print(f"Started {datetime.now():%Y-%m-%d %H:%M} | approaches: {shared.APPROACH}")


def save_confusion_png(matrix, class_names, model_name, path):
    """Draw the confusion matrix as a heatmap with the count in every cell."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {model_name}")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            count = matrix[row, column]
            if count > matrix.max() / 2:
                text_colour = "white"          # white text on dark cells
            else:
                text_colour = "black"
            ax.text(column, row, f"{count:,}", ha="center", va="center",
                    color=text_colour, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# STEP 1: Load the data and split it into training and test sets
# ----------------------------------------------------------------------
X, y, class_names = shared.load_data()
X_train, X_test, y_train, y_test = shared.split_data(X, y)
X_train, X_test = shared.fill_blanks(X_train, X_test)
print(f"Training on {len(X_train):,} rows, testing on {len(X_test):,} rows")


# ----------------------------------------------------------------------
# STEP 2: Train, grade and save each model
# ----------------------------------------------------------------------
comparison_rows = []
per_class_f1 = {}
for model_name, approach in shared.APPROACH.items():
    print(f"\nTraining {model_name} ({approach}) at {datetime.now():%H:%M} ...", flush=True)
    weighted = (approach == "weighted")
    model = shared.make_model(model_name, weighted)

    start = time.time()
    shared.train_model(model, model_name, X_train, y_train, weighted, class_names)
    seconds = time.time() - start

    predictions = shared.predict_classes(model, model_name, X_test, class_names)

    if weighted:
        handling = HANDLING[model_name]
    else:
        handling = "none"
    row = {"model": model_name, "imbalance_handling": handling}
    row.update(shared.score(y_test, predictions))
    row["train_seconds"] = round(seconds, 1)
    comparison_rows.append(row)
    print(f"      macro-F1 {row['macro_f1']:.4f} | trained in {seconds:.0f} s", flush=True)

    report = shared.save_report(y_test, predictions, f"{OUTDIR}/report_{model_name}.csv")
    per_class_f1[model_name] = [report[c]["f1-score"] for c in class_names]

    matrix = shared.save_confusion(y_test, predictions, class_names,
                                   f"{OUTDIR}/confusion_{model_name}.csv")
    save_confusion_png(matrix, class_names, model_name, f"{OUTDIR}/confusion_{model_name}.png")


# ----------------------------------------------------------------------
# STEP 3: Save the comparison tables (CSV and image)
# ----------------------------------------------------------------------
comparison = pd.DataFrame(comparison_rows)
comparison = comparison.sort_values("macro_f1", ascending=False).round(4)
comparison.to_csv(f"{OUTDIR}/model_comparison.csv", index=False)
print("\n", comparison.to_string(index=False))

score_columns = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
table = shared.format_numbers(comparison.drop(columns=["train_seconds"]), 4, score_columns)
shared.save_table_png(table, f"{OUTDIR}/model_comparison_table.png", "Model comparison")

f1_table = pd.DataFrame(per_class_f1, index=class_names).round(4)
f1_table = f1_table.reset_index().rename(columns={"index": "class"})
f1_table.to_csv(f"{OUTDIR}/per_class_f1.csv", index=False)
table = shared.format_numbers(f1_table, 3, list(per_class_f1))
shared.save_table_png(table, f"{OUTDIR}/per_class_f1_table.png", "Per-class F1 by model")


# ----------------------------------------------------------------------
# STEP 4: Bar chart of macro-F1 and weighted-F1 for each model
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
bar_width = 0.38
centres = np.arange(len(comparison))
ax.bar(centres - bar_width / 2, comparison["macro_f1"], bar_width,
       label="Macro F1", color=BLUE)
ax.bar(centres + bar_width / 2, comparison["weighted_f1"], bar_width,
       label="Weighted F1", color=ORANGE)
for i in range(len(comparison)):
    macro = comparison["macro_f1"].iloc[i]
    weighted_f1 = comparison["weighted_f1"].iloc[i]
    ax.text(i - bar_width / 2, macro + 0.01, f"{macro:.3f}", ha="center", fontsize=8)
    ax.text(i + bar_width / 2, weighted_f1 + 0.01, f"{weighted_f1:.3f}",
            ha="center", fontsize=8)
ax.set_xticks(centres)
ax.set_xticklabels(comparison["model"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1 score")
ax.set_title("Model comparison")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)   # outside the bars
fig.savefig(f"{OUTDIR}/comparison_macroF1.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ----------------------------------------------------------------------
# STEP 5: Bar chart of F1 per class (shows which attack types are hard)
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
model_names = list(per_class_f1)
bar_width = 0.8 / len(model_names)
centres = np.arange(len(class_names))
colours = [BLUE, ORANGE, GREEN]
for k, model_name in enumerate(model_names):
    positions = centres + k * bar_width - 0.4 + bar_width / 2
    ax.bar(positions, per_class_f1[model_name], bar_width,
           label=model_name, color=colours[k % 3])
ax.set_xticks(centres)
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("F1 score")
ax.set_title("Per-class F1 by model")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
fig.savefig(f"{OUTDIR}/per_class_f1.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved tables and charts -> {OUTDIR}/")
print(f"Finished {datetime.now():%Y-%m-%d %H:%M}")
