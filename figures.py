"""
figures.py: three extra figures for the report.

What it does
  Draws figures from results you already have. No model is trained.
    1. A bar chart of how many flows each class has (the class imbalance).
    2. The cross-validation results, as a table and as a bar chart.
    3. A diagram of the project, from the raw data to the detector.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python figures.py
  Run it after cross_validate.py has finished. It takes about a minute.

What it saves (in results/figures/)
  class_distribution.png / .csv   flows per class, with percentages
  cv_summary_table.png / .csv     cross-validation scores: mean ± standard deviation
  cv_per_class_f1.png             F1 for each class and model across the 5 folds
  pipeline.png                    diagram of the project
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import shared

OUTDIR = "results/figures"
CV_SUMMARY = "results/cv/cv_summary.csv"
CV_FOLDS = "results/cv/cv_folds.csv"

# Each model keeps the colour it has in the results.py charts
MODEL_COLOURS = {
    "LogisticRegression": "#0072B2",
    "RandomForest": "#E69F00",
    "XGBoost": "#009E73",
}
APPROACH_TEXT = {"weighted": "Class weighting", "none": "None"}

os.makedirs(OUTDIR, exist_ok=True)


# ----------------------------------------------------------------------
# STEP 1: Bar chart of flows per class
# ----------------------------------------------------------------------
# Read only the class column, which is much faster than reading the whole file
labels = pd.read_csv(shared.DATA_FILE, usecols=[shared.LABEL])[shared.LABEL]
n_flows = len(labels)
# nrows=0 reads only the header; every column except the label is a feature
n_features = len(pd.read_csv(shared.DATA_FILE, nrows=0).columns) - 1

counts = labels.value_counts()                  # biggest class first
percent = counts / n_flows * 100
class_names = sorted(counts.index)              # alphabetical, as in the other scripts

distribution = pd.DataFrame({"flows": counts, "percent": percent.round(4)})
distribution.index.name = "class"
distribution.to_csv(f"{OUTDIR}/class_distribution.csv")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(counts.index, counts.values, color=shared.COLOURS[0], width=0.6)

# Log scale: each step up the axis is 10 times bigger. On a normal scale the
# Normal (477) and Theft (79) bars would be too small to see.
ax.set_yscale("log")
ax.set_ylim(10, counts.max() * 8)

# Write the count and percentage above each bar
for i, class_name in enumerate(counts.index):
    count = counts[class_name]
    share = percent[class_name]
    if share >= 1:
        share_text = f"{share:.1f}%"
    else:
        share_text = f"{share:.3f}%"           # small classes need more decimals
    ax.text(i, count * 1.4, f"{count:,}\n({share_text})", ha="center", fontsize=8)

ax.set_ylabel("Number of flows (log scale)")
ax.set_title(f"Flows per class in the Bot-IoT 5% subset ({n_flows:,} flows)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/class_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved class_distribution.png / .csv")


# ----------------------------------------------------------------------
# STEP 2: Cross-validation table
# ----------------------------------------------------------------------
summary = pd.read_csv(CV_SUMMARY)
summary = summary.sort_values("macro_f1_mean", ascending=False)   # best model first


def mean_and_spread(row, score):
    """Write a score as "mean ± standard deviation", for example 0.9966 ± 0.0032."""
    mean = row[score + "_mean"]
    spread = row[score + "_std"]
    return f"{mean:.4f} ± {spread:.4f}"


table_rows = []
for _, row in summary.iterrows():
    table_rows.append({
        "Model": row["model"],
        "Imbalance handling": APPROACH_TEXT[row["approach"]],
        "Macro-F1": mean_and_spread(row, "macro_f1"),
        "Balanced accuracy": mean_and_spread(row, "balanced_accuracy"),
        "Theft F1": mean_and_spread(row, "f1_Theft"),
        "Normal F1": mean_and_spread(row, "f1_Normal"),
    })
table = pd.DataFrame(table_rows)

# "utf-8-sig" makes Excel show the ± sign properly
table.to_csv(f"{OUTDIR}/cv_summary_table.csv", index=False, encoding="utf-8-sig")
shared.save_table_png(table, f"{OUTDIR}/cv_summary_table.png",
                      "5-fold cross-validation: mean ± standard deviation across folds")
print("Saved cv_summary_table.png / .csv")


# ----------------------------------------------------------------------
# STEP 3: Cross-validation chart (F1 per class, with spread bars)
# ----------------------------------------------------------------------
folds = pd.read_csv(CV_FOLDS)
model_names = list(summary["model"])            # best model first

fig, ax = plt.subplots(figsize=(8, 4.5))
bar_width = 0.8 / len(model_names)
centres = np.arange(len(class_names))

for k, model_name in enumerate(model_names):
    model_folds = folds[folds["model"] == model_name]

    means = []
    below = []          # length of the black line below each bar
    above = []          # length of the black line above each bar
    for class_name in class_names:
        mean = model_folds[f"f1_{class_name}"].mean()
        spread = model_folds[f"f1_{class_name}"].std()
        means.append(mean)
        below.append(spread)
        above.append(min(spread, 1 - mean))     # an F1 score cannot go above 1

    positions = centres + k * bar_width - 0.4 + bar_width / 2
    ax.bar(positions, means, bar_width, yerr=[below, above], capsize=3,
           label=model_name, color=MODEL_COLOURS[model_name],
           error_kw={"elinewidth": 1, "ecolor": "#333333"})

ax.set_xticks(centres)
ax.set_xticklabels(class_names)
ax.set_ylim(0, 1.08)
ax.set_ylabel("F1 score (mean of 5 folds)")
ax.set_title("5-fold cross-validation: F1 per class (black bars: ± one standard deviation)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)   # outside the bars
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.savefig(f"{OUTDIR}/cv_per_class_f1.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved cv_per_class_f1.png")


# ----------------------------------------------------------------------
# STEP 4: Pipeline diagram
# ----------------------------------------------------------------------
# The drawing area is 9 units wide and 9.4 units tall, with (0, 0) at the
# bottom left. Every box is placed by the position of its centre.
BLUE_EDGE = "#0072B2"
ORANGE_EDGE = "#E69F00"            # orange marks the detector itself


def draw_box(ax, x, y, width, height, title, detail, edge_colour):
    """Draw a rounded box centred on (x, y): a bold title with smaller text under it."""
    box = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                         boxstyle="round,pad=0.02,rounding_size=0.15",
                         facecolor="#F2F7FC", edgecolor=edge_colour, linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, y + 0.17, title, ha="center", va="center", fontsize=10, weight="bold")
    ax.text(x, y - 0.2, detail, ha="center", va="center", fontsize=8, color="#333333")


def draw_arrow(ax, x_from, y_from, x_to, y_to):
    """Draw an arrow from (x_from, y_from) to (x_to, y_to)."""
    ax.annotate("", xy=(x_to, y_to), xytext=(x_from, y_from),
                arrowprops={"arrowstyle": "-|>", "color": "#555555", "lw": 1.3})


fig, ax = plt.subplots(figsize=(9, 9))
ax.set_xlim(0, 9)
ax.set_ylim(0, 9.4)
ax.axis("off")

# Top part: four wide boxes in a column, joined by arrows
centre_x = 4.5
wide_width = 6.2
wide_height = 0.95
column = [
    (8.6, "Bot-IoT dataset (5% subset)",
     f"4 CSV files merged: {n_flows:,} network flows, 5 classes"),
    (7.3, "Cleaning  (clean_botiot.py)",
     f"13 identifier and label-leaking columns removed; {n_features} numeric features kept"),
    (6.0, "Stratified train/test split",
     "75% training, 25% test; same class mix in both; fixed random seed"),
    (4.7, "Imbalance experiment  (model_botiot_balanced.py)",
     "3 models x 4 approaches = 12 runs; best approach chosen per model"),
]
for y, title, detail in column:
    draw_box(ax, centre_x, y, wide_width, wide_height, title, detail, BLUE_EDGE)

for i in range(len(column) - 1):
    upper_y = column[i][0]
    lower_y = column[i + 1][0]
    draw_arrow(ax, centre_x, upper_y - wide_height / 2, centre_x, lower_y + wide_height / 2)

# Middle row: three steps that all use the approaches chosen in the experiment
row_y = 3.0
small_width = 2.75
small_height = 1.15
experiment_bottom = column[-1][0] - wide_height / 2
row = [
    (1.55, "Model comparison", "results.py\n3 models on the test set", BLUE_EDGE),
    (4.5, "Cross-validation", "cross_validate.py\n5 folds, every flow tested once", BLUE_EDGE),
    (7.45, "Final detector + SHAP",
     f"shap_chart.py\n{shared.FINAL_MODEL} ({shared.FINAL_APPROACH}), saved", ORANGE_EDGE),
]
for x, title, detail, edge in row:
    draw_box(ax, x, row_y, small_width, small_height, title, detail, edge)
    draw_arrow(ax, centre_x, experiment_bottom, x, row_y + small_height / 2)

# Bottom: the detector in use, under the "Final detector" box
detect_x = 7.45
detect_y = 1.15
draw_box(ax, detect_x, detect_y, small_width, wide_height, "Detection  (detect.py)",
         "classifies new flows;\nALERT for anything not Normal", ORANGE_EDGE)
draw_arrow(ax, detect_x, row_y - small_height / 2, detect_x, detect_y + wide_height / 2)

ax.set_title("Project pipeline: from raw data to a working detector", fontsize=12, pad=4)
fig.savefig(f"{OUTDIR}/pipeline.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved pipeline.png")
print(f"\nAll figures saved -> {OUTDIR}/")
