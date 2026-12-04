"""
results.py — Train 3 models on cleaned Bot-IoT and SAVE everything for the report.
Produces (in a results/ folder next to this script):
  - model_comparison.csv            table of accuracy / macro-F1 / weighted-F1
  - report_<model>.csv              per-class precision/recall/F1 for each model
  - comparison_macroF1.png          bar chart comparing the models
  - per_class_f1.png                grouped bars: F1 for each attack type per model
  - confusion_<model>.png           confusion-matrix heatmap for each model

Put next to botiot_clean.csv. Needs: pip install scikit-learn xgboost matplotlib
Run: python results.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # save figures without needing a screen
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, balanced_accuracy_score)

# ------------------------------------------------------------------ settings
TRAIN_ROWS = 300_000     # cap training rows (stratified) for speed; set None for all
OUTDIR = "results"
SEED = 42
# Okabe-Ito colourblind-safe palette (publication standard)
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"

os.makedirs(OUTDIR, exist_ok=True)

# 1. Load cleaned data; split into inputs (X) and answer (y).
df = pd.read_csv("botiot_clean.csv")
X = df.drop(columns=["category"])
y = df["category"]
labels = sorted(y.unique())

# 2. Split; test set stays at the real distribution.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED)

# optional: cap training size (keeps class mix) so 3 models train quickly
if TRAIN_ROWS and len(X_train) > TRAIN_ROWS:
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train, train_size=TRAIN_ROWS, stratify=y_train, random_state=SEED)
print(f"Training on {len(X_train):,} rows, testing on {len(X_test):,} rows")

# 3. Three models (XGBoost is optional — skipped cleanly if not installed).
models = {
    "LogisticRegression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")),
    "RandomForest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = make_pipeline(
        SimpleImputer(strategy="median"),
        XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.2,
                      tree_method="hist", random_state=SEED, n_jobs=-1,
                      eval_metric="mlogloss"))
except Exception:
    print("(xgboost not installed — running the other two models)")

# 4. Train, score, and save per-model report + confusion matrix.
rows = []
per_class_f1 = {}
code = {c: i for i, c in enumerate(labels)}          # XGBoost needs numeric y

for name, model in models.items():
    if name == "XGBoost":
        model.fit(X_train, y_train.map(code))
        pred = pd.Series(model.predict(X_test)).map({i: c for c, i in code.items()}).values
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    rows.append({"model": name,
                 "accuracy": accuracy_score(y_test, pred),
                 "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                 "macro_f1": f1_score(y_test, pred, average="macro"),
                 "weighted_f1": f1_score(y_test, pred, average="weighted")})

    rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
    pd.DataFrame(rep).transpose().round(3).to_csv(f"{OUTDIR}/report_{name}.csv")
    per_class_f1[name] = [rep[c]["f1-score"] for c in labels]

    # confusion matrix heatmap (counts)
    cm = confusion_matrix(y_test, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {name}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUTDIR}/confusion_{name}.png", dpi=150)
    plt.close(fig)

comp = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).round(4)
comp.to_csv(f"{OUTDIR}/model_comparison.csv", index=False)
print("\n", comp.to_string(index=False))

# --- helper: save any table as a clean PNG you can drop into the report ------
def save_table_png(table, path, title):
    fig, ax = plt.subplots(figsize=(1.8 * len(table.columns) + 1, 0.5 * len(table) + 1))
    ax.axis("off")
    ax.set_title(title, pad=12, fontsize=11)
    t = ax.table(cellText=table.values, colLabels=table.columns,
                 cellLoc="center", loc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
    for j in range(len(table.columns)):          # bold the header row
        t[0, j].set_text_props(weight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# model comparison as a table image
save_table_png(comp, f"{OUTDIR}/model_comparison_table.png", "Model comparison")

# per-class F1 as a table image (rows = attack type, columns = model)
pcf = pd.DataFrame(per_class_f1, index=labels).round(3).reset_index()
pcf = pcf.rename(columns={"index": "class"})
pcf.to_csv(f"{OUTDIR}/per_class_f1.csv", index=False)
save_table_png(pcf, f"{OUTDIR}/per_class_f1_table.png", "Per-class F1 by model")

# 5. Comparison bar chart (macro-F1 vs weighted-F1).
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(comp)); w = 0.38
ax.bar(x - w/2, comp["macro_f1"],    w, label="Macro F1",    color=BLUE)
ax.bar(x + w/2, comp["weighted_f1"], w, label="Weighted F1", color=ORANGE)
ax.set_xticks(x); ax.set_xticklabels(comp["model"])
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 score"); ax.set_title("Model comparison")
for i, (m, wt) in enumerate(zip(comp["macro_f1"], comp["weighted_f1"])):
    ax.text(i - w/2, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, wt + 0.01, f"{wt:.3f}", ha="center", fontsize=8)
# legend placed OUTSIDE the plot so it never covers a bar
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
fig.savefig(f"{OUTDIR}/comparison_macroF1.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 6. Per-class F1 grouped bars (shows which attack types are hard).
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(labels)); names = list(per_class_f1); w = 0.8 / len(names)
palette = [BLUE, ORANGE, GREEN]
for k, name in enumerate(names):
    ax.bar(x + k*w - 0.4 + w/2, per_class_f1[name], w, label=name, color=palette[k % 3])
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("F1 score"); ax.set_title("Per-class F1 by model")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
fig.savefig(f"{OUTDIR}/per_class_f1.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved tables + figures to ./{OUTDIR}/")
