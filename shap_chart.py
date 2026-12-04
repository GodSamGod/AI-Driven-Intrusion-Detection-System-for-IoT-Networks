"""
shap_chart.py: train and save the final detector, and explain it with SHAP.

What it does
  Trains the final model (FINAL_MODEL and FINAL_APPROACH in shared.py) on the
  full training data, saves it as the detector, and uses SHAP to show which
  features drive its decisions. The flows explained include every class.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python -u shap_chart.py 2>&1 | Tee-Object -FilePath shap_log.txt

What it saves (in results/)
  ids_model.joblib                  the trained model (used by detect.py)
  shap_feature_importance.png       top 15 features overall, split by class
  shap_<class>.png                  one chart per class: how each feature pushes
                                    predictions towards or away from that class
  shap_top_features_by_class.csv    for each class, the average feature impact on
                                    flows that really belong to that class
  shap_values.npz                   the raw SHAP values, so more SHAP charts can be
                                    drawn later without retraining
"""
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

import shared

EXPLAIN_PER_CLASS = 400     # test flows explained per class (all of a class if it has
                            # fewer: all 20 Theft and all 119 Normal flows)
OUTDIR = "results"

os.makedirs(OUTDIR, exist_ok=True)
print(f"Started {datetime.now():%Y-%m-%d %H:%M} | "
      f"{shared.FINAL_MODEL} ({shared.FINAL_APPROACH})")


# ----------------------------------------------------------------------
# STEP 1: Load the data and split it into training and test sets
# ----------------------------------------------------------------------
X, y, class_names = shared.load_data()
X_train, X_test, y_train, y_test = shared.split_data(X, y)
X_train, X_test = shared.fill_blanks(X_train, X_test)
y_test = y_test.reset_index(drop=True)          # line up with X_test's row numbers


# ----------------------------------------------------------------------
# STEP 2: Train the final model and save it
# ----------------------------------------------------------------------
print(f"Training the model on {len(X_train):,} rows...", flush=True)
weighted = (shared.FINAL_APPROACH == "weighted")
model = shared.make_model(shared.FINAL_MODEL, weighted)
shared.train_model(model, shared.FINAL_MODEL, X_train, y_train, weighted, class_names)

detector = {
    "model": model,
    "features": list(X.columns),        # the 32 features, in training order
    "labels": class_names,              # class names, in the model's output order
    "model_name": shared.FINAL_MODEL,
    "approach": shared.FINAL_APPROACH,
}
joblib.dump(detector, f"{OUTDIR}/ids_model.joblib", compress=3)   # compressed: smaller file
print(f"Saved model -> {OUTDIR}/ids_model.joblib")


# ----------------------------------------------------------------------
# STEP 3: Choose the flows to explain (up to EXPLAIN_PER_CLASS of each class)
# ----------------------------------------------------------------------
# Taking flows from every class makes sure the rare classes (Normal, Theft)
# are really included.
parts = []
for class_name in class_names:
    flows_of_class = X_test[y_test == class_name]
    how_many = min(EXPLAIN_PER_CLASS, len(flows_of_class))
    parts.append(flows_of_class.sample(n=how_many, random_state=shared.SEED))
sample = pd.concat(parts)
sample_labels = y_test.loc[sample.index].values
print("Flows explained per class:", pd.Series(sample_labels).value_counts().to_dict())


# ----------------------------------------------------------------------
# STEP 4: Run SHAP (one value per flow, per feature, per class)
# ----------------------------------------------------------------------
print(f"Explaining {len(sample):,} flows with SHAP (this can take several minutes)...",
      flush=True)
shap_values = shap.TreeExplainer(model).shap_values(sample)
if isinstance(shap_values, list):
    # older SHAP versions give one array per class; stack them into one array
    shap_values = np.stack(shap_values, axis=-1)
shap_values = np.asarray(shap_values)          # shape: (flows, features, classes)

np.savez_compressed(f"{OUTDIR}/shap_values.npz",
                    shap_values=shap_values.astype(np.float32),
                    sample=sample.values.astype(np.float32),
                    sample_labels=sample_labels,
                    feature_names=np.array(X.columns),
                    class_names=np.array(class_names))


# ----------------------------------------------------------------------
# STEP 5: Overall chart (average impact of each feature, split by class)
# ----------------------------------------------------------------------
values_per_class = [shap_values[:, :, k] for k in range(len(class_names))]
plt.figure()
shap.summary_plot(values_per_class, sample, plot_type="bar", show=False,
                  max_display=15, class_names=class_names)
plt.title("SHAP: most influential features")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/shap_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------------------
# STEP 6: One chart per class
# ----------------------------------------------------------------------
# Each dot is a flow. Red = high feature value, blue = low.
# Dots on the right push the prediction towards that class.
for k, class_name in enumerate(class_names):
    plt.figure()
    shap.summary_plot(shap_values[:, :, k], sample, show=False, max_display=15)
    plt.title(f"SHAP: what drives predictions of {class_name}")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/shap_{class_name}.png", dpi=150, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# STEP 7: Table of each class's most important features
# ----------------------------------------------------------------------
# For each class: the average size of each feature's SHAP value, measured on the
# flows that really belong to that class (how the model recognises that class).
table = pd.DataFrame(index=X.columns)
for k, class_name in enumerate(class_names):
    values_for_class = shap_values[sample_labels == class_name, :, k]
    table[class_name] = np.abs(values_for_class).mean(axis=0)

# Most important features overall at the top
table = table.loc[table.sum(axis=1).sort_values(ascending=False).index].round(5)
table.to_csv(f"{OUTDIR}/shap_top_features_by_class.csv", index_label="feature")

print("\nTop 3 features for each class (on flows of that class):")
for class_name in class_names:
    top_three = table[class_name].sort_values(ascending=False).index[:3]
    print(f"  {class_name:15s} {', '.join(top_three)}")

print(f"\nSaved SHAP charts, table and values -> {OUTDIR}/")
print(f"Finished {datetime.now():%Y-%m-%d %H:%M}")
