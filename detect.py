"""
detect.py: use the trained IDS to classify network flows (the detector in action).

What it does
  Loads the saved model (results/ids_model.joblib, made by shap_chart.py) and
  labels each flow as DDoS, DoS, Normal, Reconnaissance or Theft. Anything that
  is not Normal raises an ALERT.

How to run (in the folder that holds botiot_clean.csv and shared.py)
  python detect.py                  Demo: picks 5 flows of each class from the
                                    test set (flows the model has never seen),
                                    saves them to results/demo_flows.csv and
                                    classifies them.
  python detect.py some_flows.csv   Classifies the flows in any CSV that has the
                                    32 feature columns. Extra columns are ignored;
                                    a "category" column, if present, is used to
                                    check the answers.

What it saves
  results/detections.csv   each flow's prediction, confidence and alert flag
"""
import sys

import joblib
import numpy as np
import pandas as pd

import shared

MODEL_FILE = "results/ids_model.joblib"
DEMO_PER_CLASS = 5            # demo flows per class


# ----------------------------------------------------------------------
# STEP 1: Load the detector (the trained model and the features it expects)
# ----------------------------------------------------------------------
detector = joblib.load(MODEL_FILE)
model = detector["model"]
features = detector["features"]
class_names = detector["labels"]
print(f"Loaded detector: {detector['model_name']} ({detector['approach']}), "
      f"expects {len(features)} features")


# ----------------------------------------------------------------------
# STEP 2: Get the flows to check
# ----------------------------------------------------------------------
if len(sys.argv) > 1:
    flows = pd.read_csv(sys.argv[1], low_memory=False)
    print(f"Read {len(flows):,} flows from {sys.argv[1]}")
else:
    # Demo: rebuild the same train/test split as the other scripts and pick
    # flows from the test part only, so the model has never seen them.
    X, y, _ = shared.load_data()
    _, X_test, _, y_test = shared.split_data(X, y)
    test = X_test.copy()
    test["category"] = y_test

    parts = []
    for class_name in sorted(test["category"].unique()):
        flows_of_class = test[test["category"] == class_name]
        how_many = min(DEMO_PER_CLASS, len(flows_of_class))
        parts.append(flows_of_class.sample(n=how_many, random_state=shared.SEED))
    flows = pd.concat(parts)
    flows = flows.sample(frac=1, random_state=shared.SEED)   # shuffle the order
    flows = flows.reset_index(drop=True)

    flows.to_csv("results/demo_flows.csv", index=False)
    print(f"Demo: {len(flows)} unseen test flows saved to results/demo_flows.csv")


# ----------------------------------------------------------------------
# STEP 3: Keep only the 32 features, in the order the model was trained on
# ----------------------------------------------------------------------
missing = [f for f in features if f not in flows.columns]
if missing:
    sys.exit(f"The input is missing {len(missing)} feature column(s): {missing}")

X = flows[features].replace([np.inf, -np.inf], np.nan)
if X.isna().any().any():
    print("Warning: the input has blank or infinite values; "
          "filling them with each column's median.")
    X = X.fillna(X.median())


# ----------------------------------------------------------------------
# STEP 4: Classify every flow
# ----------------------------------------------------------------------
probabilities = model.predict_proba(X)          # one column per class
best_column = probabilities.argmax(axis=1)      # the most likely class
predicted = [class_names[i] for i in best_column]
confidence = probabilities.max(axis=1)          # how sure the model is

alerts = []
for p in predicted:
    if p == "Normal":
        alerts.append("")
    else:
        alerts.append("ALERT")

output = pd.DataFrame({
    "predicted": predicted,
    "confidence": confidence.round(3),
    "alert": alerts,
})
if "category" in flows.columns:                 # the true answers are known: check them
    output["actual"] = flows["category"].values
    output["result"] = np.where(output["predicted"] == output["actual"], "correct", "WRONG")
output.index.name = "flow"
output.to_csv("results/detections.csv")


# ----------------------------------------------------------------------
# STEP 5: Print a summary
# ----------------------------------------------------------------------
print("\n" + output.head(30).to_string())
if len(output) > 30:
    print(f"... ({len(output) - 30:,} more rows in results/detections.csv)")

print(f"\n===== SUMMARY: {len(output):,} flows checked =====")
for class_name, count in output["predicted"].value_counts().items():
    print(f"  {class_name:15s} {count:,}")
print(f"Alerts raised (anything not Normal): {(output['alert'] == 'ALERT').sum():,}")
if "actual" in output.columns:
    n_correct = (output["result"] == "correct").sum()
    print(f"Correct: {n_correct:,} of {len(output):,} ({n_correct / len(output):.1%})")
print("Saved -> results/detections.csv")
