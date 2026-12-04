"""
shap_chart.py — Explain WHICH features the model uses, and save the model.
Produces (in the results/ folder next to this script):
  - shap_feature_importance.png   bar chart ranking the most influential features
  - ids_model.joblib              the trained model saved as the "product"

Put next to botiot_clean.csv. Needs: pip install scikit-learn shap matplotlib joblib
Run: python shap_chart.py
"""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

TRAIN_ROWS = 200_000     # cap training rows for speed; set None for all
EXPLAIN_ROWS = 2_000     # how many test rows SHAP looks at (keep small — SHAP is slow)
OUTDIR = "results"
SEED = 42
os.makedirs(OUTDIR, exist_ok=True)

# 1. Load cleaned data; split into inputs (X) and answer (y).
df = pd.read_csv("botiot_clean.csv")
X = df.drop(columns=["category"])
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED)

if TRAIN_ROWS and len(X_train) > TRAIN_ROWS:
    X_train, _, y_train, _ = train_test_split(
        X_train, y_train, train_size=TRAIN_ROWS, stratify=y_train, random_state=SEED)

# 2. Fill blanks, then train the Random Forest.
imp = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imp.fit_transform(X_train), columns=X.columns)
X_test  = pd.DataFrame(imp.transform(X_test),  columns=X.columns)

print("Training the model...")
model = RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)
model.fit(X_train, y_train)

# 3. Save the trained model — this is the "product" you can reuse/demo.
joblib.dump({"model": model, "features": list(X.columns)},
            f"{OUTDIR}/ids_model.joblib")
print(f"Saved model -> {OUTDIR}/ids_model.joblib")

# 4. Run SHAP on a small sample of test rows (looking at all of them is too slow).
print(f"Explaining {EXPLAIN_ROWS} test rows with SHAP (this can take a minute)...")
sample = X_test.iloc[:EXPLAIN_ROWS]
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(sample)

# 5. Bar chart: average impact of each feature (ranked most to least important).
plt.figure()
shap.summary_plot(shap_values, sample, plot_type="bar", show=False, max_display=15,
                  class_names=list(model.classes_))   # label bars DDoS, DoS... not Class 0, 1...
plt.title("SHAP: most influential features")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/shap_feature_importance.png", dpi=150)
plt.close()
print(f"Saved chart -> {OUTDIR}/shap_feature_importance.png")
