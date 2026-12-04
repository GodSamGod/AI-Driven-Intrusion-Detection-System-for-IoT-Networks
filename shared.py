"""
shared.py: settings and code used by every script.

Keeping these in one file guarantees that every script uses exactly the same
data split, the same model settings and the same imbalance choices.
You never run this file yourself; the other scripts import it.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # draw charts straight to files (no window needed)
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from xgboost import XGBClassifier


# ======================================================================
# CHOICES TO MAKE AFTER THE EXPERIMENT (model_botiot_balanced.py)
# ======================================================================
# How each model handles class imbalance in results.py and cross_validate.py:
#   "weighted" = class weighting      "none" = no balancing
APPROACH = {
    "LogisticRegression": "none",
    "RandomForest": "weighted",
    "XGBoost": "weighted",
}

# The model that is saved as the final detector and explained with SHAP
FINAL_MODEL = "XGBoost"          # "RandomForest" or "XGBoost"
FINAL_APPROACH = "weighted"      # "weighted" or "none"


# ======================================================================
# FIXED SETTINGS (the same in every script)
# ======================================================================
DATA_FILE = "botiot_clean.csv"
LABEL = "category"               # the column we predict
TEST_SIZE = 0.25                 # 25% of the data is kept back for testing
SEED = 42                        # makes every random step repeatable
MODELS = ["LogisticRegression", "RandomForest", "XGBoost"]
COLOURS = ["#0072B2", "#E69F00", "#56B4E9", "#009E73"]   # colourblind-safe


# ======================================================================
# DATA
# ======================================================================
def load_data():
    """Load botiot_clean.csv. Returns the features (X), labels (y) and class names."""
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=[LABEL])
    y = df[LABEL]
    class_names = sorted(y.unique())
    return X, y, class_names


def split_data(X, y):
    """Split into 75% training and 25% test, keeping the class mix the same in both."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def fill_blanks(X_train, X_test):
    """Fill any blank cells with the median of the training data.
    Our data has no blanks, so this changes nothing; it is a safeguard."""
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
    return X_train, X_test


# ======================================================================
# MODELS
# ======================================================================
def make_model(name, weighted):
    """Create one of the three models.
    weighted=True switches on class weighting. (XGBoost has no class_weight
    setting, so it receives its weights during training instead; see train_model.)"""
    if name == "LogisticRegression":
        if weighted:
            class_weight = "balanced"
        else:
            class_weight = None
        # Logistic Regression needs the features on a common scale,
        # so a StandardScaler runs first.
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight=class_weight))

    if name == "RandomForest":
        if weighted:
            class_weight = "balanced_subsample"
        else:
            class_weight = None
        return RandomForestClassifier(n_estimators=200, class_weight=class_weight,
                                      random_state=SEED, n_jobs=-1)

    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.2,
                             tree_method="hist", eval_metric="mlogloss",
                             random_state=SEED, n_jobs=-1)

    raise ValueError(f"Unknown model: {name}")


def train_model(model, name, X_train, y_train, weighted, class_names):
    """Train a model on the training data.
    XGBoost needs two extra steps:
      - its labels must be numbers (0, 1, 2, ...) instead of class names;
      - class weighting is given as one weight per training row, using the same
        "balanced" formula as the other models."""
    if name != "XGBoost":
        model.fit(X_train, y_train)
        return model

    class_number = {c: i for i, c in enumerate(class_names)}
    y_numbers = y_train.map(class_number)
    if weighted:
        row_weights = compute_sample_weight("balanced", y_train)
        model.fit(X_train, y_numbers, sample_weight=row_weights)
    else:
        model.fit(X_train, y_numbers)
    return model


def predict_classes(model, name, X, class_names):
    """Predict a class name for every row of X."""
    predictions = model.predict(X)
    if name == "XGBoost":
        # XGBoost answers with numbers; turn them back into class names
        predictions = [class_names[number] for number in predictions]
    return pd.Series(predictions).values


# ======================================================================
# SCORES AND SAVING
# ======================================================================
def score(y_true, y_pred):
    """The four headline scores used throughout the project."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def save_report(y_true, y_pred, path):
    """Save precision, recall and F1 for every class as a CSV (4 decimal places)."""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().round(4).to_csv(path)
    return report


def save_confusion(y_true, y_pred, class_names, path):
    """Save the confusion matrix (exact counts) as a CSV.
    Rows are the true classes; columns are the predicted classes."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    table = pd.DataFrame(matrix,
                         index=[f"true_{c}" for c in class_names],
                         columns=[f"pred_{c}" for c in class_names])
    table.to_csv(path)
    return matrix


def format_numbers(table, decimals, columns=None):
    """Return a copy of a table with numbers written to a fixed number of decimal
    places (so 0.813 shows as 0.8130). Formats every column unless columns are given."""
    table = table.copy()
    if columns is None:
        columns = table.columns
    for column in columns:
        table[column] = table[column].map(lambda value: f"{value:.{decimals}f}")
    return table


def save_table_png(table, path, title):
    """Save a table as a clean image, ready to paste into the report."""
    fig, ax = plt.subplots(figsize=(1.8 * len(table.columns) + 1, 0.5 * len(table) + 1))
    ax.axis("off")
    ax.set_title(title, pad=12, fontsize=11)
    drawn = ax.table(cellText=table.values, colLabels=table.columns,
                     cellLoc="center", loc="center")
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(9)
    drawn.scale(1, 1.5)
    drawn.auto_set_column_width(col=list(range(len(table.columns))))   # fit the text
    for column in range(len(table.columns)):
        drawn[0, column].set_text_props(weight="bold")                  # bold header
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
