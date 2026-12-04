"""
clean_botiot.py: turn the four raw Bot-IoT files into one clean file for modelling.

What it does
  Merges the four Bot-IoT 5% subset files, reports what is in them, removes the
  13 columns that would leak the answer or identify the lab machines, and saves
  the 32 numeric features plus the class label. Every column decision is printed,
  so the output doubles as a record of the data preparation.

How to run
  Put this script in the same folder as the four files
  UNSW_2018_IoT_Botnet_Full5pc_1.csv to UNSW_2018_IoT_Botnet_Full5pc_4.csv, then:
      python clean_botiot.py
  It looks for the files next to itself, so it works from any terminal folder.

What it saves
  botiot_clean.csv   (in the same folder) 3,668,522 rows: 32 features + category
  It also prints the sizes of the 75/25 train/test split the other scripts use.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
BASE = Path(__file__).resolve().parent                          # the folder this script is in
INPUT_GLOB = str(BASE / "UNSW_2018_IoT_Botnet_Full5pc_*.csv")   # the four raw files
OUT_CSV = BASE / "botiot_clean.csv"
LABEL_COL = "category"          # the column we predict (5 classes)
SAMPLE_FRAC = 1.0               # 1.0 keeps every row; a smaller value (e.g. 0.3) is faster
TEST_SIZE = 0.25
SEED = 42

# Columns to remove, grouped by the reason. Only those present in the files are dropped.
LABEL_LEAKS = ["attack", "subcategory"]           # other forms of the label itself
IDENTIFIERS = ["pkSeqID", "seq", "saddr", "daddr", "sport", "dport",
               "smac", "dmac", "soui", "doui", "sco", "dco"]   # who and where, not behaviour
TIMESTAMPS = ["stime", "ltime"]                   # when: ties rows to the capture session
STRING_DUPES = ["flgs", "proto", "state"]         # text copies of the *_number columns we keep


def main():
    # ------------------------------------------------------------------
    # STEP 1: Load the four files and stack them into one table
    # ------------------------------------------------------------------
    # The files are sorted so they always load in the same order, which keeps
    # the row order (and therefore the train/test split) the same on every run.
    files = sorted(glob.glob(INPUT_GLOB))
    if not files:
        raise FileNotFoundError(
            f"No files matched:\n    {INPUT_GLOB}\n"
            f"Put this script in the same folder as the four "
            f"UNSW_2018_IoT_Botnet_Full5pc_*.csv files.")
    print(f"[1] Loading {len(files)} file(s):")
    for f in files:
        print("    -", Path(f).name)
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files],
                   ignore_index=True)
    print(f"    merged shape: {df.shape}")

    # ------------------------------------------------------------------
    # STEP 2: Look at the data before changing anything
    # ------------------------------------------------------------------
    print("\n[2] Inspection")
    print("    columns:", df.columns.tolist())
    print("\n    class balance (category):")
    print(df[LABEL_COL].value_counts().to_string())
    n_inf = int(np.isinf(df.select_dtypes("number")).sum().sum())   # infinite cells
    n_nan = int(df.isna().sum().sum())                               # blank cells
    print(f"\n    inf cells: {n_inf}   NaN cells: {n_nan}")

    # ------------------------------------------------------------------
    # STEP 3: Remove the leaking and identifying columns
    # ------------------------------------------------------------------
    to_drop = LABEL_LEAKS + IDENTIFIERS + TIMESTAMPS + STRING_DUPES
    present = [c for c in to_drop if c in df.columns]
    df = df.drop(columns=present)
    print(f"\n[3] Dropped {len(present)} leak/identifier columns: {present}")

    # ------------------------------------------------------------------
    # STEP 4: Turn any infinite values into blanks
    # ------------------------------------------------------------------
    # Rate columns can overflow to infinity in some captures; ours had none.
    # The modelling scripts fill any blanks with medians learned from the
    # training data only (shared.fill_blanks).
    df = df.replace([np.inf, -np.inf], np.nan)
    print(f"[4] Converted inf -> NaN  (now {int(df.isna().sum().sum())} NaN cells; "
          f"we median-impute these inside the model pipeline, not here, so the "
          f"median is learned from the training fold only)")

    # ------------------------------------------------------------------
    # STEP 5: Separate the features (numbers only) from the label
    # ------------------------------------------------------------------
    y = df[LABEL_COL].astype(str)
    X = df.drop(columns=[LABEL_COL]).select_dtypes(include=[np.number])
    print(f"\n[5] Features kept ({X.shape[1]}): {list(X.columns)}")
    # Any text column that survived step 3 is dropped here by the numbers-only filter
    leftover = set(df.columns) - set(X.columns) - {LABEL_COL}
    if leftover:
        print(f"    (non-numeric columns auto-dropped: {sorted(leftover)})")

    # ------------------------------------------------------------------
    # STEP 6: Preview the stratified train/test split
    # ------------------------------------------------------------------
    # Only the sizes are printed. Each modelling script repeats exactly this
    # split (same test size, same stratify, same seed) on botiot_clean.csv.
    if SAMPLE_FRAC < 1.0:
        X, _, y, _ = train_test_split(X, y, train_size=SAMPLE_FRAC,
                                      stratify=y, random_state=SEED)
        print(f"\n[6] Stratified subsample to {SAMPLE_FRAC:.0%}: {len(X):,} rows")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    print(f"    train: {X_tr.shape}   test: {X_te.shape}")
    print("    stratify=y keeps the rare classes (e.g. Normal) present in both splits")

    # ------------------------------------------------------------------
    # STEP 7: Save the features and the label as botiot_clean.csv
    # ------------------------------------------------------------------
    clean = X.copy()
    clean[LABEL_COL] = y.values
    clean.to_csv(OUT_CSV, index=False)
    print(f"\nSaved cleaned data -> {OUT_CSV.name}  ({clean.shape[0]:,} rows, "
          f"{clean.shape[1]} cols incl. label)")
    print("Next: feed this file to the modelling step, or reuse X_tr/X_te/y_tr/y_te.")
    return X_tr, X_te, y_tr, y_te


if __name__ == "__main__":
    main()
