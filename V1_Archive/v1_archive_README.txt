VERSION 1 ARCHIVE
=================
This folder holds the project's first full run: the Version 1 scripts and the
outputs they produced (in results\). It is kept as a record of how the project
developed.

The Version 1 scripts trained on different amounts of data (all training rows,
a 300,000-row sample and a 200,000-row sample), so their numbers cannot be
compared with each other or with the final results in the main folder. The
problems found in this run led to the final scripts: for example, XGBoost was
trained without class weighting while the other models were weighted, and the
SHAP sample (the first 2,000 test rows) almost certainly contained no Normal
or Theft flows.

These scripts are not meant to be run from here. They look for botiot_clean.csv
in this folder, which is not included.
