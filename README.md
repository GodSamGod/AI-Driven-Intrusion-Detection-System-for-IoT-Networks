# AI-Driven Intrusion Detection System for IoT Networks

A machine-learning intrusion detection system (IDS) that labels IoT network flows as Normal or as one of four attack types: DDoS, DoS, Reconnaissance and Theft. It is trained and tested on the Bot-IoT dataset from UNSW Canberra.

Group project for CMP-7037A Network Security and IoT, University of East Anglia, 2026-27.

Authors: Sambuddho Sulgay, Rizwan Basha, Sunena Shrestha, Khushi Aryal

## Results

The final detector is XGBoost with class weighting. The headline score is macro-F1, which gives every class equal weight. Accuracy hides the rare classes here: Normal and Theft together are 0.015% of the data.

5-fold cross-validation, where all 3,668,522 flows are tested once:

| Model | Imbalance handling | Macro-F1 (mean ± sd) | Theft F1 | Normal F1 |
|---|---|---|---|---|
| XGBoost | class weighting | 0.9966 ± 0.0032 | 0.9935 | 0.9896 |
| Random Forest | class weighting | 0.9917 ± 0.0054 | 0.9669 | 0.9917 |
| Logistic Regression | none | 0.9138 ± 0.0242 | 0.7669 | 0.9008 |

Single test split (25% of the data, 917,131 flows): XGBoost 0.9948, Random Forest 0.9878, Logistic Regression 0.8511.

What we found:

- In the imbalance experiment (3 models x 4 approaches), class weighting helped XGBoost the most, lifting its macro-F1 from 0.9586 to 0.9948. Random Forest scored about 0.987 with every approach.
- SMOTE never beat plain under-sampling for any model. The two training sets differ only by the synthetic rows, so the synthetic rows themselves did not help.
- Across all five folds, XGBoost caught 78 of the 79 Theft flows. It labelled 8 attack flows as Normal (out of 3.67 million) and raised 2 false alarms on the 477 Normal flows.
- SHAP shows the detector relies most on Bot-IoT's generated traffic counts, led by `N_IN_Conn_P_DstIP` (inbound connections per destination IP).

Bot-IoT comes from a lab testbed, and published models also score close to 1.0 on it. So the results show the method works on Bot-IoT; how it would perform on a real network is untested.

## Dataset

Bot-IoT, 5% subset: four CSV files, 3,668,522 flows, 46 columns.

- Download: https://research.unsw.edu.au/projects/bot-iot-dataset (the files are named `UNSW_2018_IoT_Botnet_Full5pc_1.csv` to `_4.csv`)
- Licence: free for academic research. The authors ask users to cite their papers, starting with:
  N. Koroniotis, N. Moustafa, E. Sitnikova and B. Turnbull, "Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset," *Future Generation Computer Systems*, vol. 100, pp. 779-796, 2019.

The data is not in this repository because it is about 1 GB and GitHub rejects files over 100 MB.

| Class | Flows | Share |
|---|---|---|
| DDoS | 1,926,624 | 52.5% |
| DoS | 1,650,260 | 45.0% |
| Reconnaissance | 91,082 | 2.5% |
| Normal | 477 | 0.013% |
| Theft | 79 | 0.002% |

## Try the detector without the dataset

The trained model (`results/ids_model.joblib`, 0.7 MB) and 25 test flows it never saw (`results/demo_flows.csv`) are included, so you can run the detector straight after installing the packages:

```
python -m pip install -r requirements.txt
python detect.py results/demo_flows.csv
```

It prints each flow's predicted class and confidence, raises an ALERT for anything that is not Normal, and saves `results/detections.csv`.

## Reproduce everything

1. Install Python 3 and the packages: `python -m pip install -r requirements.txt`
2. Put the four Bot-IoT CSV files in this folder.
3. Run the scripts in this order. Times are from a laptop run.

| Step | Command | Time | What it does |
|---|---|---|---|
| 1 | `python clean_botiot.py` | a few minutes | Merges the 4 files, removes 13 leaking or identifying columns, saves `botiot_clean.csv` (32 features + label) |
| 2 | `python model_botiot_balanced.py` | about 45 min | Imbalance experiment: 3 models x 4 approaches, all graded on the same test set |
| 3 | Check the top of `shared.py` | | Each model's approach and the final model are already set from our step 2 results; change them only to try a different setup |
| 4 | `python results.py` | about 12 min | Final model comparison: tables, charts, confusion matrices |
| 5 | `python shap_chart.py` | about 2 min | Trains and saves the final detector, explains it with SHAP |
| 6 | `python cross_validate.py` | about 1 hour | 5-fold cross-validation of the chosen setup |
| 7 | `python figures.py` | under a minute | Class distribution, cross-validation figures, pipeline diagram |
| 8 | `python detect.py` | seconds | Demo: classifies 25 unseen test flows |

Every random step uses seed 42, so a re-run gives the same numbers apart from training times. After step 2, check that Random Forest scores 0.9869 with no balancing and 0.9852 with under-sampling + SMOTE; after step 4, each model's macro-F1 should match its chosen approach in `results/imbalance/grid_macro_f1.csv`.

## What is in this repository

| File or folder | Contents |
|---|---|
| `shared.py` | Settings and code every script uses: the data split, the three models, scoring, table images |
| `clean_botiot.py` | Data cleaning (step 1) |
| `model_botiot_balanced.py` | Imbalance experiment (step 2) |
| `results.py` | Model comparison (step 4) |
| `shap_chart.py` | Final detector and SHAP explanations (step 5) |
| `cross_validate.py` | Cross-validation (step 6) |
| `figures.py` | Extra report figures (step 7) |
| `detect.py` | The detector in use (step 8) |
| `results/` | Model comparison, SHAP charts, saved model, demo flows |
| `results/imbalance/` | Imbalance experiment results |
| `results/cv/` | Cross-validation results |
| `results/figures/` | Class distribution, cross-validation figures, pipeline diagram |
| `*_log.txt`, `cleaning_report.txt` | Everything each script printed during our run, with times |
| `V1_Archive/` | Our first full run, kept as a record. Its numbers are not comparable with the final ones |

Some large outputs are left out (see `.gitignore`). The scripts recreate them: the SMOTE training set (68 MB) and the 12 prediction files from the imbalance experiment (about 120 MB).

## Method in brief

- Label columns (`attack`, `subcategory`), identifiers (IP addresses, ports, record IDs), timestamps and text duplicates are removed before training, so the models learn traffic behaviour and cannot memorise which lab machine attacked.
- A stratified 75/25 split keeps every class in the test set, and the test set is never resampled. Models are scored on macro-F1, balanced accuracy, per-class F1 and confusion matrices.
- Four ways of handling class imbalance were compared on identical data: no balancing, class weighting (the "balanced" formula), random under-sampling to 50,000 rows per class, and under-sampling followed by SMOTE to 50,000 rows per class.
- SHAP TreeExplainer explains the final model on 1,339 test flows that include every class (all 20 Theft and all 119 Normal test flows).

## Use of AI tools

The scripts were written with help from a large language model, then reviewed, tested and changed by the group over several versions. The AI-In declaration in our report sets out what was generated and what we changed.

SMOTE creates synthetic training rows. The experiment script saves them in `results/imbalance/balanced_training_set.csv` (left out of this repository because of its size), where an `is_synthetic` column marks each one. Synthetic rows are only ever used for training, never for testing.
