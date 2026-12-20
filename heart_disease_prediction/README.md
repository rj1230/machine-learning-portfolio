<div align="center">

# Heart Disease Risk Prediction

### A reproducible, MLflow-tracked binary classification pipeline for clinical risk modeling with site-shift auditing

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tuned_Classifier-189AB4)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-3.x_Tracking_%26_Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-Educational_%26_Portfolio-lightgrey.svg)](#responsible-use--disclaimer)

</div>

> **Disclaimer:** This project is for educational and portfolio purposes only and is **not a medical device**. It must not be used for clinical diagnosis, screening, or treatment decisions.

---

## Overview

This repository implements an end-to-end binary classification pipeline (`hear_disease.py`) on multi-site Heart Disease records (`num > 0` mapped to positive disease class), combining data-quality auditing, leakage-safe preprocessing, 5-fold stratified hyperparameter tuning, threshold selection under a recall constraint, leave-one-site-out validation, MLflow 3.x tracking, and automated model card generation.

On **100,000** records (**80,000** train / **20,000** test, `55.37%` positive prevalence), the selected **XGBoost** model achieved **0.970 test ROC-AUC** (95% CI `0.968–0.972`), **0.973 PR-AUC**, and **0.908 accuracy** at threshold `0.652` (logged in [MLflow](http://127.0.0.1:5000/#/) under [heart_disease_prediction](http://127.0.0.1:5000/#/experiments), run `03cbc50c66c445b3b96f89138c2d5072`).

| Attribute | Specification |
|---|---|
| **Task** | Binary classification (`num > 0` → angiographic heart disease) |
| **Dataset Size** | 100,000 rows × 16 columns (80,000 train / 20,000 test split) |
| **Selected Model** | Tuned `XGBClassifier` (`RandomizedSearchCV`, `n_iter=10`, 5-fold stratified CV) |
| **Test ROC-AUC / PR-AUC** | **0.9698** (95% CI `0.968–0.972`) / **0.9734** |
| **Test Brier Score** | **0.0643** |
| **Operating Threshold** | `0.652` (target: maximize specificity with OOF recall ≥ `0.90`) |
| **MLflow Tracking** | SQLite backend (`sqlite:///mlflow.db`), `skops`-verified model (`#0e538b`) |
| **Local Artifacts** | `artifacts/model.joblib`, `metrics.json`, `metadata.json`, `data_quality.json`, `MODEL_CARD.md`, plots |

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["Raw CSV<br/>100,000 rows"] --> B["Data-quality audit<br/>& feature cleaning"]
    B --> C["Stratified split<br/>80K train / 20K test"]
    C --> D["ColumnTransformer + Pipeline<br/>impute · indicator · encode · scale"]
    D --> E["5-fold CV tuning<br/>4 model families"]
    E --> F["Select best model<br/>by CV ROC-AUC"]
    F --> G["OOF threshold selection<br/>+ test & LODO eval"]
    G --> H["Artifacts + Model Card<br/>+ MLflow 3.x logging"]
    H --> I["CLI inference<br/>CSV / JSON"]
```

1. **Ingestion & Audit:** Reads CSV input (`na_values=["?"]`), validates target values (`0..4`), flags mixed-type columns (`fbs`, `exang`), masks implausible numeric ranges (`trestbps` outside `[50, 260]`, `chol` outside `[80, 700]`), and writes `data_quality.json`.
2. **Leakage-Safe Preprocessing:** Uses `SimpleImputer(..., add_indicator=True)` + `StandardScaler` for numeric features, `SimpleImputer(..., add_indicator=True)` for binary features, and `OneHotEncoder(handle_unknown="ignore")` for categoricals inside a single `Pipeline`.
3. **Model Comparison & Tuning:** Evaluates `logistic_regression`, `random_forest`, `hist_gradient_boosting`, and `xgboost` via `RandomizedSearchCV` on stratified 5-fold CV.
4. **Thresholding & Shift Checks:** Chooses the decision threshold from out-of-fold probabilities to target `recall >= 0.90`, computes bootstrap 95% CIs, evaluates subgroup metrics, and runs leave-one-site-out validation across clinical cohorts.
5. **Tracking & Packaging:** Saves `model.joblib` alongside evaluation plots (`evaluation.png`, `feature_importance.png`), `MODEL_CARD.md`, and logs metrics, parameters, signatures, and `skops_trusted_types` to MLflow.

---

## Evaluation Results

### 5-Fold Stratified CV Comparison (Train Split — 80,000 rows)

| Model | CV ROC-AUC | Notes |
|---|---:|---|
| `random_forest` | 0.9690 ± 0.0010 | Strong non-linear baseline; highest runtime |
| `logistic_regression` | 0.9694 ± 0.0009 | Fast linear baseline |
| `hist_gradient_boosting` | 0.9709 ± 0.0010 | Competitive boosted trees |
| **`xgboost`** | **0.9710 ± 0.0010** | **Selected model** |

### Held-Out Test Metrics (`n = 20,000`, prevalence `55.37%`, threshold `0.652`)

| Metric | Value | Metric | Value |
|---|---:|---|---:|
| **ROC-AUC** | **0.9698** | **Precision** | **0.9344** |
| **PR-AUC** | **0.9734** | **Recall** | **0.8974** |
| **Brier Score** | **0.0643** | **Specificity** | **0.9218** |
| **Accuracy** | **0.9083** | **F1 Score** | **0.9155** |
| **Balanced Accuracy** | **0.9096** | **MCC** | **0.8161** |

- **Confusion Matrix:** `TN = 8,228` · `FP = 698` · `FN = 1,136` · `TP = 9,938`
- **Best Tuned XGBoost Parameters:** `n_estimators=266`, `max_depth=6`, `learning_rate=0.07896`, `subsample=0.9709`, `colsample_bytree=0.6144`, `min_child_weight=9`, `reg_lambda=0.00113`
- **Threshold Note:** Out-of-fold calibration targeted `0.90` recall, landing at `0.8974` on the held-out test set.
- **Top Permutation Features:** `cp`, `exang`, `thalch`, `oldpeak`, `slope`

### Leave-One-Site-Out Validation (Reported in Run Log)

| Cohort / Site | Rows | ROC-AUC | Recall | Takeaway |
|---|---:|---:|---:|---|
| `hungary` | 31,848 | 0.971 | 0.73 | Strong ranking; lower recall at fixed threshold |
| `cleveland` | 33,043 | 0.957 | 0.75 | Solid discrimination; site-specific cutoff needed |
| `switzerland` | 13,370 | 0.898 | 0.87 | Noticeable domain shift |
| `va long beach` | 21,739 | 0.863 | 0.93 | Highest recall, weakest discrimination |

---

## Quick Start

```powershell
# 1. Train, evaluate, generate artifacts & model card, and log to MLflow
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python hear_disease.py train --data heart_disease.csv --n-iter 10 --n-jobs 1 --track-mlflow

# 2. Inspect experiments and logged models in MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Run batch inference on new patients (.csv or .json)
python hear_disease.py predict --model artifacts/model.joblib --input patients.csv --output predictions.csv
```

---

## Engineering & MLOps Highlights

- **MLflow 3.x Compatibility:** Passes `skops_trusted_types`, explicit `name="model"`, `float64`-cast input examples, and inferred signatures so XGBoost pipelines log cleanly without `UntrustedTypesFoundException`.
- **Missingness & Outlier Transparency:** Retains high-missingness clinical fields (`ca`, `slope`, `thal` > 30%) with missing indicators rather than silently dropping cohorts, and documents out-of-range `chol` (22,140 rows) and `trestbps` (81 rows) counts.
- **Reproducibility Bundle:** Records dataset SHA-256, Git commit hash, environment versions, config snapshot, and `MODEL_CARD.md` for every run.

---

## Limitations & Next Steps

- **Site & Threshold Shift:** Leave-one-site-out results show meaningful calibration and recall drift across hospitals; per-site or probability-calibrated thresholds are needed before any external evaluation.
- **Duplicate & Missing Records:** 2,052 duplicate feature rows were observed in the raw run (`--drop-duplicate-rows` is available as an opt-in ablation).
- **Next Steps:** Re-run with `--drop-duplicate-rows` to test for optimistic leakage, add probability calibration (`CalibratedClassifierCV`) comparison, and register the preferred model version in [Model registry](http://127.0.0.1:5000/#/models).
