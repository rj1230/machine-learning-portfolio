<a id="readme-top"></a>

<div align="center">

<img src="assets/banner.svg" alt="Machine Learning Portfolio — end-to-end ML systems for prediction, sequence modeling, and deployment" width="100%">

<br>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EC6C2C?style=flat-square)](https://xgboost.readthedocs.io/)
[![MLflow](https://img.shields.io/badge/MLflow-3.x_Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)

**[Live Demos](#live-demos)** &nbsp;·&nbsp; **[Projects](#projects)** &nbsp;·&nbsp; **[Featured Project](#featured-project)** &nbsp;·&nbsp; **[Tech Stack](#technology-stack)**

</div>

<br>

## Overview

This repository presents a curated collection of end-to-end machine-learning systems spanning clinical risk prediction, delivery-time forecasting, customer analytics, and natural-language classification.

Each project follows a complete development lifecycle: problem framing, data preparation, model development, evaluation, interpretation, experiment tracking, and deployment. The work emphasizes leakage-safe validation, calibrated probabilistic outputs, robustness analysis, feature attribution, MLflow 3.x run/model governance, and production-oriented serving through APIs and interactive applications.

> [!NOTE]
> **Objective:** Build machine-learning systems that are measurable, interpretable, reproducible, and tracked end-to-end.

<div align="center">

| Projects | Live demos | Inference APIs | Clinical records | MLflow experiments |
|:---:|:---:|:---:|:---:|:---:|
| **5** | **4** | **1** | **100,000** | **2** |

</div>

### Development Lifecycle

```mermaid
flowchart LR
    A[Problem framing] --> B[Data preparation]
    B --> C[Model development]
    C --> D[Evaluation & MLflow]
    D --> E[Interpretation]
    E --> F[Deployment]
    F --> G([Streamlit applications])
    F --> H([FastAPI service])
```

<br>

## Live Demos

Interactive applications for exploring model inputs, predictions, and project workflows.

| Project | Stack | Demo |
|:---|:---|:---:|
| **Heart Disease Prediction** | XGBoost · MLflow · Streamlit | [![Launch](https://img.shields.io/badge/Launch-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| **Delivery Time Predictor** | XGBoost · MLflow · Streamlit | [![Launch](https://img.shields.io/badge/Launch-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| **Customer Churn Prediction** | scikit-learn · Streamlit | [![Launch](https://img.shields.io/badge/Launch-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| **Emotion Intelligence** | BiGRU · Streamlit | [![Launch](https://img.shields.io/badge/Launch-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://machine-learning-portfolio-ldcbeszryex4ncjmvpdesm.streamlit.app/) |

<p align="right"><a href="#readme-top">↑ Back to top</a></p>

## Projects

| Project | Domain | Approach and highlights | Demo |
|:---|:---|:---|:---:|
| [**Heart Disease Prediction**](heart_disease_prediction) | Clinical risk prediction | Leakage-safe XGBoost pipeline with calibration, subgroup evaluation, permutation importance, leave-one-site-out validation, and MLflow 3.x tracking (`heart_disease_prediction`).<br>**Test ROC-AUC: 0.970** · **PR-AUC: 0.973** · **Brier: 0.064** · FastAPI service | [Open](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| [**Delivery Time Predictor**](delivery-time-predictor) | Regression · Operations | Tuned XGBoost regressor on a chronological split with stateless cleaning, nested MLflow CV runs, and single/batch prediction support.<br>**Test MAE: 3.12 min** · **RMSE: 3.88 min** · **R²: 0.826** | [Open](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| [**Customer Churn Prediction**](customer-churn-prediction) | Customer analytics | Churn-prediction model with evaluation and a tabbed Streamlit interface for prediction, data insights, and model performance. | [Open](https://machine-learning-portfolio-yvplwjtixokwsaowpeaawi.streamlit.app/) |
| [**Emotion Intelligence**](emotion_Intelligence) | Natural language processing | Six-class emotion classifier built on a BiGRU sequence model and benchmarked against Simple RNN, LSTM, and GRU baselines.<br>**Test accuracy: 91.9%** | [Open](https://machine-learning-portfolio-ldcbeszryex4ncjmvpdesm.streamlit.app/) |

<p align="right"><a href="#readme-top">↑ Back to top</a></p>

## Featured Project

### Heart Disease Prediction

> [!WARNING]
> This project is intended for educational and portfolio purposes only. It is not a medical device and must not be used for clinical decision-making.

#### Problem Statement

Cardiovascular risk models must generalize reliably across patient populations and clinical sites, rather than perform well only on an aggregate test set. This project develops a leakage-safe pipeline for heart-disease risk prediction using multi-site clinical records and evaluates its ability to generalize to unseen sites.

#### Pipeline

```mermaid
flowchart LR
    A[(Multi-site clinical records)] --> B[Leakage-safe preprocessing]
    B --> C[XGBoost classifier]
    C --> D[Calibration & threshold tuning]
    D --> E[Evaluation & MLflow 3.x]
    E --> F[FastAPI inference service]
    E --> G[Streamlit application]
```

#### Dataset & Tracking

| Attribute | Details |
|:---|:---|
| Size | 100,000 clinical records (80,000 train / 20,000 test, `55.37%` prevalence) |
| Structure | Multi-site clinical dataset with data-quality auditing & missing indicators |
| Task | Binary heart-disease risk prediction (`num > 0`) |
| Validation strategy | 5-fold stratified CV + leave-one-site-out validation |
| Experiment tracking | MLflow (`sqlite:///mlflow.db`, experiment `heart_disease_prediction`, `skops`-verified model) |

#### Modeling Approach

The project uses an XGBoost classification pipeline trained on structured clinical features (`n_estimators=266`, `max_depth=6`, `learning_rate=0.079`, `subsample=0.971`, `colsample_bytree=0.614`, `min_child_weight=9`, `reg_lambda=0.0011`). Preprocessing, missingness indicators, and threshold selection (`0.652`, targeting out-of-fold recall ≥ `0.90`) are kept inside a reproducible pipeline to prevent leakage.

#### Results

<div align="center">

| Selected model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Test recall | Test specificity | F1 / MCC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost** | **0.971** | **0.970** | **0.973** | **0.064** | **89.7%** | **92.2%** | **0.916 / 0.816** |

</div>

#### Evaluation Methodology

Model performance is evaluated beyond aggregate accuracy:

| Technique | What it establishes |
|:---|:---|
| **Calibration analysis & Brier score** | Alignment between predicted probabilities and observed outcomes (`0.064`) |
| **PR-AUC** | Precision–recall trade-off under class imbalance (`0.973`) |
| **Bootstrap confidence intervals** | Uncertainty bounds around test ROC-AUC and PR-AUC |
| **Subgroup analysis** | Performance slices across demographic and site cohorts |
| **Permutation importance** | Feature-level ROC-AUC drop when shuffled (`cp`, `exang`, `thalch`, `oldpeak`, `slope`) |
| **Leave-one-site-out validation** | Cross-hospital generalization and domain-shift diagnostics |

<details>
<summary><b>Heart Disease API & MLflow UI</b> — serve predictions and inspect runs</summary>

<br>

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```bash
cd heart_disease_prediction
python -m pip install -r requirements.txt

# Start the API
python backend.py
```

Interactive API documentation is available at:

```text
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
```

</details>

<p align="right"><a href="#readme-top">↑ Back to top</a></p>

## Technology Stack

| Layer | Technologies |
|:---|:---|
| Machine learning | scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost |
| Deep learning | BiGRU sequence models |
| Regression | Chronological delivery-time forecasting pipelines |
| Experiment tracking | MLflow 3.x (SQLite backend, signatures, `skops_trusted_types`, Model Registry) |
| API serving | FastAPI |
| User interfaces | Streamlit |
| Model evaluation | Calibration, Brier score, PR-AUC, MCC, bootstrap CIs, permutation importance |
| Validation | Chronological splits, stratified CV, leave-one-site-out validation |

## Repository Structure

```text
machine-learning-portfolio/
├── assets/                       # README banner and media
├── heart_disease_prediction/     # Clinical risk model, FastAPI backend, Streamlit application
│   ├── backend.py
│   ├── app.py
│   └── requirements.txt
├── delivery-time-predictor/      # Delivery-time regression, MLflow runs, and Streamlit application
├── customer-churn-prediction/    # Customer churn model and Streamlit application
├── emotion_Intelligence/         # BiGRU emotion classifier and Streamlit application
├── Food-prediction/              # Food-category classifier
└── README.md
```

## Engineering Principles

| Principle | In practice |
|:---|:---|
| **End-to-end development** | Projects span data preparation, modeling, evaluation, interpretation, tracking, and deployment. |
| **Leakage-safe validation** | Stateless cleaning, chronological splits, and pipeline-encapsulated transforms prevent leakage. |
| **Evaluation beyond accuracy** | Models are assessed on calibration, Brier score, PR-AUC, uncertainty, subgroups, and site shift. |
| **MLflow governance** | Runs log parameters, metrics, signatures, artifacts, and `skops`-trusted models to SQLite. |
| **Interactive deployment** | Models are served through Streamlit applications, CLIs, and FastAPI services. |
| **Reproducibility** | Seeds, dataset hashes, model cards, and execution commands are documented for local runs. |
