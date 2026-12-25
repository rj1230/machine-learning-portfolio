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
