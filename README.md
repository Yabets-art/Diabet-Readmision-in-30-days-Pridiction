# Diabetes Readmission Within 30 Days Prediction

A supervised machine learning project that predicts whether a diabetic inpatient encounter will lead to hospital readmission within 30 days. The workflow is built around the UCI Diabetes 130-US Hospitals dataset and follows an end-to-end clinical ML pipeline: data cleaning, feature engineering, model comparison, threshold tuning, interpretability, and saved inference artifacts.

## Project Overview

Early hospital readmission is an important quality-of-care indicator. This project converts the original three-class `readmitted` outcome into a binary prediction target:

| Original value | Binary target | Meaning |
|---|---:|---|
| `<30` | `1` | Readmitted within 30 days |
| `>30` | `0` | Readmitted after more than 30 days |
| `NO` | `0` | No recorded readmission |

The notebook develops a reproducible pipeline for identifying patients at higher risk of early readmission before discharge.

## Repository Contents

| Path | Description |
|---|---|
| `diabetes_readmission_ml.ipynb` | Main notebook containing the full analysis and modeling workflow |
| `diabetic_data.csv` | Diabetes hospital encounters dataset |
| `description.pdf` | Dataset description and supporting documentation |
| `outputs/best_model.joblib` | Saved fitted pipeline for the selected model |
| `outputs/all_model_validation_metrics.csv` | Validation metrics for all trained models |
| `outputs/test_metrics_comparison.csv` | Final test-set model comparison metrics |
| `outputs/test_predictions.csv` | Test-set predicted probabilities and labels |

## Machine Learning Workflow

The notebook includes:

1. Dataset loading with correct handling of `?` missing-value markers.
2. Paper-informed cohort cleaning, including patient-level deduplication.
3. Removal of death and hospice discharge outcomes.
4. Binary target creation for 30-day readmission.
5. ICD-9 diagnosis grouping into clinically meaningful categories.
6. Medication, age, and lab-test feature engineering.
7. Train, validation, and test split using stratification.
8. Leakage-safe preprocessing with `sklearn` `Pipeline` and `ColumnTransformer`.
9. Model training for Dummy baseline, Logistic Regression, Random Forest, and XGBoost.
10. Hyperparameter tuning with `RandomizedSearchCV`.
11. Decision-threshold optimization using the precision-recall curve.
12. Final held-out test evaluation.
13. Feature importance and SHAP interpretability.
14. Export of model and prediction artifacts.

## Models Evaluated

| Model | Notes |
|---|---|
| Dummy baseline | Reference model for comparison |
| Logistic Regression | Interpretable linear model with class weighting |
| Random Forest | Nonlinear ensemble with balanced subsampling |
| XGBoost | Gradient boosting model using imbalance-aware weighting |
| Tuned XGBoost | Randomized hyperparameter search variant |

## Test-Set Results

Final test-set metrics from `outputs/test_metrics_comparison.csv`:

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.7961 | 0.5895 | 0.1734 | 0.3376 | 0.2291 | 0.6518 | 0.1734 |
| XGBoost tuned | 0.6448 | 0.6054 | 0.1369 | 0.5573 | 0.2198 | 0.6490 | 0.1769 |
| XGBoost | 0.6914 | 0.5975 | 0.1419 | 0.4830 | 0.2193 | 0.6458 | 0.1758 |
| Logistic Regression | 0.6652 | 0.5951 | 0.1359 | 0.5096 | 0.2146 | 0.6419 | 0.1653 |
| Dummy baseline | 0.9103 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0897 |

The saved best model is selected inside the notebook using validation F1. Threshold tuning is used because a default 0.50 decision threshold is usually too conservative for imbalanced clinical classification problems.

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install the main dependencies:

```powershell
pip install pandas numpy matplotlib seaborn scikit-learn scipy xgboost shap joblib jupyter ipykernel
```

Open the notebook:

```powershell
jupyter notebook diabetes_readmission_ml.ipynb
```

## Reproducing the Outputs

Run the notebook from top to bottom. It will load `diabetic_data.csv`, build the modeling dataset, train and evaluate models, and write artifacts into the `outputs/` directory.

The exported files include:

- `best_model.joblib`: fitted preprocessing and model pipeline.
- `all_model_validation_metrics.csv`: validation results used for model comparison.
- `test_metrics_comparison.csv`: held-out test results.
- `test_predictions.csv`: predicted probabilities and labels for test records.

## Data Source and Citation

This project uses the Diabetes 130-US Hospitals dataset associated with:

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., and Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, Article ID 781670. https://doi.org/10.1155/2014/781670

## Important Note

This repository is an academic machine learning project. The model is not intended for direct clinical deployment. Any real-world use would require external validation, calibration, fairness assessment, privacy review, clinical stakeholder approval, and prospective testing.
