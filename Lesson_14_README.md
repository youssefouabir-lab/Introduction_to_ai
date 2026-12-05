# Fairness and Explainability in Banking Credit Risk Modeling

## Overview
This project builds, evaluates, and audits a machine learning model for credit risk assessment with a focus on **fairness** and **explainability**. Using the banking-domain **German Credit Dataset** (`credit-g`), a Logistic Regression model is trained to predict creditworthiness while examining group disparities across age cohorts and explaining both global and individual predictions.

## Dataset
- **Source:** German Credit Dataset (`credit-g` via OpenML / `scikit-learn`)
- **Domain:** Banking & Credit Risk
- **Target Variable:** Binary creditworthiness (`1` = good credit risk, `0` = bad credit risk)
- **Sensitive Attribute:** Age group (`Under_30` vs. `30_and_Older`) for fairness evaluation
- **Preprocessing:** Stratified train-test split (`75/25`), `StandardScaler` for numerical features, and `OneHotEncoder` for categorical features inside a `ColumnTransformer` pipeline.

## Methodology
1. **Model Training & Evaluation:** Trained a `LogisticRegression` classifier and evaluated performance using accuracy, confusion matrix, and classification report.
2. **Fairness Analysis (`Fairlearn`):** Computed `selection_rate`, `false_positive_rate`, and `true_positive_rate` across age groups using `MetricFrame`, along with group difference summaries and bar chart visualizations.
3. **Explainability (`SHAP` & `LIME`):** Generated global feature importance via a SHAP summary plot, local decision breakdowns via a SHAP waterfall plot, and local surrogate explanations via `LimeTabularExplainer`.

## Setup Instructions
1. Open the Jupyter/Colab notebook in **Google Colab** (or set up a local Python 3.10+ environment).
2. Install the required libraries if not already installed:
   ```bash
   pip install scikit-learn fairlearn shap lime pandas numpy matplotlib
