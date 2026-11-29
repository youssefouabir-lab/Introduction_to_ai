# Lesson 8: Transaction Fraud Classification

A machine learning workflow in Python that generates a synthetic transaction dataset, preprocesses features, explores feature correlations, and compares **Logistic Regression** and **Random Forest** classifiers to detect fraudulent transactions (`is_fraud`).

## Dataset & Features

The script uses `sklearn.datasets.make_classification` to generate **3,000** synthetic transaction records (80/20 stratified train/test split) with the following features:

- `tx_amount`: Transaction amount
- `distance_km`: Transaction distance in kilometers
- `tx_hour`: Hour of the transaction
- `velocity_24h`: Transaction velocity over 24 hours
- `acct_age_yr`: Account age in years
- `channel_online`: One-hot encoded channel indicator (`channel_code > 0` mapped to `online` vs. `branch_pos`, with `drop_first=True`)
- `is_fraud`: Target label (`0` = non-fraud, `1` = fraud)

## Workflow Overview

1. **Data Generation & Preprocessing:** Creates the synthetic dataset, maps `channel_code` to `channel`, drops duplicates, fills missing numeric values with column medians, one-hot encodes `channel`, and splits data into training and test sets.
2. **Feature Scaling:** Fits `StandardScaler` on training data and transforms features for `LogisticRegression` while using unscaled features for `RandomForestClassifier`.
3. **Exploratory Data Analysis (EDA):** Prints class balance and plots a feature correlation heatmap (`seaborn.heatmap`).
4. **Model Evaluation:** Evaluates both models on the test set using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
5. **Diagnostic Plots:** Plots the **Confusion Matrix** and **ROC Curve** for the best-performing model (`RandomForestClassifier`).

## Results Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.872 | 0.778 | 0.228 | 0.353 | 0.702 |
| Random Forest | 0.945 | 0.915 | 0.707 | 0.798 | 0.945 |

## Requirements

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn

## How to Run

Open and run [`LESSON_8_ASSIGNMENT.ipynb`](https://github.com/youssefoudbir-lab/Introduction_to_ai/blob/main/LESSON_8_ASSIGNMENT.ipynb) in **Google Colab** (using the **Open in Colab** badge at the top of the notebook) 
