Loan Default Prediction

Assignment 15: predicting which bank borrowers are likely to default on their loans, explaining the model, and checking it for fairness.

What's in this repo
File	What it is
Loan_Default_Prediction.ipynb	Main notebook (cleaning, EDA, feature engineering, model, SHAP, fairness)
bank-loan.csv	Dataset (850 borrowers, 9 columns)
Ethical_Considerations_Report.docx	Short report on fairness, privacy and transparency
Dataset

bank-loan.csv has 850 borrowers with: age, ed (education level 1-5), employ (years employed), address (years at current address), income, debtinc (debt-to-income ratio), creddebt, othdebt and the target default (1 = defaulted).

default is missing for 150 rows (borrowers with no known outcome), so those were set aside and the model uses the 700 labelled rows. About 26% of them defaulted.

What I did
Cleaning and EDA: summary statistics, distributions, boxplots by default status, correlation heatmap. One-hot encoded ed.
Feature engineering: total_debt, credit_share, debt_vs_income, employ_ratio, address_ratio. Numeric features were scaled with StandardScaler, fitted on the training set only to avoid leakage.
Model: Random Forest (80/20 stratified split, balanced class weights because defaults are the minority class).
Explainability and fairness: feature importance, SHAP plots, and a fairness check across age groups and education levels.
Ethics: written up in the report.
Results
Accuracy: 75%
Default class: recall 0.76, precision 0.52, F1 0.62
Most important features: employ_ratio, debt_vs_income, employ, debtinc. More debt relative to income pushes risk up, longer employment pushes it down.
Fairness: accuracy is similar across age groups, but under-30s are flagged more often. Gaps across education levels are larger (demographic parity gap about 0.27). The test set is small (140 rows), so these numbers are noisy.

Note: the dataset has no gender column, so the fairness check uses age and education instead.
