# Bank Customer Review Sentiment Analysis (Lesson 10 Assignment)

An end-to-end sentiment classification workflow built in Python for [Lesson 10 Assignment](https://github.com/youssefouabir-lab/Introduction_to_ai/blob/main/Lesson_10_Assignment.ipynb) using bank customer reviews (`bank_reviews3[1].csv`). This project compares traditional machine learning models against a fine-tuned transformer (`distilbert-base-uncased`).

## Assignment Link
- Notebook Location: [`Lesson_10_Assignment.ipynb`](https://github.com/youssefouabir-lab/Introduction_to_ai/blob/main/Lesson_10_Assignment.ipynb)

## Overview
- **Task:** Binary sentiment classification (`Positive` vs. `Negative`) on customer bank reviews after excluding neutral `3.0` ratings.
- **Preprocessing & Feature Engineering:** Missing value handling, text normalization, tabular preprocessing (`StandardScaler` + `OneHotEncoder`), Bag-of-Words (`CountVectorizer`), TF-IDF (`TfidfVectorizer`), and word embedding visualization via PCA.
- **Models Evaluated:**
  1. **Logistic Regression** (TF-IDF + 5-fold `GridSearchCV`)
  2. **Support Vector Machine (`SVC`)** (TF-IDF + 5-fold `GridSearchCV`)
  3. **DistilBERT (`distilbert-base-uncased`)** (fine-tuned sequence classifier)
- **Evaluation:** Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and ROC curves.

## Repository Structure
- [`Lesson_10_Assignment.ipynb`](https://github.com/youssefouabir-lab/Introduction_to_ai/blob/main/Lesson_10_Assignment.ipynb) — Complete notebook containing dataset loading/upload logic, preprocessing, feature engineering, model training, fine-tuning, and evaluation.
- `bank_reviews3[1].csv` — Bank review dataset (loaded locally or via Google Colab file upload prompt).

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn torch transformers gensim
   ```
2. Open [`Lesson_10_Assignment.ipynb`](https://github.com/youssefouabir-lab/Introduction_to_ai/blob/main/Lesson_10_Assignment.ipynb) in Jupyter Notebook or Google Colab and run all cells. If `bank_reviews3[1].csv` is not found in the working directory, the notebook prompts you to upload it.

## Key Results (Test Set, $n = 186$)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`C=0.1`) | 0.9247 | 0.9653 | 0.9543 | 0.9598 | 0.8494 |
| SVM (`C=0.5`, `kernel='rbf'`) | 0.9409 | 0.9409 | 1.0000 | 0.9695 | 0.8701 |
| DistilBERT (Fine-tuned) | 0.9409 | 0.9409 | 1.0000 | 0.9695 | 0.7881 |
