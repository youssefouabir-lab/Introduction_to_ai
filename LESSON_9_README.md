[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssefouabir-lab/Introduction_to_ai/blob/main/Lesson_9_assignment.ipynb)

# Lesson 9 Assignment: Unsupervised Clustering on California Housing

Unsupervised clustering workflow comparing **K-Means** and **Agglomerative Clustering** (`ward` linkage) on a 2,500-row sample of scikit-learn's California Housing dataset, using **PCA** for 2D visualization and **Silhouette Score** and **Davies-Bouldin Index** for evaluation.

## Overview

The notebook (`Lesson_9_assignment.ipynb`) performs the following steps:
* Samples 2,500 rows (`random_state=42`) from `fetch_california_housing(as_frame=True)` and creates a `coastal_zone` feature (`"Inland"` when `Longitude > -120.5`, else `"Coastal"`).
* Injects 25 `NaN` entries into `AveOccup` (`random_state=42`) to exercise missing-value imputation.
* Preprocesses numerical columns (`SimpleImputer(strategy="median")` + `StandardScaler`) and `coastal_zone` (`OneHotEncoder(drop="first", sparse_output=False)`) via a `ColumnTransformer`.
* Evaluates K-Means across `k = 2..6` (`n_init=10`, `random_state=42`) using inertia (Elbow Method) and Silhouette Score, selecting `best_k = 3` from the maximum Silhouette Score.
* Fits K-Means and Hierarchical Ward clustering at `k = 3`, projects features onto 2 principal components (`PCA(n_components=2, random_state=42)`), and compares cluster quality metrics.

## Results (`k = 3`)

| Model | Clusters (`k`) | Silhouette Score | Davies-Bouldin Index |
| :--- | :---: | :---: | :---: |
| K-Means | 3 | 0.335 | 1.040 |
| Hierarchical (Ward) | 3 | 0.317 | 0.957 |

## Requirements

* Python 3
* `numpy`
* `pandas`
* `matplotlib`
* `scikit-learn`

## Usage

Open `Lesson_9_assignment.ipynb` directly in Google Colab using the badge at the top, or run the cells locally in Jupyter / VS Code / PyCharm after installing the dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
```
