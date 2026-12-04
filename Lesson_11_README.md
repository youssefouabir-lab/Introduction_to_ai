Image Classification Pipeline: Random Forest vs. SVMAn end-to-end computer vision pipeline comparing classical Machine Learning classifiers on pixel-level features.📌 Project OverviewThis repository demonstrates multi-class image classification using traditional Machine Learning techniques (Random Forest & Support Vector Machines) applied to raw RGB pixel arrays.Instead of relying on deep convolutional neural networks, this project explores the performance ceiling of classical classifiers operating on a flattened 12,288-dimensional feature space ($64 \times 64 \times 3$ channels) across 5 distinct visual categories.📂 Repository Structure.
├── data/
│   └── images.zip             # Compressed raw dataset
├── notebooks/
│   └── image_classification.ipynb # Complete pipeline & experiments
├── README.md                  # Project documentation
└── requirements.txt           # Python dependencies
🏷️ Dataset DetailsThe dataset comprises 309 images categorized into 5 distinct target classes:Class NameTarget DescriptiondalmatianSpotted dog breed patternsdollar_billUS currency note visual featurespizzaCircular baked food structuressoccer_ballBlack-and-white tessellated sphere patternssunflowerRadial yellow petal visual geometriesData Preprocessing & SplittingImage Resizing: All raw images are standardized to $64 \times 64$ pixels.Normalization: RGB integer pixel values $[0, 255]$ are scaled to continuous values $[0.0, 1.0]$.Data Splitting: Stratified 80/20 Train/Test split ($N_{train} = 247$, $N_{test} = 62$).🛠️ Installation & SetupClone the repository:git clone https://github.com/your-username/image-classification-rf-svm.git
cd image-classification-rf-svm
Create a virtual environment (optional but recommended):python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install dependencies:pip install -r requirements.txt
🚀 Quick Start & InferenceYou can run predictions on custom images using the pre-trained grid-searched estimators:import numpy as np
from PIL import Image

def predict_new_image(image_path, model, class_names):
    """Preprocess and classify an input image."""
    img = Image.open(image_path).convert("RGB").resize((64, 64))
    feat = (np.asarray(img, dtype=np.float32) / 255.0).flatten().reshape(1, -1)
    pred_idx = model.predict(feat)[0]
    return class_names[pred_idx]

# Example Usage:
# class_name = predict_new_image("sample_pizza.jpg", best_svm, class_names)
# print(f"Predicted Class: {class_name}")
📊 Experimental Results & ComparisonHyperparameters for both models were optimized using 3-fold cross-validation (GridSearchCV).Model Performance MetricsModel ClassifierBest ParametersTest AccuracyWeighted F1-ScoreRandom Forestn_estimators=200, min_samples_split=574.19%0.7397SVM (RBF Kernel)C=10, kernel='rbf', gamma='scale'77.42%0.7740Key TakeawaysSVM Superiority: SVM outclassed Random Forest by +3.23% in accuracy, benefiting from non-linear decision boundaries projected by the RBF kernel in high-dimensional feature spaces.Feature Importance: Top-ranked pixel features for Random Forest are concentrated in the central region of the $64 \times 64$ grid, where core visual patterns (e.g., center of sunflowers or soccer balls) reside.
