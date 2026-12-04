**Image Classification: Random Forest vs. SVM
**
Classic ML image classifier (no deep learning) that sorts images into 5 classes: dalmatian, dollar_bill, pizza, soccer_ball, sunflower. A tuned Random Forest is compared against a tuned SVM.

**How it works
**Unzips images.zip (one subfolder per class, 309 images total)
Resizes each image to 64x64 RGB, scales pixels to [0, 1], flattens to a vector
Stratified 80/20 train/test split (random_state=42)
Tunes a Random Forest with GridSearchCV (3-fold, 24 candidates)
Evaluates with accuracy, precision, recall, F1, classification report and confusion matrix
Plots the top 20 most important pixel features
Compares against an SVM, also tuned with GridSearchCV
Includes a helper to predict the class of a single new image
**Results
**Model	Best params	Accuracy	Weighted F1
Random Forest	n_estimators=200, max_depth=None, min_samples_split=5, min_samples_leaf=1	0.7419	0.7397
SVM	C=10, kernel=rbf, gamma=scale	0.7742	0.7740

The SVM comes out slightly ahead. Note the test set is small (62 images), so the gap is within noise.

**Requirements
**numpy
matplotlib
pillow
scikit-learn
Usage
Put images.zip next to the notebook (class-named subfolders inside)
Run the notebook top to bottom
Predict on a new image:
python
predict_new_image("path/to/image.jpg")

Built in Google Colab. The drive.mount cell is only needed if your files live on Google Drive, so you can skip it otherwise.

Possible improvements
Data augmentation or more images per class
Better features (HOG, color histograms) or a CNN
Cross-validated comparison instead of a single small test split
