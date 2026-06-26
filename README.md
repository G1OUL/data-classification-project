Project 2: Supervised Data Classification
Overview
This project serves as the predictive phase of the DecodeLabs Industrial Training Kit. The goal was to transition from deterministic, rule-based logic to Supervised Learning by building a classification model capable of categorizing data based on learned patterns.

The IPO Model
To ensure structural integrity and professional standards, the project followed the IPO (Input-Process-Output) Framework:

1. Input
Dataset: Iris Flower dataset (150 samples).

Data Handling: The dataset was randomized and shuffled prior to splitting to eliminate order bias, ensuring the model generalizes well to new, unseen data.

Train-Test Split: The data was split into training and testing sets to validate performance.

2. Process
Feature Scaling: Implemented the "Gatekeeper Rule" using StandardScaler. This normalized the features (Mean=0, Variance=1) to ensure each dimension contributed equally to the model's decision-making process.

Algorithm: Applied the K-Nearest Neighbors (KNN) classification algorithm (k=3) to map and classify the iris species.

3. Output
Validation: Model performance was rigorously tested using:

Confusion Matrix: Visual proof that the model correctly categorized all test samples.

Classification Report: Metrics confirming 100% accuracy, precision, and recall on the test set.

Technical Stack
Language: Python 3.12

Libraries: scikit-learn, pandas, numpy

Verification
Status: Project 2 Completed.

Performance: The model achieved an F1-Score of 1.00, indicating perfect classification on the provided test subset.