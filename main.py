import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- 1. INPUT ---
# Load the dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split data with SHUFFLE to remove order bias
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

# --- 2. PROCESS ---
# Apply The Gatekeeper Rule (Scaling) to balance features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model using KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train_scaled, y_train)

# --- 3. OUTPUT ---
# Generate predictions
y_pred = model.predict(X_test_scaled)

# Display Validation metrics
print("--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, y_pred))
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))