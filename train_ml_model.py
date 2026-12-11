
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# 1. File paths
DATA_PATH = Path("data/raw/irrigation_dataset.xlsx")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_excel(DATA_PATH)

print("Original dataset shape:", df.shape)

# 3. Select valid input features and target
features = [
    "CropType",
    "CropDays",
    "Soil Moisture",
    "Soil Temperature",
    "Temperature",
    "Humidity",
]
target = "Irrigation(Y/N)"

# 4. Validate required columns
required = features + [target]
missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# 5. Remove rows without a target
df = df[required].copy()
df = df.dropna(subset=[target])

# 6. Clean target labels
# Dataset is expected to encode irrigation as 0/1.
df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

print("\nTarget values and counts:")
print(df[target].value_counts().sort_index())

unique_targets = set(df[target].unique())
if not unique_targets.issubset({0, 1}):
    raise ValueError(
        f"Expected target values 0 and 1, found: {unique_targets}"
    )

df[target] = df[target].astype(int)

if df[target].nunique() < 2:
    raise ValueError("The target must contain both 0 and 1.")

# 7. Split features and target
X = df[features]
y = df[target]

# Stratified split preserves the class ratio
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 8. Build and train model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )),
])

model.fit(X_train, y_train)

# 9. Evaluate on held-out test data
predictions = model.predict(X_test)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["No irrigation (0)", "Irrigation (1)"],
    zero_division=0,
))

print("Confusion matrix (rows=actual, columns=predicted):")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

# 10. Save trained model and evaluation predictions
model_path = MODEL_DIR / "irrigation_model.joblib"
joblib.dump(
    {"model": model, "features": features},
    model_path,
)

results = X_test.copy()
results["actual_irrigation"] = y_test
results["predicted_irrigation"] = predictions
results.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
)

print("\nModel saved to:", model_path)
print("Test predictions saved to outputs/test_predictions.csv")
print("Training and evaluation completed!")
