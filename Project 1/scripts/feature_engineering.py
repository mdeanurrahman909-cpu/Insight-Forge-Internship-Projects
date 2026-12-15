import os
import json
import time
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# File paths
DATA_PATH = BASE_DIR / "dataset" / "diabetes_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

start_time = time.time()

print("FEATURE ENGINEERING STARTED")


# 1. Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("\nOriginal Dataset Shape:", df.shape)


# 2. Separate features and target
X = df.drop(columns=["diabetes"])
y = df["diabetes"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# 3. Define feature columns
categorical_features = ["gender", "smoking_history"]

numerical_features = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN TEST SPLIT COMPLETED")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)


# 5. Create preprocessing pipelines
numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ]
)


# 6. Combine transformers
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 7. Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data without fitting again
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

print("\nENCODING AND SCALING COMPLETED")
print("Processed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)


# 8. Save processed datasets
X_train_processed.to_csv(
    OUTPUT_DIR / "X_train_processed.csv",
    index=False
)

X_test_processed.to_csv(
    OUTPUT_DIR / "X_test_processed.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)


# 9. Save preprocessing pipeline
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)


# 10. Save stage log
duration_ms = round((time.time() - start_time) * 1000, 2)

log_data = {
    "stage_number": 5,
    "stage_name": "Feature Engineering",
    "action_taken": [
        "Separated features and target",
        "Performed stratified train-test split",
        "Applied One-Hot Encoding",
        "Applied Standard Scaling",
        "Prevented data leakage by fitting preprocessing only on training data"
    ],
    "input_shape": list(df.shape),
    "output_summary": {
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "processed_training_shape": list(X_train_processed.shape),
        "processed_testing_shape": list(X_test_processed.shape),
        "class_distribution_training": {
            str(k): int(v)
            for k, v in y_train.value_counts().items()
        },
        "class_distribution_testing": {
            str(k): int(v)
            for k, v in y_test.value_counts().items()
        }
    },
    "stage_passed": True,
    "run_id": "diabetes-risk-prediction-001",
    "timestamp": datetime.now().isoformat(),
    "duration_ms": duration_ms,
    "notes": "Preprocessing fitted only on training data to prevent data leakage.",
    "data_version": "diabetes_cleaned_v1"
}

with open(
    LOG_DIR / "stage_5_feature_engineering.json",
    "w",
    encoding="utf-8"
) as log_file:
    json.dump(log_data, log_file, indent=4)


print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
print("\nGenerated Files:")
print("- X_train_processed.csv")
print("- X_test_processed.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- preprocessor.joblib")
print("- stage_5_feature_engineering.json")

print("\nSTEP 5 COMPLETED!")