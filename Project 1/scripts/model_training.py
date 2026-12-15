import json
import time
import joblib
import pandas as pd

from pathlib import Path
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

print("MODEL TRAINING STARTED")


# 1. Load processed training data
X_train = pd.read_csv(OUTPUT_DIR / "X_train_processed.csv")
y_train = pd.read_csv(OUTPUT_DIR / "y_train.csv").squeeze("columns")

print("\nTraining Data Shape:", X_train.shape)
print("Target Shape:", y_train.shape)


# 2. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# 3. Train and save models
training_results = {}

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    start_time = time.time()

    model.fit(X_train, y_train)

    duration_ms = round(
        (time.time() - start_time) * 1000, 2
    )

    # Create model filename
    filename = (
        "logistic_regression.joblib"
        if model_name == "Logistic Regression"
        else "random_forest.joblib"
    )

    # Save trained model
    joblib.dump(
        model,
        MODEL_DIR / filename
    )

    training_results[model_name] = {
        "model_file": filename,
        "training_samples": int(len(X_train)),
        "features": int(X_train.shape[1]),
        "duration_ms": duration_ms,
        "training_completed": True
    }

    print(f"{model_name} TRAINED SUCCESSFULLY!")
    print("Training Duration:", duration_ms, "ms")


# 4. Save training log
log_data = {
    "stage_number": 6,
    "stage_name": "Model Training",
    "action_taken": [
        "Trained Logistic Regression",
        "Trained Random Forest Classifier",
        "Saved both trained models"
    ],
    "input_shape": list(X_train.shape),
    "output_summary": training_results,
    "stage_passed": True,
    "run_id": "diabetes-risk-prediction-001",
    "timestamp": datetime.now().isoformat(),
    "notes": "Both baseline models trained using training data only.",
    "data_version": "diabetes_cleaned_v1"
}

with open(
    LOG_DIR / "stage_6_model_training.json",
    "w",
    encoding="utf-8"
) as log_file:

    json.dump(log_data, log_file, indent=4)


print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

print("\nGenerated Model Files:")
print("- logistic_regression.joblib")
print("- random_forest.joblib")
print("- stage_6_model_training.json")

print("\nSTEP 6 COMPLETED!")