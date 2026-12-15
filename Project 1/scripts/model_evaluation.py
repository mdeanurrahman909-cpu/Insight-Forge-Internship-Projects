import json
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
LOG_DIR = OUTPUT_DIR / "logs"
PLOT_DIR = OUTPUT_DIR / "plots"

LOG_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

print("MODEL EVALUATION STARTED")


# 1. Load testing data
X_test = pd.read_csv(OUTPUT_DIR / "X_test_processed.csv")
y_test = pd.read_csv(OUTPUT_DIR / "y_test.csv").squeeze("columns")

print("\nTesting Data Shape:", X_test.shape)
print("Target Shape:", y_test.shape)


# 2. Load trained models
models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.joblib"
    ),

    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )
}


# 3. Evaluate models
evaluation_results = {}
roc_curves = {}

for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")

    start_time = time.time()

    # Predictions
    y_pred = model.predict(X_test)

    # Probability predictions
    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    duration_ms = round(
        (time.time() - start_time) * 1000, 2
    )

    evaluation_results[model_name] = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "duration_ms": duration_ms
    }

    # ROC curve values
    fpr, tpr, thresholds = roc_curve(
        y_test, y_probability
    )

    roc_curves[model_name] = {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = (
        "logistic_regression_confusion_matrix.png"
        if model_name == "Logistic Regression"
        else "random_forest_confusion_matrix.png"
    )

    plt.savefig(PLOT_DIR / filename)
    plt.close()

    print(f"{model_name} EVALUATED SUCCESSFULLY!")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
    ))


# 4. Create ROC Curve comparison
plt.figure(figsize=(9, 6))

for model_name, values in roc_curves.items():

    plt.plot(
        values["fpr"],
        values["tpr"],
        label=f"{model_name} (AUC = {values['roc_auc']:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(PLOT_DIR / "roc_curve_comparison.png")
plt.close()


# 5. Save evaluation results
results_df = pd.DataFrame(evaluation_results).T

results_df.to_csv(
    OUTPUT_DIR / "model_evaluation_results.csv"
)

print("\nMODEL PERFORMANCE COMPARISON:")
print(results_df)


# 6. Save JSON log
log_data = {
    "stage_number": 7,
    "stage_name": "Model Evaluation",
    "action_taken": [
        "Evaluated Logistic Regression",
        "Evaluated Random Forest",
        "Calculated Accuracy, Precision, Recall, F1-Score and ROC-AUC",
        "Generated Confusion Matrices",
        "Generated ROC Curve Comparison"
    ],
    "input_shape": list(X_test.shape),
    "output_summary": evaluation_results,
    "stage_passed": True,
    "run_id": "diabetes-risk-prediction-001",
    "timestamp": datetime.now().isoformat(),
    "notes": "Both baseline models evaluated on the same unseen testing dataset.",
    "data_version": "diabetes_cleaned_v1"
}

with open(
    LOG_DIR / "stage_7_model_evaluation.json",
    "w",
    encoding="utf-8"
) as log_file:

    json.dump(log_data, log_file, indent=4)


print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")
print("- model_evaluation_results.csv")
print("- logistic_regression_confusion_matrix.png")
print("- random_forest_confusion_matrix.png")
print("- roc_curve_comparison.png")
print("- stage_7_model_evaluation.json")

print("\nSTEP 7 COMPLETED!")