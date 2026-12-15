import json
import time
import pandas as pd

from pathlib import Path
from datetime import datetime


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset"
LOG_DIR = BASE_DIR / "outputs" / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

print("DATA CLEANING STARTED")


start_time = time.time()


# 1. Load original dataset
input_path = DATA_DIR / "diabetes_prediction_dataset.csv"

df = pd.read_csv(input_path)

original_shape = list(df.shape)

print("\nOriginal Dataset Shape:", df.shape)


# 2. Check missing values
missing_before = int(df.isnull().sum().sum())

print("Missing Values Before Cleaning:", missing_before)


# 3. Remove duplicate records
duplicates_before = int(df.duplicated().sum())

df_cleaned = df.drop_duplicates().copy()

duplicates_removed = duplicates_before


# 4. Verify invalid numerical values
invalid_checks = {
    "age_non_positive": int((df_cleaned["age"] <= 0).sum()),
    "bmi_non_positive": int((df_cleaned["bmi"] <= 0).sum()),
    "hba1c_non_positive": int((df_cleaned["HbA1c_level"] <= 0).sum()),
    "glucose_non_positive": int(
        (df_cleaned["blood_glucose_level"] <= 0).sum()
    )
}


# 5. Verify binary columns
binary_columns = [
    "hypertension",
    "heart_disease",
    "diabetes"
]

binary_checks = {}

for column in binary_columns:
    binary_checks[column] = sorted(
        df_cleaned[column].dropna().unique().tolist()
    )


# 6. Save cleaned dataset
output_path = DATA_DIR / "diabetes_cleaned.csv"

df_cleaned.to_csv(output_path, index=False)


# 7. Final verification
remaining_duplicates = int(df_cleaned.duplicated().sum())

missing_after = int(df_cleaned.isnull().sum().sum())

cleaned_shape = list(df_cleaned.shape)

stage_passed = (
    remaining_duplicates == 0
    and missing_after == 0
    and all(value == 0 for value in invalid_checks.values())
    and all(values == [0, 1] for values in binary_checks.values())
)


# 8. Create JSON log
duration_ms = round(
    (time.time() - start_time) * 1000, 2
)

log_data = {
    "stage_number": 3,
    "stage_name": "Data Cleaning",
    "action_taken": [
        "Loaded original diabetes dataset",
        "Checked missing values",
        "Removed duplicate records",
        "Checked invalid numerical values",
        "Verified binary columns",
        "Saved cleaned dataset"
    ],
    "input_shape": original_shape,
    "output_summary": {
        "cleaned_shape": cleaned_shape,
        "duplicates_removed": duplicates_removed,
        "remaining_duplicates": remaining_duplicates,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "invalid_value_checks": invalid_checks,
        "binary_column_checks": binary_checks
    },
    "stage_passed": stage_passed,
    "run_id": "diabetes-risk-prediction-001",
    "timestamp": datetime.now().isoformat(),
    "duration_ms": duration_ms,
    "notes": "Original dataset preserved. Duplicate rows removed. No missing values or invalid numerical values found.",
    "data_version": "diabetes_cleaned_v1"
}

with open(
    LOG_DIR / "stage_3_data_cleaning.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(log_data, file, indent=4)


# 9. Display results
print("\nDUPLICATES REMOVED:", duplicates_removed)

print("Cleaned Dataset Shape:", df_cleaned.shape)

print("Remaining Duplicates:", remaining_duplicates)

print("Missing Values After Cleaning:", missing_after)

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")
print("- dataset/diabetes_cleaned.csv")
print("- outputs/logs/stage_3_data_cleaning.json")

print("\nSTEP 3 COMPLETED!")

if not stage_passed:
    raise ValueError(
        "Data cleaning verification failed. Check the dataset."
    )