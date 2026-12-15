import os
import json
import time
import platform
import pandas as pd
import numpy as np
import sklearn
import matplotlib
import seaborn

from pathlib import Path
from datetime import datetime


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
LOG_DIR = OUTPUT_DIR / "logs"
PLOT_DIR = OUTPUT_DIR / "plots"

LOG_DIR.mkdir(parents=True, exist_ok=True)

print("INITIAL PROJECT MILESTONE LOGGING STARTED")


# Common logging function
def save_stage_log(stage_number, stage_name, action_taken,
                   input_shape, output_summary, stage_passed,
                   duration_ms, notes):

    log_data = {
        "stage_number": stage_number,
        "stage_name": stage_name,
        "action_taken": action_taken,
        "input_shape": input_shape,
        "output_summary": output_summary,
        "stage_passed": bool(stage_passed),
        "run_id": "diabetes-risk-prediction-001",
        "timestamp": datetime.now().isoformat(),
        "duration_ms": duration_ms,
        "notes": notes,
        "data_version": "diabetes_cleaned_v1"
    }

    filename = f"stage_{stage_number}_{stage_name.lower().replace(' ', '_')}.json"

    with open(LOG_DIR / filename, "w", encoding="utf-8") as file:
        json.dump(log_data, file, indent=4)

    print(f"Stage {stage_number} Log Saved: {filename}")


# ==========================================
# STAGE 1: ENVIRONMENT SETUP
# ==========================================

start_time = time.time()

required_libraries = {
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit-learn": sklearn.__version__,
    "matplotlib": matplotlib.__version__,
    "seaborn": seaborn.__version__
}

stage_1_passed = all(
    version is not None
    for version in required_libraries.values()
)

save_stage_log(
    1,
    "Environment Setup",
    [
        "Verified Python environment",
        "Verified required Python libraries"
    ],
    None,
    {
        "python_version": platform.python_version(),
        "libraries": required_libraries
    },
    stage_1_passed,
    round((time.time() - start_time) * 1000, 2),
    "Required project libraries imported successfully."
)


# ==========================================
# STAGE 2: DATASET INSPECTION
# ==========================================

start_time = time.time()

original_path = DATA_DIR / "diabetes_prediction_dataset.csv"

original_df = pd.read_csv(original_path)

stage_2_passed = (
    len(original_df) == 100000
    and "diabetes" in original_df.columns
)

save_stage_log(
    2,
    "Dataset Inspection",
    [
        "Loaded original diabetes dataset",
        "Checked dataset dimensions",
        "Checked column names and data types",
        "Examined diabetes class distribution"
    ],
    list(original_df.shape),
    {
        "rows": int(original_df.shape[0]),
        "columns": int(original_df.shape[1]),
        "column_names": original_df.columns.tolist(),
        "data_types": {
            column: str(dtype)
            for column, dtype in original_df.dtypes.items()
        },
        "diabetes_distribution": {
            str(key): int(value)
            for key, value in original_df["diabetes"].value_counts().items()
        }
    },
    stage_2_passed,
    round((time.time() - start_time) * 1000, 2),
    "Original dataset inspection completed."
)


# ==========================================
# STAGE 3: DATA CLEANING
# Already logged by data_cleaning.py
# ==========================================
# Load cleaned dataset for EDA logging
cleaned_path = DATA_DIR / "diabetes_cleaned.csv"
cleaned_df = pd.read_csv(cleaned_path)


# ==========================================
# STAGE 4: EXPLORATORY DATA ANALYSIS
# ==========================================

start_time = time.time()

required_plots = [
    "diabetes_distribution.png",
    "age_distribution.png",
    "bmi_distribution.png",
    "hba1c_distribution.png",
    "glucose_distribution.png",
    "gender_distribution.png",
    "smoking_distribution.png",
    "correlation_heatmap.png"
]

available_plots = [
    filename
    for filename in required_plots
    if (PLOT_DIR / filename).exists()
]

stage_4_passed = len(available_plots) == len(required_plots)

save_stage_log(
    4,
    "Exploratory Data Analysis",
    [
        "Generated distribution plots",
        "Analyzed numerical feature distributions",
        "Generated correlation heatmap",
        "Reviewed feature correlations"
    ],
    list(cleaned_df.shape),
    {
        "required_plots": len(required_plots),
        "generated_plots": len(available_plots),
        "plot_files": available_plots,
        "all_plots_generated": stage_4_passed
    },
    stage_4_passed,
    round((time.time() - start_time) * 1000, 2),
    "EDA plots verified from the project outputs folder."
)


print("\nINITIAL MILESTONE LOGGING COMPLETED!")

print("\nGenerated JSON Logs:")

for filename in sorted(os.listdir(LOG_DIR)):
    if filename.startswith(("stage_1_", "stage_2_", "stage_3_", "stage_4_")):
        print("-", filename)

print("\nSTEP 8.3 COMPLETED!")