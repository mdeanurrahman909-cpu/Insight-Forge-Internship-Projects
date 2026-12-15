import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BASE_DIR / "scripts"

pipeline_steps = [
    ("Data Cleaning", "data_cleaning.py"),
    ("EDA Analysis", "eda_analysis.py"),
    ("Feature Engineering", "feature_engineering.py"),
    ("Model Training", "model_training.py"),
    ("Model Evaluation", "model_evaluation.py"),
    ("JSON Logging", "stage_logging.py")
]

print("=" * 60)
print("DIABETES RISK PREDICTION PIPELINE STARTED")
print("=" * 60)

for step_number, (step_name, script_name) in enumerate(pipeline_steps, start=1):

    print("\n" + "=" * 60)
    print(f"STEP {step_number}: {step_name}")
    print("=" * 60)

    script_path = SCRIPTS_DIR / script_name

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR
    )

    if result.returncode != 0:
        print(f"\nERROR: {step_name} FAILED!")
        sys.exit(result.returncode)

    print(f"\n{step_name} COMPLETED SUCCESSFULLY!")

print("\n" + "=" * 60)
print("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")
print("DIABETES RISK PREDICTION PIPELINE SUCCESSFUL!")
print("=" * 60)