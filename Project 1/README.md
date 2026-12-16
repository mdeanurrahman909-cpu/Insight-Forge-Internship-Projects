# Diabetes Risk Prediction

## Project Overview

Diabetes Risk Prediction is a Machine Learning project developed as part of the Insight Forge Machine Learning Internship.

The project uses patient health information to predict the likelihood of diabetes using two machine learning classification algorithms: Logistic Regression and Random Forest.

The complete workflow includes data inspection, data cleaning, exploratory data analysis (EDA), feature engineering, model training, model evaluation, and report generation.

## Project Objectives

- Analyze patient health data to identify diabetes-related patterns.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Build machine learning classification models.
- Evaluate model performance using multiple metrics.
- Compare Logistic Regression and Random Forest.
- Generate visualizations, JSON logs, and final reports.

## Dataset

**Dataset:** `diabetes_prediction_dataset.csv`

- Original records: 100,000
- Records after cleaning: 99,999
- Features: 8 input features
- Target: `diabetes`
- Missing values: None found
- Duplicate records: 1 removed

The dataset includes information such as age, gender, BMI, hypertension, heart disease, smoking history, HbA1c level, and blood glucose level.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- PyCharm
- Git and GitHub

## Project Workflow

1. Environment Setup
2. Dataset Inspection
3. Data Cleaning
4. Exploratory Data Analysis (EDA)
5. Feature Engineering
6. Model Training
7. Model Evaluation
8. Final Report Generation

## Data Preprocessing

- Removed duplicate records.
- Checked missing and invalid values.
- Applied One-Hot Encoding to categorical features.
- Applied StandardScaler to numerical features.
- Split the dataset into training and testing sets.
- Used stratified sampling to preserve class distribution.
- Prevented data leakage by fitting the preprocessor only on training data.

**Training samples:** 79,999  
**Testing samples:** 20,000  
**Processed features:** 15

## Machine Learning Models

### 1. Logistic Regression

- Maximum iterations: 1000
- Class weight: Balanced
- Random state: 42

### 2. Random Forest Classifier

- Number of estimators: 100
- Maximum depth: 15
- Minimum samples split: 5
- Minimum samples leaf: 2
- Class weight: Balanced
- Random state: 42

## Model Evaluation Results

| Evaluation Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 77.63% | 83.68% |
| Precision | 24.25% | 29.32% |
| Recall | 76.82% | 65.18% |
| F1-Score | 36.86% | 40.45% |
| ROC-AUC | 85.38% | 84.14% |

### Model Comparison

Random Forest achieved higher accuracy, precision, and F1-score.

Logistic Regression achieved higher recall and ROC-AUC.

The results demonstrate the importance of evaluating multiple performance metrics, especially when working with imbalanced datasets.

## Project Structure

```text
Diabetes-Risk-Prediction/
│
├── dataset/
│   ├── diabetes_prediction_dataset.csv
│   └── diabetes_cleaned.csv
│
├── notebooks/
│
├── outputs/
│   ├── logs/
│   ├── models/
│   ├── plots/
│   ├── X_train_processed.csv
│   ├── X_test_processed.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   └── model_evaluation_results.csv
│
├── reports/
│   ├── Diabetes_Risk_Prediction_Task_1_Final_Report.docx
│   └── Diabetes_Risk_Prediction_Task_1_Final_Report.pdf
│
├── scripts/
│   ├── data_cleaning.py
│   ├── eda_analysis.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── stage_logging.py
│   └── run_pipeline.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Generated Outputs

The project generates:

- Cleaned dataset
- EDA distribution plots
- Correlation heatmap
- Trained machine learning models
- Preprocessing pipeline
- Confusion matrices
- ROC comparison plot
- Model evaluation results
- Seven stage-wise JSON logs
- Final PDF and DOCX reports

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mdeanurrahman909-cpu/Insight-Forge-Internship-Projects.git
```

### 2. Navigate to the Project Folder

```bash
cd Insight-Forge-Internship-Projects
cd "Project 1"
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Complete Pipeline

```bash
python scripts/run_pipeline.py
```

## Project Status

**Status:** Successfully Completed

All seven pipeline stages completed successfully, and stage-wise JSON logs were generated.

## Important Medical Disclaimer

This project is developed for educational and machine learning research purposes only.

The model is not a medical diagnostic tool and must not be used to make clinical decisions. Its predictions require further validation using appropriate clinical data and professional medical assessment.

## Author

**Md Eanur Rahman**

Insight Forge Machine Learning Internship  
Project 1 — Diabetes Risk Prediction

## Screenshots and Visual Results

### 1. Diabetes Distribution
![Diabetes Distribution](outputs/plots/diabetes_distribution.png)

### 2. Correlation Heatmap
![Correlation Heatmap](outputs/plots/correlation_heatmap.png)

### 3. ROC Curve Comparison
![ROC Curve Comparison](outputs/plots/roc_curve_comparison.png)

### 4. Logistic Regression Confusion Matrix
![Logistic Regression Confusion Matrix](outputs/plots/logistic_regression_confusion_matrix.png)

### 5. Random Forest Confusion Matrix
![Random Forest Confusion Matrix](outputs/plots/random_forest_confusion_matrix.png)
