import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("dataset/diabetes_cleaned.csv")

# Create plots directory
os.makedirs("outputs/plots", exist_ok=True)

# Set plot style
sns.set_theme(style="whitegrid")

print("EXPLORATORY DATA ANALYSIS STARTED")

# 1. Diabetes Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="diabetes")
plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.savefig("outputs/plots/diabetes_distribution.png")
plt.close()

# 2. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("outputs/plots/age_distribution.png")
plt.close()

# 3. BMI Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="bmi", bins=30, kde=True)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.savefig("outputs/plots/bmi_distribution.png")
plt.close()

# 4. HbA1c Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="HbA1c_level", bins=30, kde=True)
plt.title("HbA1c Level Distribution")
plt.xlabel("HbA1c Level")
plt.ylabel("Frequency")
plt.savefig("outputs/plots/hba1c_distribution.png")
plt.close()

# 5. Blood Glucose Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="blood_glucose_level", bins=30, kde=True)
plt.title("Blood Glucose Distribution")
plt.xlabel("Blood Glucose Level")
plt.ylabel("Frequency")
plt.savefig("outputs/plots/glucose_distribution.png")
plt.close()

# 6. Gender Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="gender")
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Records")
plt.savefig("outputs/plots/gender_distribution.png")
plt.close()

# 7. Smoking History Distribution
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="smoking_history")
plt.title("Smoking History Distribution")
plt.xlabel("Smoking History")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/plots/smoking_distribution.png")
plt.close()

print("\nEDA DISTRIBUTION PLOTS GENERATED SUCCESSFULLY!")

print("\nGenerated Plot Files:")
for file in os.listdir("outputs/plots"):
    print(file)

print("\nSTEP 4.1 COMPLETED!")
# 8. Correlation Heatmap
plt.figure(figsize=(10, 7))

numeric_df = df.select_dtypes(include=["number"])

correlation_matrix = numeric_df.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("outputs/plots/correlation_heatmap.png")
plt.close()

print("\nCORRELATION HEATMAP GENERATED SUCCESSFULLY!")