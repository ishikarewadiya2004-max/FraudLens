
import pandas as pd
from pathlib import Path

# Locate dataset
BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "dataset" / "transactions.csv"

# Load complete dataset
df = pd.read_csv(file_path)

print("\n========== FRAUDLENS DATA ANALYSIS ==========")

# Basic information
print("\nDataset loaded successfully!")
print("Total transactions:", len(df))
print("Total columns:", len(df.columns))

# Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# Count genuine and fraudulent transactions
print("\nTransaction Classification:")
print(df["Class"].value_counts())

genuine_count = (df["Class"] == 0).sum()
fraud_count = (df["Class"] == 1).sum()

total_count = len(df)

# Calculate percentages
genuine_percentage = (genuine_count / total_count) * 100
fraud_percentage = (fraud_count / total_count) * 100

print("\n========== FINAL RESULTS ==========")

print("Total Transactions:", total_count)
print("Genuine Transactions:", genuine_count)
print("Fraudulent Transactions:", fraud_count)

print("Genuine Percentage:", round(genuine_percentage, 2), "%")
print("Fraud Percentage:", round(fraud_percentage, 2), "%")

print("\n========== ANALYSIS COMPLETED ==========")

