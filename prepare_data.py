
import pandas as pd
import numpy as np
from pathlib import Path

# Get project folder automatically
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths
DATASET_DIR = BASE_DIR / "dataset"

file_path = DATASET_DIR / "Tuesday-WorkingHours.pcap_ISCX.csv"
output_path = DATASET_DIR / "cleaned_tuesday.csv"

if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

print("Loading dataset...")

df = pd.read_csv(file_path, low_memory=False)
df.columns = df.columns.str.strip()

print("Original shape:", df.shape)

# Replace infinite values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove rows with missing values
df.dropna(inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Remove rows with invalid labels
df["Label"] = df["Label"].astype(str).str.strip()

print("\nCleaned shape:", df.shape)

print("\nAttack distribution:")
print(df["Label"].value_counts())

print("\nMissing values:", df.isnull().sum().sum())

print("\nCleaning completed successfully!")

# Save cleaned dataset
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved to:", output_path)
