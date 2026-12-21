
import pandas as pd
import numpy as np
from pathlib import Path

# Get the project folder automatically
BASE_DIR = Path(__file__).resolve().parent

# Dataset path
file_path = BASE_DIR / "dataset" / "final_dataset.csv"

if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

print("Loading final dataset...")
df = pd.read_csv(file_path, low_memory=False)

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nAttack distribution:")
print(df["Label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum().sum())

numeric_data = df.select_dtypes(include="number")

print("\nInfinite values:")
print(np.isinf(numeric_data).sum().sum())

print("\nData types:")
print(df.dtypes.value_counts())
