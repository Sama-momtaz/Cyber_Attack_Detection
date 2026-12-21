
import pandas as pd
from pathlib import Path

# Get project directory automatically
BASE_DIR = Path(__file__).resolve().parent

file_path = BASE_DIR / "dataset" / "Tuesday-WorkingHours.pcap_ISCX.csv"

if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found: {file_path}")

df = pd.read_csv(file_path, low_memory=False)
df.columns = df.columns.str.strip()

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nData Types:")
print(df.dtypes.value_counts())

print("\nNon-Numeric Columns:")
print(df.select_dtypes(exclude=["number"]).columns.tolist())

print("\nInfinite Values:")
numeric_df = df.select_dtypes(include=["number"])
print(numeric_df.isin([float("inf"), float("-inf")]).sum().sum())

print("\nLabel Distribution:")
print(df["Label"].value_counts())
