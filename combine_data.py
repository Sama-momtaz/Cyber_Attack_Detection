
import pandas as pd
import numpy as np
from pathlib import Path

# Get the project folder automatically
BASE_DIR = Path(__file__).resolve().parent

# Dataset folder
DATASET_DIR = BASE_DIR / "dataset"

files = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

allowed_labels = [
    "BENIGN",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan"
]

dataframes = []

for file in files:
    path = DATASET_DIR / file

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    print("Reading:", file)

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()

    # Keep only the selected classes
    df = df[df["Label"].isin(allowed_labels)]

    dataframes.append(df)

# Combine all selected data
data = pd.concat(dataframes, ignore_index=True)

# Clean invalid numeric values
numeric_columns = data.select_dtypes(include="number").columns
data[numeric_columns] = data[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

data = data.dropna().drop_duplicates()

# Verify selected classes
print("\nFinal dataset shape:", data.shape)
print("\nAttack distribution:")
print(data["Label"].value_counts())

# Save combined dataset
output = DATASET_DIR / "final_dataset.csv"
data.to_csv(output, index=False)

print("\nFinal dataset saved successfully!")
