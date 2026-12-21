
import os
import glob
import joblib
import pandas as pd
from pathlib import Path

print("=" * 60)
print("       INDEPENDENT TEST DATA INSPECTION")
print("=" * 60)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

TEST_FOLDER = BASE_DIR / "independent_test"
MODEL_PATH = BASE_DIR / "models" / "cyber_attack_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not TEST_FOLDER.exists():
    raise FileNotFoundError(f"Test folder not found: {TEST_FOLDER}")

print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)
model_features = list(model.feature_names_in_)

print("Model loaded successfully!")
print("Expected features:", len(model_features))

files = glob.glob(str(TEST_FOLDER / "*.csv"))

if not files:
    print("\nERROR: No CSV files found!")
    raise SystemExit

for file_path in files:

    filename = os.path.basename(file_path)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    # Read column names only
    header = pd.read_csv(file_path, nrows=0)

    original_columns = list(header.columns)
    columns = [c.strip() for c in original_columns]

    print("\nTotal columns:", len(columns))

    # Find Label column
    label_columns = [
        c for c in original_columns if c.strip() == "Label"
    ]

    if not label_columns:
        print("ERROR: Label column not found!")
        continue

    label_column = label_columns[0]

    # Compare model features
    features = [
        c.strip() for c in original_columns
        if c.strip() != "Label"
    ]

    missing = set(model_features) - set(features)
    extra = set(features) - set(model_features)

    print("\nExpected features:", len(model_features))
    print("Available features:", len(features))

    print("Missing features:", len(missing))
    if missing:
        print(list(missing)[:15])

    print("Extra features:", len(extra))
    if extra:
        print(list(extra)[:15])

    # Count labels without loading all columns
    print("\nCounting labels...")

    label_counts = {}

    for chunk in pd.read_csv(
        file_path,
        usecols=[label_column],
        chunksize=50000
    ):
        values = chunk[label_column].astype(str).str.strip()
        counts = values.value_counts()

        for label, count in counts.items():
            label_counts[label] = (
                label_counts.get(label, 0) + int(count)
            )

    print("\nLabel Distribution:")

    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count:,}")

    print(
        "\nFeature compatibility:",
        "CHECK REQUIRED" if missing or extra else "MATCH"
    )

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)
