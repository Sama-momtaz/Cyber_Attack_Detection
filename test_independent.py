
import os
import glob
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from sklearn.metrics import confusion_matrix

print("=" * 60)
print("       CYBER ATTACK DETECTION")
print("          INDEPENDENT TEST")
print("=" * 60)

# Project paths
BASE_PATH = Path(__file__).resolve().parent

TEST_FOLDER = BASE_PATH / "independent_test"

MODEL_PATH = (
    BASE_PATH
    / "models"
    / "cyber_attack_model_v3.pkl"
)

CHUNK_SIZE = 20000

# Check required paths
if not TEST_FOLDER.exists():
    raise FileNotFoundError(
        f"Test folder not found: {TEST_FOLDER}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

# Load trained model
print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)

features = list(model.feature_names_in_)

print("Model loaded successfully!")
print("Expected features:", len(features))

# Find test files
files = sorted(
    glob.glob(str(TEST_FOLDER / "*.csv"))
)

if not files:
    raise FileNotFoundError("No test CSV files found!")

# Overall results
total_matrix = np.zeros((2, 2), dtype=np.int64)

total_records = 0

actual_distribution = Counter()
prediction_distribution = Counter()

print("\nStarting independent testing...")

for file_path in files:

    filename = os.path.basename(file_path)

    print("\n" + "=" * 60)
    print("Testing:", filename)
    print("=" * 60)

    # Read header
    header = pd.read_csv(file_path, nrows=0)

    column_map = {
        col.strip(): col for col in header.columns
    }

    missing = [
        feature for feature in features
        if feature not in column_map
    ]

    if missing or "Label" not in column_map:
        print("ERROR: Incompatible dataset!")
        print("Missing features:", missing)
        continue

    selected_columns = [
        column_map[feature] for feature in features
    ]

    selected_columns.append(column_map["Label"])

    file_matrix = np.zeros((2, 2), dtype=np.int64)

    file_records = 0

    # Read data in small chunks
    for chunk in pd.read_csv(
        file_path,
        usecols=selected_columns,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        y_actual = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        X = chunk[features].copy()

        # Clean numeric features
        for col in features:
            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        X = X.fillna(0)

        # Predict using trained model
        predictions = model.predict(X)

        # Binary classification:
        # 0 = BENIGN
        # 1 = ATTACK

        actual_binary = (
            y_actual != "BENIGN"
        ).astype(int)

        predicted_binary = (
            predictions != "BENIGN"
        ).astype(int)

        # Calculate confusion matrix
        matrix = confusion_matrix(
            actual_binary,
            predicted_binary,
            labels=[0, 1]
        )

        file_matrix += matrix

        file_records += len(chunk)

        total_records += len(chunk)

        actual_distribution.update(
            y_actual.value_counts().to_dict()
        )

        prediction_distribution.update(
            pd.Series(predictions).value_counts().to_dict()
        )

        print(
            f"Processed {file_records:,} records..."
        )

    total_matrix += file_matrix

    print("\nFile Results:")
    print("Records:", f"{file_records:,}")
    print("Confusion Matrix:")
    print(file_matrix)

# Final evaluation
print("\n" + "=" * 60)
print("           FINAL TEST RESULTS")
print("=" * 60)

tn, fp, fn, tp = total_matrix.ravel()

accuracy = (
    (tn + tp) / total_records
    if total_records else 0
)

precision = (
    tp / (tp + fp)
    if (tp + fp) else 0
)

recall = (
    tp / (tp + fn)
    if (tp + fn) else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print("\nTotal Records:", f"{total_records:,}")

print("\nActual Label Distribution:")
for label, count in actual_distribution.most_common():
    print(f"{label}: {count:,}")

print("\nPrediction Distribution:")
for label, count in prediction_distribution.most_common():
    print(f"{label}: {count:,}")

print("\nBinary Classification Metrics:")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

print("\nConfusion Matrix:")
print("                 Predicted")
print("              BENIGN  ATTACK")
print(f"Actual BENIGN  {tn:6d}  {fp:6d}")
print(f"Actual ATTACK  {fn:6d}  {tp:6d}")

print("\n" + "=" * 60)
print("INDEPENDENT TEST COMPLETED")
print("=" * 60)
