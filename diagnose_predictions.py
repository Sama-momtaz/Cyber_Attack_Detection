
import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ==========================================
# 1. Project paths
# ==========================================

BASE = Path(__file__).resolve().parent

TEST_FILE = BASE / "independent_test" / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"

MODELS_DIR = BASE / "models"

MODEL_FILES = [
    "cyber_attack_model.pkl",
    "cyber_attack_model_v2.pkl",
    "cyber_attack_model_v3.pkl"
]

# ==========================================
# 2. Normalize labels
# ==========================================

def normalize_label(label):

    label = str(label).strip().lower()

    if label == "benign":
        return "BENIGN"

    if label == "ftp-patator":
        return "FTP-Patator"

    if label == "ssh-patator":
        return "SSH-Patator"

    if label == "portscan":
        return "PortScan"

    if "brute force" in label:
        return "Web Attack - Brute Force"

    if "xss" in label:
        return "Web Attack - XSS"

    return "EXCLUDED"


# ==========================================
# 3. Load dataset
# ==========================================

print("Loading dataset...")

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Test file not found: {TEST_FILE}"
    )

df = pd.read_csv(
    TEST_FILE,
    low_memory=False
)

df.columns = df.columns.str.strip()

df["Label"] = df["Label"].astype(str).str.strip()

print("\nOriginal label distribution:")
print(df["Label"].value_counts().to_string())

df["Normalized_Label"] = df["Label"].apply(
    normalize_label
)

print("\nNormalized label distribution:")
print(df["Normalized_Label"].value_counts().to_string())


# ==========================================
# 4. Select samples
# ==========================================

samples = []

for label in df["Normalized_Label"].unique():

    if label == "EXCLUDED":
        continue

    part = df[
        df["Normalized_Label"] == label
    ].head(1000)

    samples.append(part)

test_df = pd.concat(
    samples,
    ignore_index=True
)

print("\nSelected test distribution:")
print(
    test_df["Normalized_Label"]
    .value_counts()
    .to_string()
)


# ==========================================
# 5. Compare models
# ==========================================

for model_name in MODEL_FILES:

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    model_path = MODELS_DIR / model_name

    if not model_path.exists():
        print("Model file not found!")
        continue

    model = joblib.load(model_path)

    features = list(model.feature_names_in_)

    missing = set(features) - set(test_df.columns)

    if missing:
        print("Missing features:", missing)
        continue

    X = test_df[features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    predictions = model.predict(X)

    actual = test_df[
        "Normalized_Label"
    ].reset_index(drop=True)

    predicted = pd.Series(
        predictions
    ).apply(normalize_label)

    results = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    # Exclude unsupported labels
    supported_classes = list(model.classes_)

    supported_classes = [
        normalize_label(label)
        for label in supported_classes
    ]

    valid_classes = sorted(set(supported_classes))

    results = results[
        results["Actual"].isin(valid_classes)
    ].copy()

    print("\nPrediction distribution:")
    print(
        results["Predicted"]
        .value_counts()
        .to_string()
    )

    print("\nActual vs Predicted:")

    matrix = pd.crosstab(
        results["Actual"],
        results["Predicted"]
    )

    print(matrix.to_string())

    print("\nClassification Report:")

    print(
        classification_report(
            results["Actual"],
            results["Predicted"],
            labels=valid_classes,
            zero_division=0
        )
    )

    print(
        "Accuracy:",
        round(
            accuracy_score(
                results["Actual"],
                results["Predicted"]
            ) * 100,
            2
        ),
        "%"
    )

print("\nDiagnosis completed!")
