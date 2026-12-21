
import os
import glob
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 60)
print("       CYBER ATTACK DETECTION - MODEL V2")
print("=" * 60)

# Project paths
BASE_PATH = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_PATH, "dataset", "final_dataset.csv"
)

TEST_FOLDER = os.path.join(
    BASE_PATH, "independent_test"
)

MODELS_FOLDER = os.path.join(
    BASE_PATH, "models"
)

os.makedirs(MODELS_FOLDER, exist_ok=True)

MODEL_PATH = os.path.join(
    MODELS_FOLDER, "cyber_attack_model_v2.pkl"
)

LABELS = [
    "BENIGN",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan",
    "Web Attack - Brute Force",
    "Web Attack - XSS"
]

CHUNK_SIZE = 50000
CHUNK_SAMPLE = 1000
MAX_PER_CLASS = 10000


# Normalize labels
def normalize_label(value):

    label = str(value).strip()
    lower = label.casefold()

    if lower == "benign":
        return "BENIGN"

    if lower == "ftp-patator":
        return "FTP-Patator"

    if lower == "ssh-patator":
        return "SSH-Patator"

    if lower == "portscan":
        return "PortScan"

    if "brute force" in lower:
        return "Web Attack - Brute Force"

    if "xss" in lower:
        return "Web Attack - XSS"

    return "EXCLUDED"


# Locate Web Attack dataset
web_files = glob.glob(
    os.path.join(
        TEST_FOLDER,
        "*Thursday*Morning*WebAttacks*.csv"
    )
)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Main dataset not found: {DATASET_PATH}"
    )

if not web_files:
    raise FileNotFoundError(
        "Thursday WebAttacks file not found!"
    )

sources = [
    DATASET_PATH,
    web_files[0]
]

print("\nTraining sources:")

for source in sources:
    print(os.path.basename(source))

samples = []

# Read datasets in chunks
for source in sources:

    print("\nReading:", os.path.basename(source))

    for chunk in pd.read_csv(
        source,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError("Label column missing!")

        chunk["Label"] = (
            chunk["Label"]
            .apply(normalize_label)
        )

        for label in LABELS:

            part = chunk[chunk["Label"] == label]

            if len(part) > 0:

                samples.append(
                    part.sample(
                        n=min(len(part), CHUNK_SAMPLE),
                        random_state=42
                    )
                )

        print("Processed a chunk...")

# Combine samples
print("\nCombining training samples...")

if not samples:
    raise ValueError("No training samples found!")

df = pd.concat(
    samples,
    ignore_index=True
)

# Apply global class limit
class_samples = []

for label in LABELS:

    part = df[df["Label"] == label]

    if len(part) > MAX_PER_CLASS:
        part = part.sample(
            n=MAX_PER_CLASS,
            random_state=42
        )

    if len(part) == 0:
        raise ValueError(
            f"No samples found for class: {label}"
        )

    class_samples.append(part)

df = pd.concat(
    class_samples,
    ignore_index=True
)

df = df.drop_duplicates()

print("\nFinal dataset shape:", df.shape)

print("\nClass Distribution:")
print(df["Label"].value_counts())

# Prepare features
print("\nPreparing features...")

X = df.drop(columns=["Label"])
y = df["Label"]

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)

# Split data
print("\nSplitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train Random Forest
print("\nTraining Random Forest V2...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=2,
    max_depth=20
)

model.fit(X_train, y_train)

# Evaluate model
print("\nEvaluating Model V2...")

y_pred = model.predict(X_test)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=LABELS
    )
)

# Save new model
joblib.dump(model, MODEL_PATH)

print("\nModel V2 saved successfully!")
print("Saved at:", MODEL_PATH)

print("\nSupported Classes:")

for label in model.classes_:
    print("-", label)

print("\n" + "=" * 60)
print("       MODEL V2 TRAINING COMPLETED")
print("=" * 60)
