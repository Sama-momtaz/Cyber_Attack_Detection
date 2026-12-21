
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib

print("=" * 50)
print("       CYBER ATTACK DETECTION - AI MODEL")
print("=" * 50)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "final_dataset.csv"

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "cyber_attack_model.pkl"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print("\nLoading dataset in small chunks...")

chunks = pd.read_csv(
    DATA_PATH,
    chunksize=50000,
    low_memory=False
)

samples = []

labels = [
    "BENIGN",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan"
]

CHUNK_SAMPLE = 1000
MAX_PER_CLASS = 10000

# Read and sample data
for chunk in chunks:

    chunk.columns = chunk.columns.str.strip()
    chunk["Label"] = chunk["Label"].astype(str).str.strip()

    for label in labels:

        part = chunk[chunk["Label"] == label]

        if len(part) > 0:
            samples.append(
                part.sample(
                    n=min(len(part), CHUNK_SAMPLE),
                    random_state=42
                )
            )

    print("Processed a chunk...")

# Combine sampled data
print("\nCombining samples...")

if not samples:
    raise ValueError("No valid samples found in the dataset!")

df = pd.concat(samples, ignore_index=True)

# Limit the total samples for each class
class_samples = []

for label in labels:

    part = df[df["Label"] == label]

    if len(part) > MAX_PER_CLASS:
        part = part.sample(
            n=MAX_PER_CLASS,
            random_state=42
        )

    if len(part) > 0:
        class_samples.append(part)

df = pd.concat(class_samples, ignore_index=True)

df = df.drop_duplicates()

print("\nSampled dataset shape:", df.shape)

print("\nClass distribution:")
print(df["Label"].value_counts())

# Prepare features
print("\nPreparing features...")

X = df.drop(columns=["Label"])
y = df["Label"]

X = X.replace([np.inf, -np.inf], np.nan)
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

# Train model
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    class_weight="balanced",
    n_jobs=2,
    max_depth=20
)

model.fit(X_train, y_train)

# Evaluate model
print("\nEvaluating model...")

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
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved at:", MODEL_PATH)

print("=" * 50)
print("          PROCESS COMPLETED")
print("=" * 50)
