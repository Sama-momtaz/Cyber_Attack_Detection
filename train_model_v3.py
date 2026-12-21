
import os
import glob
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("=" * 60)
print("       CYBER ATTACK DETECTION - MODEL V3")
print("=" * 60)

# Project paths (portable across different computers)
BASE = os.path.dirname(os.path.abspath(__file__))

MAIN_FILE = os.path.join(BASE, "dataset", "final_dataset.csv")
WEB_FOLDER = os.path.join(BASE, "independent_test")
MODEL_FILE = os.path.join(BASE, "models", "cyber_attack_model_v3.pkl")

os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)

CHUNK_SIZE = 50000
SAMPLE_PER_CHUNK = 1000
MAX_PER_CLASS = 10000

LABELS = [
    "BENIGN",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan",
    "Web Attack - Brute Force",
    "Web Attack - XSS"
]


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


def load_samples(path, allowed_labels):
    samples = []

    print("\nReading:", os.path.basename(path))

    for chunk in pd.read_csv(
        path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError("Label column missing!")

        chunk["Label"] = chunk["Label"].apply(normalize_label)

        for label in allowed_labels:
            part = chunk[chunk["Label"] == label]

            if len(part):
                samples.append(
                    part.sample(
                        n=min(len(part), SAMPLE_PER_CHUNK),
                        random_state=42
                    )
                )

        print("Processed a chunk...")

    if not samples:
        raise ValueError(f"No usable samples in {path}")

    return pd.concat(samples, ignore_index=True)


def limit_classes(df):
    result = []

    for label in LABELS:
        part = df[df["Label"] == label]

        if len(part) > MAX_PER_CLASS:
            part = part.sample(
                n=MAX_PER_CLASS,
                random_state=42
            )

        if len(part):
            result.append(part)

    if not result:
        raise ValueError("No supported classes found!")

    return pd.concat(result, ignore_index=True)


# Locate web dataset
web_files = glob.glob(
    os.path.join(WEB_FOLDER, "*Thursday*Morning*WebAttacks*.csv")
)

if not os.path.exists(MAIN_FILE):
    raise FileNotFoundError(
        f"Main dataset not found: {MAIN_FILE}"
    )

if not web_files:
    raise FileNotFoundError(
        "Thursday Morning WebAttacks dataset not found!"
    )

# Load sources
main_labels = [
    "BENIGN",
    "FTP-Patator",
    "SSH-Patator",
    "PortScan"
]

web_labels = [
    "Web Attack - Brute Force",
    "Web Attack - XSS"
]

print("\nLoading main dataset...")
main_df = limit_classes(load_samples(MAIN_FILE, main_labels))

print("\nLoading web attacks...")
web_df = limit_classes(load_samples(web_files[0], web_labels))

# Split each source separately
print("\nSplitting data into train and test...")

main_train, main_test = train_test_split(
    main_df,
    test_size=0.20,
    random_state=42,
    stratify=main_df["Label"]
)

web_train, web_test = train_test_split(
    web_df,
    test_size=0.20,
    random_state=42,
    stratify=web_df["Label"]
)

train_df = pd.concat(
    [main_train, web_train],
    ignore_index=True
)

test_df = pd.concat(
    [main_test, web_test],
    ignore_index=True
)

print("\nTraining distribution:")
print(train_df["Label"].value_counts())

print("\nTesting distribution:")
print(test_df["Label"].value_counts())

# Prepare features
X_train = train_df.drop(columns=["Label"])
y_train = train_df["Label"]

X_test = test_df.drop(columns=["Label"])
y_test = test_df["Label"]

# Align columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# Train
print("\nTraining Random Forest V3...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

# Evaluate
print("\nEvaluating Model V3...")

predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(
    y_test, predictions, average="weighted", zero_division=0
))
print("Recall:", recall_score(
    y_test, predictions, average="weighted", zero_division=0
))
print("Weighted F1:", f1_score(
    y_test, predictions, average="weighted", zero_division=0
))
print("Macro F1:", f1_score(
    y_test, predictions, average="macro", labels=LABELS, zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=LABELS,
    zero_division=0
))

print("\nConfusion Matrix:")
print("Class order:", LABELS)
print(confusion_matrix(
    y_test,
    predictions,
    labels=LABELS
))

# Save model
joblib.dump(model, MODEL_FILE)

print("\nModel V3 saved successfully!")
print("Saved at:", MODEL_FILE)
print("\nTraining completed!")
print("=" * 60)
