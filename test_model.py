
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

print("=" * 50)
print("       CYBER ATTACK DETECTION - MODEL TEST")
print("=" * 50)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "cyber_attack_model_v3.pkl"
)

DATA_PATH = (
    BASE_DIR
    / "independent_test"
    / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
)

# Check files
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Test data not found: {DATA_PATH}")

# Load trained model
print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

# Load unseen test data
print("\nLoading test data...")

df = pd.read_csv(DATA_PATH, nrows=10000)

df.columns = df.columns.str.strip()
df["Label"] = df["Label"].astype(str).str.strip()

# Select features and actual labels
y_test = df["Label"]

features = list(model.feature_names_in_)

missing_features = set(features) - set(df.columns)

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X_test = df[features].copy()

# Clean data
X_test = X_test.apply(
    pd.to_numeric,
    errors="coerce"
)

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

X_test = X_test.fillna(0)

# Predict attacks
print("\nPredicting attack types...")

predictions = model.predict(X_test)

# Compare predictions
print("\nActual vs Predicted:")

results = pd.DataFrame({
    "Actual": y_test.reset_index(drop=True),
    "Predicted": predictions
})

print(results.head(20))

print("\nPrediction Distribution:")
print(pd.Series(predictions).value_counts())

print("\nTesting completed!")
print("=" * 50)
