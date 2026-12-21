
from pathlib import Path
import joblib

# Get the project folder automatically
BASE_DIR = Path(__file__).resolve().parent

# Models folder
MODELS_DIR = BASE_DIR / "models"

models = [
    "cyber_attack_model.pkl",
    "cyber_attack_model_v2.pkl",
    "cyber_attack_model_v3.pkl"
]

for name in models:
    path = MODELS_DIR / name

    print("\n" + "=" * 50)
    print("MODEL:", name)

    if not path.exists():
        print("Model file not found:", path)
        continue

    model = joblib.load(path)

    print("Model type:", type(model).__name__)
    print("Classes:", model.classes_)
    print("Number of features:", len(model.feature_names_in_))
    print("First 10 features:", model.feature_names_in_[:10])
