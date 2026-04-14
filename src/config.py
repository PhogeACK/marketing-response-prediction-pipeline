from pathlib import Path

# project root (go one level up from /src)
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "marketing.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
FE_PATH = BASE_DIR / "models" / "feature_engineer.pkl"