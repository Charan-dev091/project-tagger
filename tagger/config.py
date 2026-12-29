from pathlib import Path

ROOT = Path(__file__).parent.parent
TRAIN_CSV = ROOT / "data" / "dataset.csv"
HOLDOUT_CSV = ROOT / "data" / "holdout.csv"
MODEL_PATH = ROOT / "models" / "tagger.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"

TAGS = ["computer-vision", "mlops", "natural-language-processing", "other"]
SEED = 42
MIN_MACRO_F1 = 0.65     # quality gate: a weaker model is never saved
REVIEW_BELOW = 0.50     # less confident predictions go to a human
