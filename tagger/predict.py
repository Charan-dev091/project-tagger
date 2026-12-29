from functools import lru_cache

import joblib

from tagger.config import MODEL_PATH, REVIEW_BELOW
from tagger.data import combine


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)["pipeline"]


def predict(title: str, description: str) -> dict:
    model = get_model()
    scores = dict(zip(model.classes_, model.predict_proba([combine(title, description)])[0]))
    tag = max(scores, key=scores.get)
    return {
        "tag": str(tag),
        "confidence": round(float(scores[tag]), 3),
        "needs_review": bool(scores[tag] < REVIEW_BELOW),
        "scores": {str(k): round(float(v), 3) for k, v in scores.items()},
    }
