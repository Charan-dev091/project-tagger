"""Final exam on the holdout data.   Run: python -m tagger.evaluate"""
import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from tagger.config import HOLDOUT_CSV, METRICS_PATH, MODEL_PATH, REVIEW_BELOW
from tagger.data import load


def main():
    saved = joblib.load(MODEL_PATH)
    texts, tags = load(HOLDOUT_CSV)
    probabilities = saved["pipeline"].predict_proba(texts)
    predicted = saved["pipeline"].classes_[probabilities.argmax(axis=1)]
    report = classification_report(tags, predicted, output_dict=True, zero_division=0)

    sure = probabilities.max(axis=1) >= REVIEW_BELOW
    tags = np.array(tags)
    short = np.array([len(t.split()) < 20 for t in texts])
    slices = {"confident": sure, "sent_to_review": ~sure, "short_text": short, "long_text": ~short}
    metrics = {
        "model": saved["name"],
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_tag_f1": {t: report[t]["f1-score"] for t in saved["pipeline"].classes_},
        "slices": {n: {"rows": int(m.sum()), "accuracy": float(accuracy_score(tags[m], predicted[m]))}
                   for n, m in slices.items() if m.any()},
    }
    metrics = json.loads(json.dumps(metrics), parse_float=lambda x: round(float(x), 3))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
