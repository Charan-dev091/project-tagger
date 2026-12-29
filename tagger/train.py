"""Compare models, track every experiment, save the winner.   Run: python -m tagger.train"""
import joblib
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

from tagger.config import MIN_MACRO_F1, MODEL_PATH, SEED, TRACKING_URI, TRAIN_CSV
from tagger.data import load


def words():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")


def word_parts():
    # Pieces of words, so "segmenting" and "segmentation" look related
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)


def experiments():
    """name -> (pipeline, settings to try)"""
    logistic = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    return {
        "baseline": (Pipeline([("text", words()), ("model", DummyClassifier())]), {}),
        "naive-bayes": (Pipeline([("text", words()), ("model", ComplementNB())]),
                        {"model__alpha": [0.1, 0.3, 1.0]}),
        "logistic-words": (Pipeline([("text", words()), ("model", logistic)]),
                           {"model__C": [1, 3, 10]}),
        "logistic-words-and-parts": (
            Pipeline([("text", FeatureUnion([("words", words()), ("parts", word_parts())])),
                      ("model", logistic)]),
            {"model__C": [1, 3, 10]}),
    }


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("project-tagger")
    texts, tags = load(TRAIN_CSV)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    best_name, best = None, None
    for name, (pipeline, grid) in experiments().items():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(pipeline, grid, cv=folds, scoring="f1_macro", n_jobs=-1)
            search.fit(texts, tags)
            mlflow.log_params({"model": name, **search.best_params_})
            mlflow.log_metric("cv_macro_f1", search.best_score_)
        print(f"{name:26} practice macro F1 {search.best_score_:.3f}  {search.best_params_}")
        if best is None or search.best_score_ > best.best_score_:
            best_name, best = name, search

    if best.best_score_ < MIN_MACRO_F1:
        raise SystemExit(f"Quality gate failed: {best.best_score_:.3f} < {MIN_MACRO_F1}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"name": best_name, "pipeline": best.best_estimator_}, MODEL_PATH)
    print(f"Saved {best_name}")


if __name__ == "__main__":
    main()
