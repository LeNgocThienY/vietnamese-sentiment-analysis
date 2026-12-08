"""TF-IDF + Logistic Regression baseline.

    python src/baseline.py
"""
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from config import OUT, SEED
from data import load_hard_set, load_splits
from metrics import save_run
from preprocess import tokenize


def build_pipeline():
    return make_pipeline(
        TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                        sublinear_tf=True),
        LogisticRegression(C=10, max_iter=2000),
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, _, test = load_splits()
    hard = load_hard_set()

    model = build_pipeline()
    start = time.time()
    model.fit(train["text"], train["label"])
    train_seconds = time.time() - start

    save_run("tfidf", SEED, test["label"], model.predict(test["text"]), hard,
             model.predict_proba(hard["text"]), train_seconds)
    joblib.dump(model, OUT / "tfidf.joblib")


if __name__ == "__main__":
    main()
