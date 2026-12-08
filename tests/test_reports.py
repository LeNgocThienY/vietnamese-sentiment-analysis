import pandas as pd

from analyze_errors import by_category, by_sentence
from compare import summarize


def test_summarize_reports_mean_and_std_over_seeds():
    runs = pd.DataFrame([
        {"model": "phobert", "seed": s, "test_acc": a, "test_macro_f1": a, "test_f1_negative": a,
         "test_f1_neutral": a, "test_f1_positive": a, "hard_acc": a}
        for s, a in [(42, 0.90), (22, 0.92)]
    ])
    row = summarize(runs).iloc[0]
    assert row["Accuracy"].startswith("0.9100 ± ")
    assert row["Seeds"] == 2


def _runs():
    return pd.DataFrame({
        "model": ["tfidf"] * 2 + ["phobert"] * 2,
        "category": ["negation", "plain"] * 2,
        "text": ["a", "b"] * 2,
        "label": [0, 1] * 2,
        "correct": [False, True, True, True],
    })


def test_by_category_has_overall_row():
    table = by_category(_runs())
    assert table.loc["negation", "phobert"] == 1.0
    assert table.loc["all", "tfidf"] == 0.5


def test_by_sentence_shape():
    assert len(by_sentence(_runs())) == 2
