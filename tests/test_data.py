import pandas as pd

from data import clean_train


def test_clean_train_drops_duplicates_and_overlap():
    train = pd.DataFrame({"text": ["a", "a", "b", "c", "d"], "label": [0, 0, 1, 2, 1]})
    validation = pd.DataFrame({"text": ["c"], "label": [2]})
    test = pd.DataFrame({"text": ["d", "e"], "label": [1, 0]})
    assert clean_train(train, validation, test)["text"].tolist() == ["a", "b"]
