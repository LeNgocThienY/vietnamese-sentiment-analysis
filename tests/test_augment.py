import pandas as pd

from augment import add_unaccented_copies, strip_diacritics


def test_strip_diacritics():
    text = "Giảng viên dạy rất hay, đúng giờ"
    assert strip_diacritics(text) == "Giang vien day rat hay, dung gio"


def test_add_unaccented_copies_keeps_originals_and_labels():
    train = pd.DataFrame({"text": ["thầy dạy hay", "môn này khó", "phòng nóng", "wifi yếu"],
                          "label": [2, 0, 0, 0]})
    out = add_unaccented_copies(train, 0.5, seed=1)
    assert len(out) == 6
    assert out.iloc[:4].equals(train)
    copies = out.iloc[4:]
    assert all(text.isascii() for text in copies["text"])
    for _, row in copies.iterrows():
        original = train[train["label"] == row["label"]]["text"].map(strip_diacritics)
        assert row["text"] in set(original)


def test_zero_fraction_is_a_no_op():
    train = pd.DataFrame({"text": ["thầy dạy hay"], "label": [2]})
    assert add_unaccented_copies(train, 0.0, seed=1) is train
