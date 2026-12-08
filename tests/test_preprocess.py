import unicodedata

from preprocess import normalize, tokenize


def test_negation_kept():
    assert tokenize("thầy dạy không hề khó hiểu") == ["thầy", "dạy", "không", "hề", "khó", "hiểu"]


def test_slang_is_expanded():
    assert tokenize("ko hiểu , đc điểm") == ["không", "hiểu", "được", "điểm"]


def test_unicode_forms_are_equivalent():
    composed = "tuyệt vời"
    decomposed = unicodedata.normalize("NFD", composed)
    assert tokenize(composed) == tokenize(decomposed)


def test_normalize_lowercases_and_drops_punctuation():
    assert normalize("Hay QUÁ , cảm ơn cô .") == "hay quá cảm ơn cô"
