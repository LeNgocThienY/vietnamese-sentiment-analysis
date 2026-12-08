from data import load_hard_set


def test_hard_set_is_well_formed():
    hard = load_hard_set()
    assert len(hard) == 60
    assert set(hard["label"]) == {0, 1, 2}
    assert set(hard["category"]) == {"negation", "contrast", "sarcasm", "informal", "plain"}
    assert not hard["text"].duplicated().any()
