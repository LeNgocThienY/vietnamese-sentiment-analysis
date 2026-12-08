"""Training-set augmentation for informal Vietnamese text.

Students often type without diacritics ("khong", "giang vien") in feedback. Models pre-trained
on well-formed text see such sentences as unfamiliar, so a share of the training sentences is
added again with the diacritics removed.
"""
import unicodedata

import pandas as pd


def strip_diacritics(text: str) -> str:
    """Remove tone marks and vowel diacritics: "dạy rất hay" -> "day rat hay"."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def add_unaccented_copies(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Return ``train`` plus unaccented copies of a random ``fraction`` of its rows."""
    if fraction <= 0:
        return train
    copies = train.sample(frac=fraction, random_state=seed).copy()
    copies["text"] = copies["text"].map(strip_diacritics)
    return pd.concat([train, copies], ignore_index=True)
