"""Text preprocessing shared by training and inference.

Stopwords are kept on purpose: Vietnamese negators ("không", "chẳng", "chưa")
change the meaning of a sentence and must reach the model.
"""
import re
import unicodedata

# Frequent informal spellings in student feedback.
SLANG = {
    "ko": "không", "k": "không", "hok": "không", "hong": "không", "kg": "không",
    "dc": "được", "đc": "được", "j": "gì", "vs": "với", "ms": "mới", "bth": "bình thường",
    "gv": "giảng viên", "sv": "sinh viên",
}

_TOKEN = re.compile(r"[^\W_]+|[!?]")


def tokenize(text: str) -> list[str]:
    """Normalise unicode, lowercase, split into syllables and expand slang."""
    text = unicodedata.normalize("NFC", text).lower()
    return [SLANG.get(token, token) for token in _TOKEN.findall(text)]


def normalize(text: str) -> str:
    """Clean text as a single space-separated string (used before word segmentation)."""
    return " ".join(tokenize(text))


def segment(text: str) -> str:
    """Word-segment Vietnamese text (multi-syllable words joined by ``_``), as PhoBERT expects."""
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize(normalize(text))
