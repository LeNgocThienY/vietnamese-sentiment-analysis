"""Vocabulary, encoding and batching for the recurrent models."""
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import Dataset

from models import PAD, UNK
from preprocess import tokenize


def build_vocab(texts, min_freq: int = 2) -> dict[str, int]:
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, count in counts.items():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(token, UNK) for token in tokenize(text)][:max_len]
    return ids or [UNK]


class ReviewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: dict[str, int], max_len: int):
        self.ids = [encode(text, vocab, max_len) for text in df["text"]]
        self.labels = df["label"].tolist()

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        return self.ids[i], self.labels[i]


def collate(batch):
    """Pad a batch to its longest sequence; returns (ids, lengths, labels)."""
    lengths = torch.tensor([len(ids) for ids, _ in batch])
    padded = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for row, (ids, _) in enumerate(batch):
        padded[row, : len(ids)] = torch.tensor(ids)
    return padded, lengths, torch.tensor([label for _, label in batch], dtype=torch.long)
