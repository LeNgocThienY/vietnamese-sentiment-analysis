"""One recurrent classifier; the cell type and direction are configurable."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import NUM_CLASSES

PAD, UNK = 0, 1


class SentimentRNN(nn.Module):
    """Embedding -> (Bi)LSTM/GRU over packed sequences -> max+mean pooling -> linear.

    Packing makes the RNN skip padding, and the pooling is masked, so the output
    does not depend on how much padding a batch has.
    """

    def __init__(self, vocab_size: int, cell: str = "lstm", bidirectional: bool = False,
                 emb_dim: int = 128, hidden: int = 128, layers: int = 2, dropout: float = 0.4,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = rnn(emb_dim, hidden, num_layers=layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim * 2, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        output, _ = self.rnn(packed)
        output, _ = pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
        mask = (x != PAD).unsqueeze(-1)
        max_pool = output.masked_fill(~mask, float("-inf")).max(1).values
        mean_pool = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(self.dropout(torch.cat([max_pool, mean_pool], dim=1)))
