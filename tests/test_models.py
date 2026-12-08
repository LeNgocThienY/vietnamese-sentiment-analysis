import torch

from models import SentimentRNN


def _batch():
    return torch.tensor([[5, 6, 7, 0, 0], [3, 4, 5, 6, 7]]), torch.tensor([3, 5])


def test_output_shape_all_variants():
    x, lengths = _batch()
    for cell in ("lstm", "gru"):
        for bidirectional in (False, True):
            model = SentimentRNN(20, cell, bidirectional, emb_dim=8, hidden=8)
            assert model(x, lengths).shape == (2, 3)


def test_padding_does_not_change_output():
    model = SentimentRNN(20, "lstm", True, emb_dim=8, hidden=8).eval()
    with torch.no_grad():
        short = model(torch.tensor([[5, 6, 7]]), torch.tensor([3]))
        padded = model(torch.tensor([[5, 6, 7, 0, 0, 0]]), torch.tensor([3]))
    assert torch.allclose(short, padded, atol=1e-5)
