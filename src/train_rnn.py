"""Train an LSTM or GRU classifier (optionally bidirectional).

    python src/train_rnn.py --cell lstm --seed 42
    python src/train_rnn.py --cell lstm --bidirectional
"""
import argparse
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from config import NUM_CLASSES, OUT, SEED
from data import load_hard_set, load_splits
from metrics import save_run
from models import SentimentRNN
from rnn_data import ReviewDataset, build_vocab, collate

WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0


@torch.no_grad()
def predict(model, loader, device, loss_fn=None):
    """Return (mean loss or None, class probabilities, labels) over a loader."""
    model.eval()
    total_loss, probas, labels = 0.0, [], []
    for x, lengths, y in loader:
        logits = model(x.to(device), lengths)
        if loss_fn is not None:
            total_loss += loss_fn(logits, y.to(device)).item() * len(y)
        probas.append(logits.softmax(-1).cpu().numpy())
        labels += y.tolist()
    mean_loss = total_loss / len(labels) if loss_fn is not None else None
    return mean_loss, np.concatenate(probas), np.array(labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--patience", type=int, default=4,
                        help="epochs without validation improvement before stopping")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = ("bi" if args.bidirectional else "") + args.cell
    OUT.mkdir(exist_ok=True)

    train, val, test = load_splits()
    hard = load_hard_set()
    vocab = build_vocab(train["text"])

    def make_loader(df, shuffle=False):
        dataset = ReviewDataset(df, vocab, args.max_len)
        return DataLoader(dataset, args.batch_size, shuffle=shuffle, collate_fn=collate)

    train_loader, val_loader = make_loader(train, shuffle=True), make_loader(val)
    test_loader, hard_loader = make_loader(test), make_loader(hard)

    model = SentimentRNN(len(vocab), args.cell, args.bidirectional).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    checkpoint = OUT / f"{name}_s{args.seed}.pt"
    best_loss, stale_epochs, start = float("inf"), 0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, lengths, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x.to(device), lengths), y.to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        val_loss, val_proba, val_true = predict(model, val_loader, device, loss_fn)
        val_f1 = f1_score(val_true, val_proba.argmax(1), average="macro")
        print(f"epoch {epoch}: val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f}")
        if val_loss < best_loss:
            best_loss, stale_epochs = val_loss, 0
            torch.save({"state": model.state_dict(), "vocab": vocab, "args": vars(args)},
                       checkpoint)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break
    train_seconds = time.time() - start

    model.load_state_dict(torch.load(checkpoint)["state"])
    test_loss, test_proba, test_true = predict(model, test_loader, device, loss_fn)
    _, hard_proba, _ = predict(model, hard_loader, device)
    save_run(name, args.seed, test_true, test_proba.argmax(1), hard, hard_proba,
             train_seconds, test_loss=test_loss, num_classes=NUM_CLASSES)


if __name__ == "__main__":
    main()
