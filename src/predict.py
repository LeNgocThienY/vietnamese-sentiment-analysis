"""Predict the sentiment of a sentence with a trained model.

    python src/predict.py --model tfidf "giảng viên dạy không hề khó hiểu"
    python src/predict.py --model bilstm "..."
    python src/predict.py --model phobert "..."      # needs --save during training
"""
import argparse
from collections.abc import Callable

from config import LABELS, OUT, SEED, TRANSFORMERS

RNN_MODELS = ["lstm", "gru", "bilstm", "bigru"]
MODELS = ["tfidf", *RNN_MODELS, *TRANSFORMERS]


def load_predictor(name: str) -> Callable[[str], dict[str, float]]:
    """Load a trained model and return a function text -> {label: probability}."""
    if name == "tfidf":
        import joblib

        pipeline = joblib.load(OUT / "tfidf.joblib")
        return lambda text: dict(zip(LABELS, pipeline.predict_proba([text])[0].tolist()))

    if name in TRANSFORMERS:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from preprocess import normalize, segment

        path = OUT / f"{name}_final"
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        prepare = segment if name == "phobert" else normalize

        def predict_transformer(text: str) -> dict[str, float]:
            inputs = tokenizer(prepare(text), return_tensors="pt", truncation=True,
                               max_length=256)
            with torch.no_grad():
                probabilities = model(**inputs).logits.softmax(-1)[0].tolist()
            return dict(zip(LABELS, probabilities))

        return predict_transformer

    import torch

    from models import SentimentRNN
    from rnn_data import encode

    checkpoint = torch.load(OUT / f"{name}_s{SEED}.pt")
    args, vocab = checkpoint["args"], checkpoint["vocab"]
    model = SentimentRNN(len(vocab), args["cell"], args["bidirectional"])
    model.load_state_dict(checkpoint["state"])
    model.eval()

    def predict_rnn(text: str) -> dict[str, float]:
        ids = encode(text, vocab, args["max_len"])
        with torch.no_grad():
            logits = model(torch.tensor([ids]), torch.tensor([len(ids)]))
        return dict(zip(LABELS, logits.softmax(-1)[0].tolist()))

    return predict_rnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="tfidf")
    parser.add_argument("text")
    args = parser.parse_args()
    probabilities = load_predictor(args.model)(args.text)
    best = max(probabilities, key=probabilities.get)
    print(f"{best} ({', '.join(f'{k} {v:.2f}' for k, v in probabilities.items())})")


if __name__ == "__main__":
    main()
