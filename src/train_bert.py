"""Fine-tune PhoBERT or XLM-R for 3-class sentiment (run on a GPU, e.g. Kaggle or Colab).

    python src/train_bert.py --model phobert --seed 42 --save
    python src/train_bert.py --model xlmr
"""
import argparse
import time

import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from config import LABELS, OUT, SEED, TRANSFORMERS
from data import load_hard_set, load_splits
from metrics import save_run
from preprocess import normalize, segment


def compute_metrics(prediction) -> dict[str, float]:
    pred = prediction.predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(prediction.label_ids, pred),
        "macro_f1": f1_score(prediction.label_ids, pred, average="macro"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(TRANSFORMERS), default="phobert")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save", action="store_true", help="keep the fine-tuned model in outputs/")
    return parser.parse_args()


def make_training_args(name: str, args: argparse.Namespace) -> TrainingArguments:
    # Recent transformers versions take the warmup ratio through ``warmup_steps`` (a float < 1).
    warmup = ({"warmup_ratio": 0.1} if "warmup_ratio" in TrainingArguments.__dataclass_fields__
              else {"warmup_steps": 0.1})
    return TrainingArguments(
        output_dir=str(OUT / f"{name}_run"), num_train_epochs=args.epochs,
        learning_rate=args.lr, weight_decay=0.01, **warmup,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2, eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available(), report_to="none", seed=args.seed, save_total_limit=1,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    OUT.mkdir(exist_ok=True)
    name, checkpoint = args.model, TRANSFORMERS[args.model]
    prepare = segment if name == "phobert" else normalize  # PhoBERT expects word-segmented text

    train, val, test = load_splits()
    hard = load_hard_set()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def to_dataset(df):
        dataset = Dataset.from_dict({"text": [prepare(t) for t in df["text"]],
                                     "label": df["label"].tolist()})
        return dataset.map(lambda batch: tokenizer(batch["text"], truncation=True,
                                                   max_length=args.max_len), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
    )
    training_args = make_training_args(name, args)
    trainer = Trainer(model=model, args=training_args, train_dataset=to_dataset(train),
                      eval_dataset=to_dataset(val), processing_class=tokenizer,
                      compute_metrics=compute_metrics)
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    test_output = trainer.predict(to_dataset(test))
    hard_logits = torch.tensor(trainer.predict(to_dataset(hard)).predictions)
    save_run(name, args.seed, test["label"], test_output.predictions.argmax(-1), hard,
             hard_logits.softmax(-1).numpy(), train_seconds)
    if args.save:
        trainer.save_model(str(OUT / f"{name}_final"))
        tokenizer.save_pretrained(str(OUT / f"{name}_final"))


if __name__ == "__main__":
    main()
