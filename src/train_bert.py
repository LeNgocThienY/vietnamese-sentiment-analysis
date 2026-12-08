"""Fine-tune PhoBERT or XLM-R for 3-class sentiment (run on a GPU, e.g. Kaggle or Colab).

    python src/train_bert.py --model phobert --seed 42 --save
    python src/train_bert.py --model xlmr
    python src/train_bert.py --model phobert --class-weight --unaccented 0.3   # experiments
"""
import argparse
import time

import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from augment import add_unaccented_copies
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


def class_weights(labels) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1, so the rare neutral class counts more."""
    counts = torch.bincount(torch.as_tensor(list(labels)), minlength=len(LABELS)).float()
    weights = counts.sum() / (len(LABELS) * counts)
    return weights / weights.mean()


class WeightedTrainer(Trainer):
    """Trainer with a class-weighted cross-entropy loss."""

    def __init__(self, *args, weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = F.cross_entropy(outputs.logits, labels,
                               weight=self.weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def run_name(args: argparse.Namespace) -> str:
    """Name of the run in the result files: the model plus the experiment switches."""
    return args.model + ("-cw" if args.class_weight else "") + ("-aug" if args.unaccented else "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(TRANSFORMERS), default="phobert")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--class-weight", action="store_true",
                        help="weight the loss by inverse class frequency")
    parser.add_argument("--unaccented", type=float, default=0.0, metavar="FRACTION",
                        help="add copies of this fraction of train sentences without diacritics")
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
    name, checkpoint = run_name(args), TRANSFORMERS[args.model]
    # PhoBERT expects word-segmented text
    prepare = segment if args.model == "phobert" else normalize

    train, val, test = load_splits()
    train = add_unaccented_copies(train, args.unaccented, args.seed)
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
    trainer_args = dict(model=model, args=training_args, train_dataset=to_dataset(train),
                        eval_dataset=to_dataset(val), processing_class=tokenizer,
                        compute_metrics=compute_metrics)
    if args.class_weight:
        trainer = WeightedTrainer(weights=class_weights(train["label"]), **trainer_args)
    else:
        trainer = Trainer(**trainer_args)
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    test_output = trainer.predict(to_dataset(test))
    hard_logits = torch.tensor(trainer.predict(to_dataset(hard)).predictions)
    save_run(name, args.seed, test["label"], test_output.predictions.argmax(-1), hard,
             hard_logits.softmax(-1).numpy(), train_seconds,
             class_weight=args.class_weight, unaccented=args.unaccented)
    if args.save:
        trainer.save_model(str(OUT / f"{name}_final"))
        tokenizer.save_pretrained(str(OUT / f"{name}_final"))


if __name__ == "__main__":
    main()
