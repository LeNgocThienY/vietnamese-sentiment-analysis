import argparse

import pytest

pytest.importorskip("transformers")


def test_training_arguments_are_accepted():
    from train_bert import make_training_args

    args = argparse.Namespace(epochs=1, lr=2e-5, batch_size=8, seed=1)
    training_args = make_training_args("phobert", args)
    assert training_args.metric_for_best_model == "macro_f1"


def test_class_weights_favour_the_rare_class():
    from train_bert import class_weights

    weights = class_weights([0] * 50 + [1] * 5 + [2] * 45)
    assert weights[1] > weights[0] and weights[1] > weights[2]
    assert abs(float(weights.mean()) - 1.0) < 1e-6


def test_run_name_marks_experiments():
    from train_bert import run_name

    base = argparse.Namespace(model="phobert", class_weight=False, unaccented=0.0)
    assert run_name(base) == "phobert"
    both = argparse.Namespace(model="phobert", class_weight=True, unaccented=0.3)
    assert run_name(both) == "phobert-cw-aug"


def test_weighted_trainer_trains_a_tiny_model(tmp_path):
    import torch
    from datasets import Dataset
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        TrainingArguments,
        default_data_collator,
    )

    from train_bert import WeightedTrainer

    torch.manual_seed(0)
    model = BertForSequenceClassification(BertConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, num_labels=3))
    data = Dataset.from_dict({"input_ids": [[1, 2, 3, 4]] * 12, "attention_mask": [[1] * 4] * 12,
                              "label": [0, 1, 2] * 4})
    args = TrainingArguments(output_dir=str(tmp_path), num_train_epochs=1, report_to="none",
                             per_device_train_batch_size=4, use_cpu=True, save_strategy="no")
    trainer = WeightedTrainer(weights=torch.tensor([0.5, 2.0, 0.5]), model=model, args=args,
                              train_dataset=data, data_collator=default_data_collator)
    assert trainer.train().training_loss > 0
