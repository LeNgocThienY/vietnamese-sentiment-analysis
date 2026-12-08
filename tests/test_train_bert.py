import argparse

import pytest

pytest.importorskip("transformers")


def test_training_arguments_are_accepted():
    from train_bert import make_training_args

    args = argparse.Namespace(epochs=1, lr=2e-5, batch_size=8, seed=1)
    training_args = make_training_args("phobert", args)
    assert training_args.metric_for_best_model == "macro_f1"
