"""Metrics and result files shared by all training scripts."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from config import LABELS, OUT


def save_run(name: str, seed: int, test_true, test_pred, hard: pd.DataFrame,
             hard_proba: np.ndarray, train_seconds: float, **extra) -> dict:
    """Write ``metrics_{name}_s{seed}.json`` and ``hard_{name}_s{seed}.csv`` to outputs/.

    ``hard_proba`` has one row per hard-set sentence and one column per class.
    """
    OUT.mkdir(exist_ok=True)
    per_class = f1_score(test_true, test_pred, average=None, labels=range(len(LABELS)))
    hard_pred = hard_proba.argmax(1)
    metrics = {
        "model": name,
        "seed": seed,
        "test_acc": accuracy_score(test_true, test_pred),
        "test_macro_f1": f1_score(test_true, test_pred, average="macro"),
        **{f"test_f1_{label}": float(score) for label, score in zip(LABELS, per_class)},
        "hard_acc": accuracy_score(hard["label"], hard_pred),
        "train_seconds": round(train_seconds, 1),
        **extra,
    }
    (OUT / f"metrics_{name}_s{seed}.json").write_text(json.dumps(metrics, indent=2))

    predictions = hard.copy()
    for index, label in enumerate(LABELS):
        predictions[f"p_{label}"] = hard_proba[:, index]
    predictions["pred"] = hard_pred
    predictions.to_csv(OUT / f"hard_{name}_s{seed}.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics
