"""Summarise hard-set predictions of every trained model, per category and per sentence.

Reads ``outputs/hard_{model}_s{seed}.csv`` and writes ``outputs/hard_set_by_category.md``
(accuracy per category, averaged over seeds) and ``outputs/hard_set_sentences.csv``
(share of runs that classify each sentence correctly).
"""
import re

import pandas as pd

from compare import ORDER
from config import OUT


def load_runs() -> pd.DataFrame:
    frames = []
    for path in sorted(OUT.glob("hard_*_s*.csv")):
        match = re.fullmatch(r"hard_(.+)_s\d+\.csv", path.name)
        if match:
            frame = pd.read_csv(path)
            frame["model"] = match.group(1)
            frame["correct"] = frame["pred"] == frame["label"]
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def by_category(runs: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per category and model (mean over seeds), with an overall row."""
    table = runs.groupby(["category", "model"])["correct"].mean().unstack("model")
    table.loc["all"] = runs.groupby("model")["correct"].mean()
    known = [model for model in ORDER if model in table.columns]
    return table[known + sorted(set(table.columns) - set(ORDER))].round(2)


def by_sentence(runs: pd.DataFrame) -> pd.DataFrame:
    """Share of runs that get each sentence right, one column per model."""
    table = runs.groupby(["category", "text", "label", "model"])["correct"].mean()
    return table.unstack("model").round(2).reset_index()


def main() -> None:
    runs = load_runs()
    table = by_category(runs).to_markdown()
    (OUT / "hard_set_by_category.md").write_text(table + "\n")
    by_sentence(runs).to_csv(OUT / "hard_set_sentences.csv", index=False)
    print(table)


if __name__ == "__main__":
    main()
