"""Aggregate ``outputs/metrics_*.json`` over seeds into ``outputs/results.md``."""
import json

import pandas as pd

from config import LABELS, OUT

ORDER = ["tfidf", "lstm", "gru", "bilstm", "bigru", "phobert", "xlmr"]  # experiments follow
COLUMNS = {
    "test_acc": "Accuracy",
    "test_macro_f1": "Macro-F1",
    **{f"test_f1_{label}": f"F1 {label}" for label in LABELS},
    "hard_acc": "Hard-set acc",
}


def _format(values: pd.Series) -> str:
    if len(values) == 1:
        return f"{values.iloc[0]:.4f}"
    return f"{values.mean():.4f} ± {values.std():.4f}"


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per model: mean ± std over seeds (single runs show the value only)."""
    rows = []
    models = set(runs["model"])
    for name in [m for m in ORDER if m in models] + sorted(models - set(ORDER)):
        group = runs[runs["model"] == name]
        row = {"Model": name, **{label: _format(group[col]) for col, label in COLUMNS.items()}}
        row["Seeds"] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    runs = pd.DataFrame([json.loads(path.read_text()) for path in OUT.glob("metrics_*.json")])
    table = summarize(runs).to_markdown(index=False)
    print(table)
    (OUT / "results.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
