"""Draw the README figures from the files in results/ (run from the repository root).

    python scripts/make_figures.py        # writes .github/assets/*.png (English and Vietnamese)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")
ASSETS = Path(".github/assets")
NAMES = {"tfidf": "TF-IDF + LogReg", "lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM",
         "xlmr": "XLM-R", "phobert": "PhoBERT"}
VARIANTS = ["phobert", "phobert-cw", "phobert-aug", "phobert-cw-aug"]
TEXT = {
    "en": {
        "macro": "Macro-F1", "neutral": "F1 of the neutral class",
        "results_note": "Test set, 3,166 sentences. Mean over three seeds, line = standard "
                        "deviation (TF-IDF: one run). Blue = transformers.",
        "rows": {"contrast": "Contrast", "negation": "Negation", "plain": "Plain",
                 "sarcasm": "Sarcasm", "informal": "Informal", "all": "All 60"},
        "hard_note": "Accuracy on 60 hand-written sentences (12 per category), averaged over "
                     "seeds. One sentence = 8 points in a category.",
        "variants": {"phobert": "Standard", "phobert-cw": "+ class weights",
                     "phobert-aug": "+ unaccented copies", "phobert-cw-aug": "+ both"},
        "exp_macro": "Macro-F1 on the test set", "exp_informal": "Accuracy on informal sentences",
        "exp_note": "PhoBERT, three seeds (line = standard deviation). Informal category: 12 "
                    "sentences, so one sentence = 0.08. Axes do not start at zero.",
    },
    "vi": {
        "macro": "Macro-F1", "neutral": "F1 của lớp trung tính",
        "results_note": "Tập test 3.166 câu. Trung bình ba seed, vạch = độ lệch chuẩn "
                        "(TF-IDF: một lần chạy). Màu xanh = Transformer.",
        "rows": {"contrast": "Đối lập", "negation": "Phủ định", "plain": "Câu thường",
                 "sarcasm": "Mỉa mai", "informal": "Viết tắt", "all": "Cả 60 câu"},
        "hard_note": "Độ chính xác trên 60 câu viết tay (12 câu mỗi nhóm), trung bình các seed. "
                     "Một câu = 8 điểm trong một nhóm.",
        "variants": {"phobert": "Chuẩn", "phobert-cw": "+ trọng số lớp",
                     "phobert-aug": "+ bản sao không dấu", "phobert-cw-aug": "+ cả hai"},
        "exp_macro": "Macro-F1 trên tập test", "exp_informal": "Độ chính xác trên câu viết tắt",
        "exp_note": "PhoBERT, ba seed (vạch = độ lệch chuẩn). Nhóm viết tắt có 12 câu, nên một "
                    "câu = 0,08. Trục không bắt đầu từ 0.",
    },
}
SUFFIX = {"en": "", "vi": "_vi"}
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load_runs() -> pd.DataFrame:
    return pd.DataFrame([json.loads(p.read_text()) for p in RESULTS.glob("metrics_*.json")])


def read_table(path: Path) -> pd.DataFrame:
    rows = [[c.strip() for c in line.strip("|\n").split("|")]
            for line in path.read_text().splitlines()
            if line.startswith("|") and not line.startswith("|:")]
    frame = pd.DataFrame(rows[1:], columns=rows[0]).set_index("category")
    return frame.astype(float)


def num(value: float, digits: int, lang: str) -> str:
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "vi" else text


def model_figure(runs: pd.DataFrame, lang: str) -> None:
    """Macro-F1 and neutral F1 per model: the two measures behind the headline result."""
    stats = runs[runs["model"].isin(NAMES)].groupby("model")[["test_macro_f1", "test_f1_neutral"]]
    mean, std = stats.mean(), stats.std().fillna(0)
    order = mean["test_macro_f1"].sort_values().index  # best at the top
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, column, title in zip(axes, ["test_macro_f1", "test_f1_neutral"],
                                 [TEXT[lang]["macro"], TEXT[lang]["neutral"]]):
        values, errors = mean.loc[order, column], std.loc[order, column]
        colors = [BLUE if m in ("phobert", "xlmr") else GRAY for m in order]
        y = np.arange(len(order))
        ax.barh(y, values, xerr=errors, color=colors, height=0.6, ecolor=MUTED,
                error_kw={"elinewidth": 1, "capsize": 2})
        for yi, v, e in zip(y, values, errors):
            ax.text(v + e + 0.012, yi, num(v, 3, lang), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1.0)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(order)), [NAMES[m] for m in order])
    fig.text(0.01, 0.01, TEXT[lang]["results_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / f"results{SUFFIX[lang]}.png", dpi=200)


def hard_set_figure(lang: str) -> None:
    table = read_table(RESULTS / "hard_set_by_category.md")
    table = table.loc[["contrast", "negation", "plain", "sarcasm", "informal", "all"]]
    table = table[list(NAMES)]
    labels = TEXT[lang]["rows"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#eef4fc", "#b9d4f3", "#6aa6ea", "#257de0", "#154a8a"])
    ax.imshow(table.values, cmap=cmap, vmin=0.2, vmax=1.0, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, num(v, 2, lang), ha="center", va="center", fontsize=10,
                    color="white" if v >= 0.88 else INK,
                    fontweight="bold" if i == table.shape[0] - 1 else "normal")
    ax.set_xticks(range(len(table.columns)), [NAMES[m] for m in table.columns])
    ax.set_yticks(range(len(table.index)), [labels[c] for c in table.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.text(0.01, 0.01, TEXT[lang]["hard_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / f"hard_set{SUFFIX[lang]}.png", dpi=200)


def experiments_figure(runs: pd.DataFrame, lang: str) -> None:
    informal = read_table(RESULTS / "hard_set_by_category_experiments.md").loc["informal"]
    stats = runs[runs["model"].isin(VARIANTS)].groupby("model")["test_macro_f1"]
    mean, std = stats.mean(), stats.std()
    order = VARIANTS
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    y = np.arange(len(order))[::-1]
    panels = [(axes[0], [mean[m] for m in order], [std[m] for m in order],
               TEXT[lang]["exp_macro"], (0.80, 0.86)),
              (axes[1], [informal[m] for m in order], None,
               TEXT[lang]["exp_informal"], (0.4, 1.0))]
    for ax, values, errors, title, limits in panels:
        ax.errorbar(values, y, xerr=errors, fmt="o", color=BLUE, ecolor=BLUE, markersize=8,
                    markeredgecolor="white", markeredgewidth=2, elinewidth=1.5, capsize=3)
        for yi, v in zip(y, values):
            ax.text(v, yi + 0.3, num(v, 3 if errors else 2, lang), ha="center",
                    fontsize=9, color=INK)
        ax.set_xlim(*limits)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].axvline(informal["tfidf"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axes[1].text(informal["tfidf"] - 0.01, len(order) - 0.45, "TF-IDF", ha="right", fontsize=8,
                 color=MUTED)
    axes[0].set_yticks(y, [TEXT[lang]["variants"][m] for m in order])
    fig.text(0.01, 0.01, TEXT[lang]["exp_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ASSETS / f"experiments{SUFFIX[lang]}.png", dpi=200)


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for language in TEXT:
        model_figure(runs, language)
        hard_set_figure(language)
        experiments_figure(runs, language)
