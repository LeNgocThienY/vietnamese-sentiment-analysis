"""Load UIT-VSFC (Vietnamese students' feedback) and build train / validation / test splits."""
import pandas as pd

from config import DATA_DIR, DATASET_ID

SPLITS = ("train", "validation", "test")


def _from_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"sentence": "text", "sentiment": "label"})[["text", "label"]]


def _load_csv() -> dict[str, pd.DataFrame] | None:
    paths = {split: DATA_DIR / f"{split}.csv" for split in SPLITS}
    if all(path.exists() for path in paths.values()):
        return {split: _from_frame(pd.read_csv(path)) for split, path in paths.items()}
    return None


def _load_hf() -> dict[str, pd.DataFrame]:
    """Download from Hugging Face. The dataset ships a loading script that recent
    versions of ``datasets`` refuse to run, so fall back to the parquet conversion."""
    from datasets import load_dataset

    attempts = [{}, {"revision": "refs/convert/parquet"}]
    for kwargs in attempts:
        try:
            ds = load_dataset(DATASET_ID, **kwargs)
            return {split: _from_frame(ds[split].to_pandas()) for split in SPLITS}
        except Exception as error:  # try the next source
            last_error = error
    raise RuntimeError(
        f"Could not download {DATASET_ID}: {last_error}\n"
        "Place train.csv, validation.csv and test.csv (columns sentence,sentiment) in data/."
    )


def load_raw() -> dict[str, pd.DataFrame]:
    return _load_csv() or _load_hf()


def clean_train(train: pd.DataFrame, *others: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate train rows and rows whose text also occurs in another split."""
    train = train.drop_duplicates("text")
    seen = set().union(*(set(df["text"]) for df in others))
    return train[~train["text"].isin(seen)]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, validation, test) using the official splits, with train cleaned."""
    raw = load_raw()
    train = clean_train(raw["train"], raw["validation"], raw["test"])
    return (train.reset_index(drop=True), raw["validation"].reset_index(drop=True),
            raw["test"].reset_index(drop=True))


def load_hard_set() -> pd.DataFrame:
    """Hand-written sentences with columns ``text,label,category``."""
    return pd.read_csv(DATA_DIR / "hard_set.csv")


def main() -> None:
    """Quick check of the data source: split sizes and class balance."""
    train, val, test = load_splits()
    for name, df in (("train", train), ("validation", val), ("test", test)):
        counts = df["label"].value_counts().sort_index().to_dict()
        print(f"{name:<11} {len(df):>6} rows, labels {counts}")


if __name__ == "__main__":
    main()
