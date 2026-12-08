"""Paths and constants shared by all scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "outputs"

DATASET_ID = "uitnlp/vietnamese_students_feedback"
LABELS = ["negative", "neutral", "positive"]
NUM_CLASSES = len(LABELS)

SEED = 42
SEEDS = (42, 22, 202)

# Hugging Face checkpoints for the transformer models.
TRANSFORMERS = {"phobert": "vinai/phobert-base-v2", "xlmr": "xlm-roberta-base"}
