# Vietnamese Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)

English | [Tiếng Việt](README.vi.md)

Three-class sentiment classification (negative, neutral, positive) of Vietnamese students' feedback, using the [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) dataset. A TF-IDF baseline, recurrent networks (LSTM, GRU, BiLSTM) and fine-tuned transformers (PhoBERT, XLM-R) are compared on the official test set and on a hand-written set of difficult sentences.

Fine-tuned PhoBERT reaches 0.838 macro-F1 (94.0 % accuracy) against 0.711 (89.7 %) for the TF-IDF baseline. The gap comes almost entirely from the rare neutral class (F1 0.60 against 0.30).

## Contents

- [Problem and data](#problem-and-data)
- [Results](#results)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Limitations](#limitations)

## Problem and data

- **Task:** classify a student's feedback sentence as negative, neutral or positive.
- **Dataset:** UIT-VSFC, 11,426 train, 1,583 validation and 3,166 test sentences. Neutral is rare (4-5 %), so macro-F1 is the main metric and accuracy is reported alongside it. The authors do not state a licence; the data is downloaded at run time and not redistributed here.
- **Cleaning:** duplicate train sentences, and train sentences that also appear in validation or test, are removed.
- **Hard set:** `data/hard_set.csv` has 60 hand-written sentences in five categories (negation, contrast, sarcasm, informal spelling, plain), 12 each, with a three-class label.
- **Models:**
  - TF-IDF (unigrams and bigrams) with Logistic Regression.
  - LSTM, GRU and BiLSTM: 2 layers, packed sequences, masked max and mean pooling.
  - `vinai/phobert-base` (input segmented with `pyvi`) and `xlm-roberta-base`, fine-tuned for 4 epochs.
- **Evaluation:** neural models are trained with three seeds (42, 22, 202) and reported as mean ± standard deviation. TF-IDF is deterministic, so it has one run.

## Results

Official test set (3,166 sentences). Hard-set accuracy is on the 60 hand-written sentences.

| Model | Accuracy | Macro-F1 | F1 neutral | Hard-set accuracy |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.897 | 0.711 | 0.296 | 0.600 |
| LSTM | 0.900 | 0.726 ± 0.014 | 0.337 | 0.572 |
| GRU | 0.902 | 0.740 ± 0.008 | 0.374 | 0.578 |
| BiLSTM | 0.903 | 0.756 ± 0.014 | 0.419 | 0.628 |
| XLM-R | 0.934 | 0.823 ± 0.006 | 0.567 | 0.717 |
| **PhoBERT** | **0.940** | **0.838 ± 0.003** | **0.602** | **0.739** |

- Accuracy hides the differences: all models score 0.90 to 0.94, while macro-F1 ranges from 0.71 to 0.84.
- PhoBERT is ahead of XLM-R, so Vietnamese-specific pre-training helps. The difference is small but larger than the variation between seeds.
- The recurrent models are close to the baseline in accuracy and better in macro-F1. BiLSTM is the best of them.
- Training time on one T4 GPU: TF-IDF 4 s, recurrent models 22-44 s, PhoBERT about 340 s, XLM-R about 590 s per run.

Full per-metric numbers for every run are in `results/`.

### Hard set

Accuracy by category, averaged over seeds.

| Category | TF-IDF | BiLSTM | PhoBERT | XLM-R |
|---|---|---|---|---|
| Contrast ("... nhưng ...") | 0.58 | 0.61 | 0.92 | 0.92 |
| Negation | 0.33 | 0.50 | 0.69 | 0.61 |
| Plain | 0.67 | 0.69 | 1.00 | 0.94 |
| Sarcasm | 0.67 | 0.69 | 0.50 | 0.50 |
| Informal (abbreviations, no diacritics) | 0.75 | 0.64 | 0.58 | 0.61 |

- The transformers lead clearly on contrast and negation.
- No model handles sarcasm well.
- On informal text the transformers fall below TF-IDF. Training with unaccented copies of the data reverses this (next section).
- Each category has 12 sentences, so one sentence moves a score by about 8 points. Category results are indicative only.

### Improving PhoBERT

Two changes aimed at the weak spots above, each tested alone and together (three seeds each). The standard run was repeated and reproduced exactly.

| Variant | Accuracy | Macro-F1 | F1 neutral | Hard-set acc | Informal acc |
|---|---|---|---|---|---|
| PhoBERT (standard) | 0.940 | 0.838 ± 0.003 | 0.602 | 0.739 | 0.58 |
| + class weights | 0.938 | 0.839 ± 0.010 | 0.608 | 0.711 | 0.61 |
| + unaccented copies | 0.938 | 0.824 ± 0.004 | 0.560 | 0.767 | 0.83 |
| + both | 0.938 | **0.844 ± 0.004** | **0.621** | 0.717 | 0.78 |

- **Class weights** (loss weighted by inverse class frequency) do not help on their own: macro-F1 is unchanged within seed variation, and the hard-set accuracy is lower.
- **Unaccented copies** (30 % of the training sentences added again without diacritics) lift informal-text accuracy from 0.58 to 0.83, above TF-IDF (0.75). This supports the explanation that the models struggled with text without diacritics. The cost is 1.5 points of macro-F1 on the official test set, whose sentences are mostly accented.
- **Both together** give the best macro-F1 and neutral F1, but only +0.006 over the standard run (about one to two standard deviations), and contrast and negation sentences get worse (0.81 and 0.58 against 0.92 and 0.69).
- No variant is better on every measure, so standard PhoBERT stays the default. Unaccented copies are worth using when the input is informal text. The informal category has 12 sentences, so 0.58 to 0.83 is three sentences; per-category numbers are in `results/hard_set_by_category_experiments.md`.

## Project structure

```
src/
  config.py          paths, labels, seeds, model names
  preprocess.py      normalisation, tokenizer, word segmentation
  data.py            loading, cleaning, splits
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        vocabulary, encoding and batching for the RNNs
  train_rnn.py       RNN training and evaluation
  augment.py         unaccented-text augmentation
  train_bert.py      transformer fine-tuning
  metrics.py         metrics and result files
  predict.py         inference for a trained model
  compare.py         results table (mean ± std over seeds)
  analyze_errors.py  hard-set report
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle training notebook
results/             metrics of the reported runs
tests/               unit tests
```

## How to run

Install the dependencies first:

```bash
pip install -r requirements.txt
```

| Part | Command |
|---|---|
| Download data, print split sizes | `python src/data.py` |
| TF-IDF baseline | `python src/baseline.py` |
| LSTM, GRU, BiLSTM | `python src/train_rnn.py --cell lstm [--bidirectional] [--seed 42]` |
| PhoBERT | `python src/train_bert.py --model phobert [--seed 42] [--save]` |
| XLM-R | `python src/train_bert.py --model xlmr [--seed 42]` |
| PhoBERT experiments (class weights, unaccented augmentation) | `python src/train_bert.py --model phobert [--class-weight] [--unaccented 0.3]`; whole set in `notebooks/kaggle_experiments.ipynb` |
| Results table | `python src/compare.py` |
| Hard-set report | `python src/analyze_errors.py` |
| Predict a sentence | `python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"` |
| Whole pipeline on a Kaggle GPU | `notebooks/kaggle_train.ipynb` |
| Tests and lint | `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests` |

The Hugging Face copy of UIT-VSFC ships a loading script, which recent versions of `datasets` refuse to run, so `src/data.py` falls back to the parquet conversion. As a last resort, place `train.csv`, `validation.csv` and `test.csv` (columns `sentence,sentiment`) in `data/`.

`predict.py` loads a model trained beforehand; for the transformers, train with `--save`.

## Limitations

- UIT-VSFC covers feedback from one university, so results may not transfer to other domains.
- The hard set is small and hand-written; some labels (contrast and neutral sentences) are a judgement call.
- Seeds vary initialisation and data order only, so the reported spread understates the variation due to the data split.
- PhoBERT input is segmented with `pyvi`, which is less accurate than the VnCoreNLP segmenter used in the original PhoBERT work.
- Recurrent models use randomly initialised embeddings.

## License

MIT
