# Vietnamese Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

English | [Tiếng Việt](README.vi.md)

This project classifies Vietnamese students' feedback as negative, neutral or positive, using the [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) dataset. It compares a TF-IDF baseline, three recurrent networks and two fine-tuned transformers on the official test set and on a hand-written set of difficult sentences, then tests fixes for the weak spots it finds.

## Key findings

- **Best model:** PhoBERT reaches 0.838 macro-F1 (94.0 % accuracy). TF-IDF reaches 0.711 (89.7 %).
- **Rare class:** The gap comes from the neutral class, which is 4-5 % of the data. PhoBERT scores 0.60 F1 on it and TF-IDF 0.30.
- **Weak spots:** Transformers handle negation and contrast well but fail on sarcasm. On informal text without diacritics they score below TF-IDF.
- **Fix:** Adding unaccented copies of the training data raises informal accuracy from 0.58 to 0.83 and costs 1.5 points of macro-F1. Class weights do not help.

![Macro-F1 and neutral-class F1 of each model](.github/assets/results.png)

## Contents

- [Setup](#setup)
- [Results](#results)
- [Hard set](#hard-set)
- [Improving PhoBERT](#improving-phobert)
- [Project structure](#project-structure)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [References](#references)

## Setup

| Item | Detail |
|---|---|
| Task | Classify a feedback sentence as negative, neutral or positive. |
| Data | UIT-VSFC with 11,426 train, 1,583 validation and 3,166 test sentences. Neutral is 4-5 % of the data. |
| Cleaning | Duplicate train sentences, and train sentences that also appear in validation or test, are removed. |
| Metric | Macro-F1, because accuracy hides the rare neutral class. |
| Models | TF-IDF with Logistic Regression, three recurrent networks (LSTM, GRU, BiLSTM), PhoBERT (`vinai/phobert-base`) and XLM-R (`xlm-roberta-base`). |
| Seeds | Neural models run with seeds 42, 22 and 202 and are reported as mean ± standard deviation. TF-IDF is deterministic. |
| Hard set | 60 hand-written sentences in `data/hard_set.csv`, 12 each on negation, contrast, sarcasm, informal spelling and plain text. |
| Text handling | Text is normalised and common abbreviations are expanded. Stopwords are kept so negators reach the model. PhoBERT input is segmented with `pyvi`. |

Transformers are fine-tuned for 4 epochs (batch size 16, learning rate 2e-5). Recurrent networks have 2 layers and train with Adam (learning rate 1e-3) and early stopping.

## Results

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive | Hard-set accuracy |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.897 | 0.711 | 0.916 | 0.296 | 0.921 | 0.600 |
| LSTM | 0.899 | 0.726 ± 0.014 | 0.917 | 0.337 | 0.925 | 0.572 |
| GRU | 0.902 | 0.740 ± 0.008 | 0.920 | 0.374 | 0.926 | 0.578 |
| BiLSTM | 0.903 | 0.756 ± 0.014 | 0.920 | 0.419 | 0.928 | 0.628 |
| XLM-R | 0.933 | 0.823 ± 0.006 | 0.951 | 0.567 | 0.950 | 0.717 |
| PhoBERT | 0.940 | 0.838 ± 0.003 | 0.955 | 0.601 | 0.957 | 0.739 |

- **Accuracy hides the gap:** All models score 0.90 to 0.94 accuracy, but macro-F1 ranges from 0.71 to 0.84.
- **Language-specific pre-training:** PhoBERT beats XLM-R by 0.015 macro-F1, more than the variation between seeds.
- **Recurrent networks:** They match the baseline in accuracy and beat it in macro-F1. BiLSTM is the best of them.
- **Training time:** On one T4 GPU a run takes 4 s for TF-IDF, 27-37 s for the recurrent networks, about 340 s for PhoBERT and about 590 s for XLM-R.

Per-run numbers are in `results/`.

## Hard set

![Accuracy of each model on the hard set, by category](.github/assets/hard_set.png)

- **Contrast and negation:** Transformers lead. PhoBERT scores 0.92 and 0.69, against 0.58 and 0.33 for TF-IDF.
- **Sarcasm:** No model handles it. The best score is 0.69.
- **Informal text:** Transformers score 0.58 and 0.61, below TF-IDF (0.75).
- **Sample size:** Each category has 12 sentences, so one sentence moves a score by 8 points.

## Improving PhoBERT

Two changes target the weak spots above. Each was tested alone and together with three seeds. The standard run was repeated and gave the same result.

![Effect of class weights and unaccented copies on PhoBERT](.github/assets/experiments.png)

| Variant | Accuracy | Macro-F1 | F1 neutral | Hard-set accuracy | Informal accuracy |
|---|---|---|---|---|---|
| PhoBERT (standard) | 0.940 | 0.838 ± 0.003 | 0.601 | 0.739 | 0.58 |
| Plus class weights | 0.938 | 0.839 ± 0.010 | 0.608 | 0.711 | 0.61 |
| Plus unaccented copies | 0.938 | 0.823 ± 0.004 | 0.560 | 0.767 | 0.83 |
| Plus both | 0.938 | 0.844 ± 0.004 | 0.621 | 0.717 | 0.78 |

- **Class weights:** The loss is weighted by inverse class frequency. Macro-F1 stays within seed variation and hard-set accuracy drops.
- **Unaccented copies:** 30 % of the training sentences are added again without diacritics. Informal accuracy rises from 0.58 to 0.83, above TF-IDF. Macro-F1 falls by 1.5 points because the test set is mostly accented.
- **Both:** Macro-F1 is highest (0.844), but only 0.006 above the standard run, and contrast and negation get worse (0.81 and 0.58).
- **Decision:** Standard PhoBERT stays the default. Use unaccented copies when the input is informal text.

Per-category numbers are in `results/hard_set_by_category_experiments.md`. The informal category has 12 sentences, so the gain from 0.58 to 0.83 is three sentences.

## Project structure

```
src/
  config.py          paths, labels, seeds, model names
  preprocess.py      normalisation, tokenizer, word segmentation
  data.py            loading, cleaning, splits
  augment.py         unaccented-text augmentation
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        vocabulary, encoding and batching for the RNNs
  train_rnn.py       RNN training and evaluation
  train_bert.py      transformer fine-tuning (class weights, augmentation)
  metrics.py         metrics and result files
  predict.py         inference for a trained model
  compare.py         results table (mean ± std over seeds)
  analyze_errors.py  hard-set report
scripts/             figure generation for this README
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle notebooks: full training, PhoBERT experiments
results/             metrics of every reported run
tests/               unit tests
.github/             CI workflow and README figures
pyproject.toml       pytest and ruff settings
requirements.txt     dependencies (requirements-dev.txt: tests and lint)
```

## How to run

Install the dependencies:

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
| PhoBERT experiments | `python src/train_bert.py --model phobert [--class-weight] [--unaccented 0.3]` |
| Results table | `python src/compare.py` |
| Hard-set report | `python src/analyze_errors.py` |
| Predict a sentence | `python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"` |
| Full pipeline on a Kaggle GPU | `notebooks/kaggle_train.ipynb` |
| All PhoBERT experiments on a Kaggle GPU | `notebooks/kaggle_experiments.ipynb` |
| Redraw the figures | `pip install matplotlib`, then `python scripts/make_figures.py` |
| Tests and lint | `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests scripts` |

The Hugging Face copy of UIT-VSFC uses a loading script that recent versions of `datasets` reject, so `src/data.py` falls back to the parquet conversion. If that fails, put `train.csv`, `validation.csv` and `test.csv` (columns `sentence,sentiment`) in `data/`. The authors do not state a licence, so the data is downloaded at run time and not included in this repository.

`predict.py` loads a model you trained before. For transformers, train with `--save`.

## Limitations

- **Domain:** UIT-VSFC covers feedback from one university, so results may not transfer elsewhere.
- **Hard set:** It is small and hand-written, and some labels (contrast and neutral sentences) are a judgement call.
- **Seeds:** They vary initialisation and data order only, so the reported spread understates the variation due to the data split.
- **Segmentation:** `pyvi` is less accurate than the VnCoreNLP segmenter used in the original PhoBERT work.
- **Embeddings:** The recurrent networks use randomly initialised embeddings.

## References

- Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*, KSE 2018.
- Nguyen and Nguyen, *PhoBERT: Pre-trained language models for Vietnamese*, Findings of EMNLP 2020.
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020 (XLM-R).

## License

MIT
