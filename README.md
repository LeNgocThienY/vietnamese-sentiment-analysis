# Vietnamese Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

English | [Tiếng Việt](README.vi.md)

Three-class sentiment classification (negative, neutral, positive) of Vietnamese students' feedback on the [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) dataset. The project is an evaluation: a TF-IDF baseline, three recurrent networks and two fine-tuned transformers are compared under the same protocol, on the official test set and on a hand-written set of difficult sentences, and the weak spots found are then tested with targeted fixes.

## Key findings

- **PhoBERT is the best model: 0.838 macro-F1 and 94.0 % accuracy**, against 0.711 and 89.7 % for TF-IDF. Accuracy alone understates the gap.
- **The difference comes from the rare neutral class** (4-5 % of the data): F1 0.60 for PhoBERT against 0.30 for TF-IDF.
- **Transformers win on negation and contrast, and nothing solves sarcasm.** On informal text without diacritics they fall below TF-IDF.
- **Adding unaccented copies of the training data fixes the informal weakness** (accuracy 0.58 to 0.83) but costs 1.5 points of macro-F1 on the official test set. Class weights do not help.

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
| Task | Classify one feedback sentence as negative, neutral or positive |
| Data | UIT-VSFC: 11,426 train, 1,583 validation, 3,166 test sentences (neutral is 4-5 %) |
| Cleaning | Duplicate train sentences, and train sentences that also appear in validation or test, are removed |
| Main metric | Macro-F1, because accuracy hides the rare neutral class |
| Models | TF-IDF + Logistic Regression; LSTM, GRU, BiLSTM (2 layers); `vinai/phobert-base` and `xlm-roberta-base` fine-tuned for 4 epochs |
| Seeds | 42, 22, 202; mean ± standard deviation (TF-IDF is deterministic, one run) |
| Hard set | `data/hard_set.csv`: 60 hand-written sentences, 12 each of negation, contrast, sarcasm, informal spelling and plain |
| Text handling | NFC, lowercase, common abbreviations expanded (`ko`, `đc`, `gv`); stopwords kept so negators reach the model; PhoBERT input segmented with `pyvi` |

## Results

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive | Hard-set accuracy |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.897 | 0.711 | 0.916 | 0.296 | 0.921 | 0.600 |
| LSTM | 0.899 | 0.726 ± 0.014 | 0.917 | 0.337 | 0.925 | 0.572 |
| GRU | 0.902 | 0.740 ± 0.008 | 0.920 | 0.374 | 0.926 | 0.578 |
| BiLSTM | 0.903 | 0.756 ± 0.014 | 0.920 | 0.419 | 0.928 | 0.628 |
| XLM-R | 0.933 | 0.823 ± 0.006 | 0.951 | 0.567 | 0.950 | 0.717 |
| **PhoBERT** | **0.940** | **0.838 ± 0.003** | **0.955** | **0.601** | **0.957** | **0.739** |

- All models reach 0.90 to 0.94 accuracy, while macro-F1 ranges from 0.71 to 0.84.
- PhoBERT is ahead of XLM-R, so Vietnamese-specific pre-training helps. The gap (0.015) is larger than the variation between seeds.
- The recurrent models are close to the baseline in accuracy and better in macro-F1. BiLSTM is the best of them.
- Training time on one T4 GPU: TF-IDF 4 s, recurrent models 27-37 s, PhoBERT about 340 s, XLM-R about 590 s per run.

Per-run numbers are in `results/`.

## Hard set

![Accuracy of each model on the hard set, by category](.github/assets/hard_set.png)

- Transformers lead on contrast ("... nhưng ...") and negation sentences: PhoBERT 0.92 and 0.69 against 0.58 and 0.33 for TF-IDF.
- No model handles sarcasm (best 0.69).
- On informal text (abbreviations, no diacritics) the transformers are below TF-IDF (0.58 and 0.61 against 0.75).
- Each category has 12 sentences, so one sentence moves a score by 8 points. Category results are indicative.

## Improving PhoBERT

Two changes aimed at the weak spots above, each tested alone and together (three seeds each). The standard run was repeated and reproduced exactly.

![Effect of class weights and unaccented copies on PhoBERT](.github/assets/experiments.png)

| Variant | Accuracy | Macro-F1 | F1 neutral | Hard-set accuracy | Informal accuracy |
|---|---|---|---|---|---|
| PhoBERT (standard) | 0.940 | 0.838 ± 0.003 | 0.601 | 0.739 | 0.58 |
| + class weights | 0.938 | 0.839 ± 0.010 | 0.608 | 0.711 | 0.61 |
| + unaccented copies | 0.938 | 0.823 ± 0.004 | 0.560 | 0.767 | 0.83 |
| + both | 0.938 | **0.844 ± 0.004** | **0.621** | 0.717 | 0.78 |

- **Class weights** (loss weighted by inverse class frequency) do not help alone: macro-F1 is unchanged within seed variation and hard-set accuracy is lower.
- **Unaccented copies** (30 % of the training sentences added again without diacritics) lift informal accuracy from 0.58 to 0.83, above TF-IDF. This supports the explanation that the models struggled with text without diacritics. The cost is 1.5 points of macro-F1, because the official test set is mostly accented.
- **Both together** give the best macro-F1 and neutral F1, but only +0.006 over the standard run (one to two standard deviations), and contrast and negation get worse (0.81 and 0.58 against 0.92 and 0.69).
- No variant is better on every measure, so standard PhoBERT stays the default. Unaccented copies are worth using when the input is informal text. The informal category has 12 sentences, so 0.58 to 0.83 is three sentences; per-category numbers are in `results/hard_set_by_category_experiments.md`.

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
| PhoBERT experiments | `python src/train_bert.py --model phobert [--class-weight] [--unaccented 0.3]` |
| Results table | `python src/compare.py` |
| Hard-set report | `python src/analyze_errors.py` |
| Predict a sentence | `python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"` |
| Full pipeline on a Kaggle GPU | `notebooks/kaggle_train.ipynb` |
| All PhoBERT experiments on a Kaggle GPU | `notebooks/kaggle_experiments.ipynb` |
| Redraw the figures | `pip install matplotlib`, then `python scripts/make_figures.py` |
| Tests and lint | `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests scripts` |

The Hugging Face copy of UIT-VSFC ships a loading script, which recent versions of `datasets` refuse to run, so `src/data.py` falls back to the parquet conversion. As a last resort, place `train.csv`, `validation.csv` and `test.csv` (columns `sentence,sentiment`) in `data/`. The dataset licence is not stated by its authors, so the data is downloaded at run time and not redistributed here.

`predict.py` loads a model trained beforehand; for the transformers, train with `--save`.

## Limitations

- UIT-VSFC covers feedback from one university, so results may not transfer to other domains.
- The hard set is small and hand-written; some labels (contrast and neutral sentences) are a judgement call.
- Seeds vary initialisation and data order only, so the reported spread understates the variation due to the data split.
- PhoBERT input is segmented with `pyvi`, which is less accurate than the VnCoreNLP segmenter used in the original PhoBERT work.
- Recurrent models use randomly initialised embeddings.

## References

- Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*, KSE 2018.
- Nguyen and Nguyen, *PhoBERT: Pre-trained language models for Vietnamese*, Findings of EMNLP 2020.
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020 (XLM-R).

## License

MIT
