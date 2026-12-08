# Vietnamese Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)

Three-class sentiment classification (negative, neutral, positive) of Vietnamese students' feedback ([UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)). A TF-IDF baseline, recurrent networks (LSTM, GRU, BiLSTM) and fine-tuned transformers (PhoBERT, XLM-R) are compared on the official test set and on a hand-written set of difficult sentences (negation, contrast, sarcasm, informal spelling).

**Fine-tuned PhoBERT reaches 0.838 macro-F1 (94.0 % accuracy) against 0.711 (89.7 %) for the TF-IDF baseline; the gap comes almost entirely from the rare neutral class (F1 0.60 against 0.30).**

## Results

Official test set (3,166 sentences). Mean ± standard deviation over three seeds (42, 22, 202); the TF-IDF baseline is deterministic, so it has a single run.

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive | Hard-set acc |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.8973 | 0.7111 | 0.9158 | 0.2963 | 0.9211 | 0.600 |
| LSTM | 0.8995 ± 0.0024 | 0.7263 ± 0.0141 | 0.9167 ± 0.0023 | 0.3368 ± 0.0380 | 0.9254 ± 0.0019 | 0.572 ± 0.019 |
| GRU | 0.9021 ± 0.0036 | 0.7401 ± 0.0084 | 0.9197 ± 0.0047 | 0.3741 ± 0.0191 | 0.9265 ± 0.0019 | 0.578 ± 0.035 |
| BiLSTM | 0.9027 ± 0.0014 | 0.7558 ± 0.0144 | 0.9201 ± 0.0017 | 0.4189 ± 0.0403 | 0.9283 ± 0.0019 | 0.628 ± 0.019 |
| XLM-R | 0.9335 ± 0.0007 | 0.8226 ± 0.0056 | 0.9506 ± 0.0012 | 0.5674 ± 0.0171 | 0.9497 ± 0.0007 | 0.717 ± 0.000 |
| **PhoBERT** | **0.9403 ± 0.0014** | **0.8380 ± 0.0029** | **0.9554 ± 0.0021** | **0.6015 ± 0.0119** | **0.9573 ± 0.0014** | **0.739 ± 0.026** |

Training time on one T4 GPU: TF-IDF 4 s, RNNs 22-44 s, PhoBERT about 340 s, XLM-R about 590 s per run. Raw numbers are in `results/`.

- **Accuracy hides the differences.** All models score between 0.90 and 0.94 accuracy, but macro-F1 ranges from 0.71 to 0.84. The neutral class is about 4-5 % of the data, and it is where the models differ most.
- **PhoBERT is ahead of XLM-R** (0.838 ± 0.003 against 0.823 ± 0.006 macro-F1), so Vietnamese-specific pre-training helps; with three seeds the difference is small but larger than the seed variation.
- **The recurrent models are close to the baseline in accuracy** (+0.2 to +0.5 points) and better in macro-F1 (+1.5 to +4.5 points). BiLSTM is the best of them.

### Hard set

`data/hard_set.csv` holds 60 hand-written sentences in five categories (12 each), each with a three-class label. Accuracy by category, averaged over seeds:

| Category | TF-IDF | LSTM | GRU | BiLSTM | PhoBERT | XLM-R |
|---|---|---|---|---|---|---|
| Contrast ("... nhưng ...") | 0.58 | 0.50 | 0.47 | 0.61 | 0.92 | 0.92 |
| Negation | 0.33 | 0.44 | 0.47 | 0.50 | 0.69 | 0.61 |
| Plain | 0.67 | 0.72 | 0.69 | 0.69 | 1.00 | 0.94 |
| Sarcasm | 0.67 | 0.50 | 0.58 | 0.69 | 0.50 | 0.50 |
| Informal (abbreviations, no diacritics) | 0.75 | 0.69 | 0.67 | 0.64 | 0.58 | 0.61 |
| All | 0.60 | 0.57 | 0.58 | 0.63 | 0.74 | 0.72 |

- The transformers lead clearly on contrast and negation sentences.
- No model handles sarcasm well (best 0.69).
- On informal text the transformers are below the TF-IDF baseline. A possible reason is that they were pre-trained mostly on well-formed, diacritised text; this was not tested.
- Each category has 12 sentences, so one sentence moves a category score by about 8 points: category results are indicative only.

## Task and data

- **Dataset:** UIT-VSFC, 11,426 train / 1,583 validation / 3,166 test sentences, labelled negative, neutral or positive. The classes are imbalanced (neutral is rare), so macro-F1 is the main metric and accuracy is reported alongside it. The dataset licence is not stated by its authors; the data is downloaded at run time and not redistributed here.
- **Hard set:** `data/hard_set.csv`, 60 hand-written sentences in five categories (negation, contrast, sarcasm, informal, plain) with a three-class label.
- **Cleaning:** duplicate train sentences and train sentences that also occur in validation or test are removed.

## Method

- **Preprocessing:** Unicode NFC, lowercase, syllable tokenizer, expansion of common informal spellings (`ko`, `đc`, `gv`, ...). Stopwords are kept so negators (`không`, `chẳng`, `chưa`) reach the model.
- **Baseline:** TF-IDF with unigrams and bigrams, Logistic Regression.
- **Recurrent models:** embedding, 2-layer LSTM or GRU (optionally bidirectional) over packed sequences, masked max and mean pooling, linear layer. Adam (learning rate 1e-3), gradient clipping, early stopping on validation loss.
- **Transformers:** `vinai/phobert-base` (input word-segmented with `pyvi`) and `xlm-roberta-base`, fine-tuned with the Hugging Face `Trainer` (4 epochs, batch size 16, learning rate 2e-5, best epoch chosen by validation macro-F1).
- **Evaluation:** each neural model is trained with three seeds (42, 22, 202); results are reported as mean ± standard deviation.

## Usage

```bash
pip install -r requirements.txt
python src/data.py                  # download data, print split sizes and class balance
python src/baseline.py
python src/train_rnn.py --cell lstm [--bidirectional] [--seed 42]
python src/train_bert.py --model phobert [--seed 42] [--save]
python src/train_bert.py --model xlmr
python src/compare.py               # results table
python src/analyze_errors.py        # hard-set report
python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"
```

The Hugging Face copy of UIT-VSFC ships a loading script, which recent versions of `datasets` refuse to run; `src/data.py` then falls back to the parquet conversion. As a last resort, place `train.csv`, `validation.csv` and `test.csv` (columns `sentence,sentiment`) in `data/`.

`notebooks/kaggle_train.ipynb` runs the whole pipeline on a Kaggle GPU. Tests and lint: `pip install -r requirements-dev.txt`, then `pytest` and `ruff check src tests`.

## Repository layout

```
src/
  config.py          paths, labels, seeds, model names
  preprocess.py      normalisation, tokenizer, word segmentation
  data.py            loading, cleaning, splits
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        vocabulary, encoding and batching for the RNNs
  train_rnn.py       RNN training and evaluation
  train_bert.py      transformer fine-tuning
  metrics.py         metrics and result files
  predict.py         inference for any trained model
  compare.py         results table (mean ± std over seeds)
  analyze_errors.py  hard-set report
data/hard_set.csv    hand-written evaluation sentences
notebooks/           Kaggle training notebook
tests/
```

## Limitations

- UIT-VSFC covers feedback from one university, so results may not transfer to other domains.
- The hard set is small and hand-written; some labels (contrast and neutral sentences) are a judgement call.
- Results come from the official split with three seeds; seeds vary initialisation and data order only, so the reported spread understates the variation due to the split itself.
- PhoBERT input is segmented with `pyvi`, which is less accurate than the VnCoreNLP segmenter used in the original PhoBERT work.
- Recurrent models use randomly initialised embeddings.

## License

MIT
