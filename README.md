# Vietnamese Sentiment Analysis

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)

Three-class sentiment classification (negative, neutral, positive) of Vietnamese students' feedback ([UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)). A TF-IDF baseline, recurrent networks (LSTM, GRU, BiLSTM) and fine-tuned transformers (PhoBERT, XLM-R) are compared on the official test set and on a hand-written set of difficult sentences (negation, contrast, sarcasm, informal spelling).

## Task and data

- **Dataset:** UIT-VSFC, 11,426 train / 1,583 validation / 3,166 test sentences, labelled negative, neutral or positive. The classes are imbalanced (neutral is rare), so macro-F1 is the main metric and accuracy is reported alongside it. The dataset licence is not stated by its authors; the data is downloaded at run time and not redistributed here.
- **Hard set:** `data/hard_set.csv`, 60 hand-written sentences in five categories (negation, contrast, sarcasm, informal, plain) with a three-class label.
- **Cleaning:** duplicate train sentences and train sentences that also occur in validation or test are removed.

## Method

- **Preprocessing:** Unicode NFC, lowercase, syllable tokenizer, expansion of common informal spellings (`ko`, `đc`, `gv`, ...). Stopwords are kept so negators (`không`, `chẳng`, `chưa`) reach the model.
- **Baseline:** TF-IDF with unigrams and bigrams, Logistic Regression.
- **Recurrent models:** embedding, 2-layer LSTM or GRU (optionally bidirectional) over packed sequences, masked max and mean pooling, linear layer. Adam (learning rate 1e-3), gradient clipping, early stopping on validation loss.
- **Transformers:** `vinai/phobert-base-v2` (input word-segmented with `pyvi`) and `xlm-roberta-base`, fine-tuned with the Hugging Face `Trainer` (4 epochs, batch size 16, learning rate 2e-5, best epoch chosen by validation macro-F1).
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
- PhoBERT input is segmented with `pyvi`, which is less accurate than the VnCoreNLP segmenter used in the original PhoBERT work.
- Recurrent models use randomly initialised embeddings.

## License

MIT
