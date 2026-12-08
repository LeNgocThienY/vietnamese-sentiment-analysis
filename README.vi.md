# Phân loại cảm xúc phản hồi sinh viên tiếng Việt

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[English](README.md) | Tiếng Việt

Phân loại cảm xúc ba lớp (tiêu cực, trung tính, tích cực) cho phản hồi của sinh viên bằng tiếng Việt, trên bộ dữ liệu [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback). Dự án là một bài đánh giá: baseline TF-IDF, ba mạng hồi quy và hai Transformer fine-tune được so sánh theo cùng một quy trình, trên tập test chính thức và trên một bộ câu khó tự viết; các điểm yếu tìm được sau đó được thử sửa có đối chứng.

## Phát hiện chính

- **PhoBERT là mô hình tốt nhất: macro-F1 0,838 và accuracy 94,0 %**, so với 0,711 và 89,7 % của TF-IDF. Chỉ nhìn accuracy sẽ đánh giá thấp khoảng cách này.
- **Khác biệt đến từ lớp trung tính hiếm** (4-5 % dữ liệu): F1 0,60 với PhoBERT so với 0,30 với TF-IDF.
- **Transformer thắng ở câu phủ định và câu đối lập, còn mỉa mai chưa mô hình nào giải được.** Với văn bản viết tắt, không dấu, Transformer thấp hơn TF-IDF.
- **Thêm bản sao không dấu của dữ liệu huấn luyện khắc phục điểm yếu này** (độ chính xác 0,58 lên 0,83) nhưng làm macro-F1 trên tập test chính thức giảm 1,5 điểm. Trọng số lớp không có tác dụng.

![Macro-F1 và F1 lớp trung tính của từng mô hình](.github/assets/results_vi.png)

## Mục lục

- [Thiết lập](#thiết-lập)
- [Kết quả](#kết-quả)
- [Bộ câu khó](#bộ-câu-khó)
- [Cải thiện PhoBERT](#cải-thiện-phobert)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Cách chạy](#cách-chạy)
- [Hạn chế](#hạn-chế)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Thiết lập

| Mục | Chi tiết |
|---|---|
| Bài toán | Phân loại một câu phản hồi là tiêu cực, trung tính hoặc tích cực |
| Dữ liệu | UIT-VSFC: 11.426 câu train, 1.583 validation, 3.166 test (lớp trung tính chiếm 4-5 %) |
| Làm sạch | Loại câu train trùng và câu train cũng xuất hiện trong validation hoặc test |
| Chỉ số chính | Macro-F1, vì accuracy che giấu lớp trung tính hiếm |
| Mô hình | TF-IDF + Logistic Regression; LSTM, GRU, BiLSTM (2 lớp); `vinai/phobert-base` và `xlm-roberta-base` fine-tune 4 epoch |
| Seed | 42, 22, 202; trung bình ± độ lệch chuẩn (TF-IDF mang tính xác định, một lần chạy) |
| Bộ câu khó | `data/hard_set.csv`: 60 câu viết tay, mỗi nhóm 12 câu: phủ định, đối lập, mỉa mai, viết tắt/không dấu, câu thường |
| Xử lý văn bản | NFC, chữ thường, mở rộng cách viết tắt phổ biến (`ko`, `đc`, `gv`); giữ stopword để từ phủ định đến được mô hình; đầu vào PhoBERT tách từ bằng `pyvi` |

## Kết quả

| Mô hình | Accuracy | Macro-F1 | F1 tiêu cực | F1 trung tính | F1 tích cực | Acc câu khó |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,897 | 0,711 | 0,916 | 0,296 | 0,921 | 0,600 |
| LSTM | 0,899 | 0,726 ± 0,014 | 0,917 | 0,337 | 0,925 | 0,572 |
| GRU | 0,902 | 0,740 ± 0,008 | 0,920 | 0,374 | 0,926 | 0,578 |
| BiLSTM | 0,903 | 0,756 ± 0,014 | 0,920 | 0,419 | 0,928 | 0,628 |
| XLM-R | 0,933 | 0,823 ± 0,006 | 0,951 | 0,567 | 0,950 | 0,717 |
| **PhoBERT** | **0,940** | **0,838 ± 0,003** | **0,955** | **0,601** | **0,957** | **0,739** |

- Mọi mô hình đạt accuracy từ 0,90 đến 0,94, nhưng macro-F1 dao động từ 0,71 đến 0,84.
- PhoBERT hơn XLM-R, nên tiền huấn luyện riêng cho tiếng Việt có ích. Chênh lệch (0,015) lớn hơn biến động giữa các seed.
- Các mô hình hồi quy gần baseline về accuracy và tốt hơn về macro-F1. BiLSTM tốt nhất trong nhóm này.
- Thời gian huấn luyện trên một GPU T4: TF-IDF 4 giây, mô hình hồi quy 27-37 giây, PhoBERT khoảng 340 giây, XLM-R khoảng 590 giây mỗi lần chạy.

Số liệu của từng lần chạy nằm trong `results/`.

## Bộ câu khó

![Độ chính xác của từng mô hình trên bộ câu khó, theo nhóm](.github/assets/hard_set_vi.png)

- Transformer dẫn đầu ở câu đối lập ("... nhưng ...") và câu phủ định: PhoBERT 0,92 và 0,69 so với 0,58 và 0,33 của TF-IDF.
- Không mô hình nào xử lý được câu mỉa mai (cao nhất 0,69).
- Với văn bản viết tắt, không dấu, Transformer thấp hơn TF-IDF (0,58 và 0,61 so với 0,75).
- Mỗi nhóm có 12 câu nên một câu làm lệch điểm 8 điểm. Kết quả theo nhóm chỉ mang tính tham khảo.

## Cải thiện PhoBERT

Hai thay đổi nhắm vào các điểm yếu ở trên, thử riêng từng cái và cả hai cùng lúc (mỗi cấu hình ba seed). Lần chạy PhoBERT chuẩn được chạy lại và cho đúng kết quả cũ.

![Tác động của trọng số lớp và bản sao không dấu lên PhoBERT](.github/assets/experiments_vi.png)

| Biến thể | Accuracy | Macro-F1 | F1 trung tính | Acc câu khó | Acc câu viết tắt |
|---|---|---|---|---|---|
| PhoBERT (chuẩn) | 0,940 | 0,838 ± 0,003 | 0,601 | 0,739 | 0,58 |
| + trọng số lớp | 0,938 | 0,839 ± 0,010 | 0,608 | 0,711 | 0,61 |
| + bản sao không dấu | 0,938 | 0,823 ± 0,004 | 0,560 | 0,767 | 0,83 |
| + cả hai | 0,938 | **0,844 ± 0,004** | **0,621** | 0,717 | 0,78 |

- **Trọng số lớp** (loss theo nghịch đảo tần suất lớp) không có tác dụng riêng lẻ: macro-F1 không đổi trong phạm vi biến động giữa các seed, độ chính xác trên bộ câu khó còn thấp hơn.
- **Bản sao không dấu** (30 % câu train được thêm lại ở dạng bỏ dấu) nâng độ chính xác trên câu viết tắt từ 0,58 lên 0,83, cao hơn TF-IDF. Điều này ủng hộ giải thích rằng mô hình gặp khó với văn bản không dấu. Đổi lại macro-F1 giảm 1,5 điểm, vì tập test chính thức chủ yếu có dấu.
- **Cả hai cùng lúc** cho macro-F1 và F1 trung tính cao nhất, nhưng chỉ hơn bản chuẩn +0,006 (một đến hai độ lệch chuẩn), và câu đối lập, câu phủ định kém đi (0,81 và 0,58 so với 0,92 và 0,69).
- Không biến thể nào tốt hơn ở mọi chỉ số, nên PhoBERT chuẩn vẫn là mặc định. Bản sao không dấu đáng dùng khi đầu vào là văn bản viết tắt, không dấu. Nhóm câu viết tắt chỉ có 12 câu, nên 0,58 lên 0,83 tương ứng ba câu; số liệu theo nhóm nằm trong `results/hard_set_by_category_experiments.md`.

## Cấu trúc repo

```
src/
  config.py          đường dẫn, nhãn, seed, tên mô hình
  preprocess.py      chuẩn hóa, tách âm tiết, tách từ
  data.py            tải, làm sạch, chia tập
  augment.py         tăng cường dữ liệu không dấu
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        từ điển, mã hóa và tạo batch cho RNN
  train_rnn.py       huấn luyện và đánh giá RNN
  train_bert.py      fine-tune Transformer (trọng số lớp, tăng cường dữ liệu)
  metrics.py         chỉ số và file kết quả
  predict.py         dự đoán với mô hình đã train
  compare.py         bảng kết quả (trung bình ± độ lệch chuẩn)
  analyze_errors.py  báo cáo bộ câu khó
scripts/             tạo biểu đồ cho README
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook Kaggle: huấn luyện đầy đủ, thí nghiệm PhoBERT
results/             số liệu của mọi lần chạy đã báo cáo
tests/               unit test
.github/             CI và biểu đồ cho README
pyproject.toml       cấu hình pytest và ruff
requirements.txt     thư viện (requirements-dev.txt: test và lint)
```

## Cách chạy

Cài thư viện trước:

```bash
pip install -r requirements.txt
```

| Phần | Lệnh |
|---|---|
| Tải dữ liệu, in kích thước các tập | `python src/data.py` |
| Baseline TF-IDF | `python src/baseline.py` |
| LSTM, GRU, BiLSTM | `python src/train_rnn.py --cell lstm [--bidirectional] [--seed 42]` |
| PhoBERT | `python src/train_bert.py --model phobert [--seed 42] [--save]` |
| XLM-R | `python src/train_bert.py --model xlmr [--seed 42]` |
| Thí nghiệm PhoBERT | `python src/train_bert.py --model phobert [--class-weight] [--unaccented 0.3]` |
| Bảng kết quả | `python src/compare.py` |
| Báo cáo bộ câu khó | `python src/analyze_errors.py` |
| Dự đoán một câu | `python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"` |
| Toàn bộ quy trình trên GPU Kaggle | `notebooks/kaggle_train.ipynb` |
| Toàn bộ thí nghiệm PhoBERT trên GPU Kaggle | `notebooks/kaggle_experiments.ipynb` |
| Vẽ lại biểu đồ | `pip install matplotlib`, sau đó `python scripts/make_figures.py` |
| Test và lint | `pip install -r requirements-dev.txt`, sau đó `pytest` và `ruff check src tests scripts` |

Bản Hugging Face của UIT-VSFC dùng script tải dữ liệu mà các phiên bản `datasets` mới từ chối chạy, nên `src/data.py` chuyển sang bản parquet. Phương án cuối: đặt `train.csv`, `validation.csv`, `test.csv` (cột `sentence,sentiment`) vào `data/`. Tác giả bộ dữ liệu không nêu giấy phép nên dữ liệu được tải khi chạy và không được phân phối lại trong repo này.

`predict.py` nạp mô hình đã train trước đó; với Transformer cần train kèm `--save`.

## Hạn chế

- UIT-VSFC gồm phản hồi của một trường đại học, nên kết quả có thể không chuyển sang miền khác.
- Bộ câu khó nhỏ và viết tay; một số nhãn (câu đối lập và trung tính) mang tính đánh giá chủ quan.
- Seed chỉ thay đổi khởi tạo và thứ tự dữ liệu, nên độ lệch chuẩn báo cáo thấp hơn biến động thật do cách chia tập.
- Đầu vào PhoBERT được tách từ bằng `pyvi`, kém chính xác hơn bộ tách từ VnCoreNLP dùng trong công trình PhoBERT gốc.
- Mô hình hồi quy dùng embedding khởi tạo ngẫu nhiên.

## Tài liệu tham khảo

- Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*, KSE 2018.
- Nguyen và Nguyen, *PhoBERT: Pre-trained language models for Vietnamese*, Findings of EMNLP 2020.
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020 (XLM-R).

## Giấy phép

MIT
