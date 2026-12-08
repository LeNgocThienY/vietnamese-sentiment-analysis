# Phân loại cảm xúc phản hồi sinh viên tiếng Việt

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)

[English](README.md) | Tiếng Việt

Phân loại cảm xúc ba lớp (tiêu cực, trung tính, tích cực) cho phản hồi của sinh viên bằng tiếng Việt, dùng bộ dữ liệu [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback). Dự án so sánh baseline TF-IDF, mạng hồi quy (LSTM, GRU, BiLSTM) và các Transformer fine-tune (PhoBERT, XLM-R) trên tập test chính thức và trên một bộ câu khó tự viết.

PhoBERT fine-tune đạt macro-F1 0,838 (accuracy 94,0 %), so với 0,711 (89,7 %) của baseline TF-IDF. Chênh lệch gần như hoàn toàn đến từ lớp trung tính hiếm (F1 0,60 so với 0,30).

## Mục lục

- [Bài toán và dữ liệu](#bài-toán-và-dữ-liệu)
- [Kết quả](#kết-quả)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Cách chạy](#cách-chạy)
- [Hạn chế](#hạn-chế)

## Bài toán và dữ liệu

- **Bài toán:** phân loại một câu phản hồi của sinh viên là tiêu cực, trung tính hoặc tích cực.
- **Dữ liệu:** UIT-VSFC, 11.426 câu train, 1.583 validation và 3.166 test. Lớp trung tính hiếm (4-5 %) nên macro-F1 là chỉ số chính, accuracy được báo cáo kèm theo. Tác giả không nêu giấy phép; dữ liệu được tải khi chạy và không được phân phối lại trong repo này.
- **Làm sạch:** loại câu train trùng và câu train cũng xuất hiện trong validation hoặc test.
- **Bộ câu khó:** `data/hard_set.csv` gồm 60 câu viết tay chia thành năm nhóm (phủ định, đối lập, mỉa mai, viết tắt/không dấu, câu thường), mỗi nhóm 12 câu, có nhãn ba lớp.
- **Mô hình:**
  - TF-IDF (unigram và bigram) với Logistic Regression.
  - LSTM, GRU và BiLSTM: 2 lớp, chuỗi đóng gói, pooling max và mean có mask.
  - `vinai/phobert-base` (đầu vào tách từ bằng `pyvi`) và `xlm-roberta-base`, fine-tune 4 epoch.
- **Đánh giá:** các mô hình neural huấn luyện với ba seed (42, 22, 202), báo cáo dạng trung bình ± độ lệch chuẩn. TF-IDF mang tính xác định nên chỉ có một lần chạy.

## Kết quả

Tập test chính thức (3.166 câu). Độ chính xác trên bộ câu khó tính trên 60 câu viết tay.

| Mô hình | Accuracy | Macro-F1 | F1 trung tính | Acc câu khó |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,897 | 0,711 | 0,296 | 0,600 |
| LSTM | 0,900 | 0,726 ± 0,014 | 0,337 | 0,572 |
| GRU | 0,902 | 0,740 ± 0,008 | 0,374 | 0,578 |
| BiLSTM | 0,903 | 0,756 ± 0,014 | 0,419 | 0,628 |
| XLM-R | 0,934 | 0,823 ± 0,006 | 0,567 | 0,717 |
| **PhoBERT** | **0,940** | **0,838 ± 0,003** | **0,602** | **0,739** |

- Accuracy che giấu sự khác biệt: mọi mô hình đều đạt 0,90 đến 0,94, nhưng macro-F1 dao động từ 0,71 đến 0,84.
- PhoBERT hơn XLM-R, nên tiền huấn luyện riêng cho tiếng Việt có ích. Chênh lệch nhỏ nhưng lớn hơn biến động giữa các seed.
- Các mô hình hồi quy gần baseline về accuracy và tốt hơn về macro-F1. BiLSTM tốt nhất trong nhóm này.
- Thời gian huấn luyện trên một GPU T4: TF-IDF 4 giây, mô hình hồi quy 22-44 giây, PhoBERT khoảng 340 giây, XLM-R khoảng 590 giây mỗi lần chạy.

Số liệu đầy đủ của từng lần chạy nằm trong `results/`.

### Bộ câu khó

Độ chính xác theo nhóm, trung bình trên các seed.

| Nhóm | TF-IDF | BiLSTM | PhoBERT | XLM-R |
|---|---|---|---|---|
| Đối lập ("... nhưng ...") | 0,58 | 0,61 | 0,92 | 0,92 |
| Phủ định | 0,33 | 0,50 | 0,69 | 0,61 |
| Câu thường | 0,67 | 0,69 | 1,00 | 0,94 |
| Mỉa mai | 0,67 | 0,69 | 0,50 | 0,50 |
| Viết tắt, không dấu | 0,75 | 0,64 | 0,58 | 0,61 |

- Các Transformer dẫn đầu rõ rệt ở câu đối lập và câu phủ định.
- Không mô hình nào xử lý tốt câu mỉa mai.
- Với văn bản viết tắt, không dấu, các Transformer thấp hơn TF-IDF. Huấn luyện thêm bản sao không dấu của dữ liệu đảo ngược điều này (phần sau).
- Mỗi nhóm có 12 câu nên một câu làm lệch điểm khoảng 8 điểm: kết quả theo nhóm chỉ mang tính tham khảo.

### Cải thiện PhoBERT

Hai thay đổi nhắm vào các điểm yếu ở trên, thử riêng từng cái và cả hai cùng lúc (mỗi cấu hình ba seed). Lần chạy PhoBERT chuẩn được chạy lại và cho đúng kết quả cũ.

| Biến thể | Accuracy | Macro-F1 | F1 trung tính | Acc câu khó | Acc câu viết tắt |
|---|---|---|---|---|---|
| PhoBERT (chuẩn) | 0,940 | 0,838 ± 0,003 | 0,602 | 0,739 | 0,58 |
| + trọng số lớp | 0,938 | 0,839 ± 0,010 | 0,608 | 0,711 | 0,61 |
| + bản sao không dấu | 0,938 | 0,824 ± 0,004 | 0,560 | 0,767 | 0,83 |
| + cả hai | 0,938 | **0,844 ± 0,004** | **0,621** | 0,717 | 0,78 |

- **Trọng số lớp** (loss theo nghịch đảo tần suất lớp) không có tác dụng riêng lẻ: macro-F1 không đổi trong phạm vi biến động giữa các seed, độ chính xác trên bộ câu khó còn thấp hơn.
- **Bản sao không dấu** (30 % câu train được thêm lại ở dạng bỏ dấu) nâng độ chính xác trên câu viết tắt từ 0,58 lên 0,83, cao hơn TF-IDF (0,75). Điều này ủng hộ giải thích rằng mô hình gặp khó với văn bản không dấu. Đổi lại macro-F1 trên tập test chính thức giảm 1,5 điểm, vì các câu ở đó chủ yếu có dấu.
- **Cả hai cùng lúc** cho macro-F1 và F1 trung tính cao nhất, nhưng chỉ hơn bản chuẩn +0,006 (khoảng một đến hai độ lệch chuẩn), và câu đối lập, câu phủ định kém đi (0,81 và 0,58 so với 0,92 và 0,69).
- Không biến thể nào tốt hơn ở mọi chỉ số, nên PhoBERT chuẩn vẫn là mặc định. Bản sao không dấu đáng dùng khi đầu vào là văn bản viết tắt, không dấu. Nhóm câu viết tắt chỉ có 12 câu, nên 0,58 lên 0,83 tương ứng ba câu; số liệu theo nhóm nằm trong `results/hard_set_by_category_experiments.md`.

## Cấu trúc repo

```
src/
  config.py          đường dẫn, nhãn, seed, tên mô hình
  preprocess.py      chuẩn hóa, tách âm tiết, tách từ
  data.py            tải, làm sạch, chia tập
  baseline.py        TF-IDF + Logistic Regression
  models.py          SentimentRNN
  rnn_data.py        từ điển, mã hóa và tạo batch cho RNN
  train_rnn.py       huấn luyện và đánh giá RNN
  augment.py         tăng cường dữ liệu không dấu
  train_bert.py      fine-tune Transformer
  metrics.py         chỉ số và file kết quả
  predict.py         dự đoán với mô hình đã train
  compare.py         bảng kết quả (trung bình ± độ lệch chuẩn)
  analyze_errors.py  báo cáo bộ câu khó
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook huấn luyện trên Kaggle
results/             số liệu của các lần chạy đã báo cáo
tests/               unit test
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
| Thí nghiệm cải thiện PhoBERT (trọng số lớp, tăng cường dữ liệu không dấu) | `python src/train_bert.py --model phobert [--class-weight] [--unaccented 0.3]`; cả bộ trong `notebooks/kaggle_experiments.ipynb` |
| Bảng kết quả | `python src/compare.py` |
| Báo cáo bộ câu khó | `python src/analyze_errors.py` |
| Dự đoán một câu | `python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"` |
| Toàn bộ quy trình trên GPU Kaggle | `notebooks/kaggle_train.ipynb` |
| Test và lint | `pip install -r requirements-dev.txt`, sau đó `pytest` và `ruff check src tests` |

Bản Hugging Face của UIT-VSFC dùng script tải dữ liệu mà các phiên bản `datasets` mới từ chối chạy, nên `src/data.py` chuyển sang bản parquet. Phương án cuối: đặt `train.csv`, `validation.csv`, `test.csv` (cột `sentence,sentiment`) vào `data/`.

`predict.py` nạp mô hình đã train trước đó; với Transformer cần train kèm `--save`.

## Hạn chế

- UIT-VSFC gồm phản hồi của một trường đại học, nên kết quả có thể không chuyển sang miền khác.
- Bộ câu khó nhỏ và viết tay; một số nhãn (câu đối lập và trung tính) mang tính đánh giá chủ quan.
- Seed chỉ thay đổi khởi tạo và thứ tự dữ liệu, nên độ lệch chuẩn báo cáo thấp hơn biến động thật do cách chia tập.
- Đầu vào PhoBERT được tách từ bằng `pyvi`, kém chính xác hơn bộ tách từ VnCoreNLP dùng trong công trình PhoBERT gốc.
- Mô hình hồi quy dùng embedding khởi tạo ngẫu nhiên.

## Giấy phép

MIT
