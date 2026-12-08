# Phân loại cảm xúc phản hồi sinh viên tiếng Việt

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[English](README.md) | Tiếng Việt

Dự án phân loại phản hồi của sinh viên bằng tiếng Việt thành tiêu cực, trung tính hoặc tích cực, trên bộ dữ liệu [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback). Dự án so sánh baseline TF-IDF, ba mạng hồi quy và hai Transformer fine-tune trên tập test chính thức và trên một bộ câu khó tự viết, rồi thử sửa các điểm yếu tìm được.

## Phát hiện chính

- **Mô hình tốt nhất:** PhoBERT đạt macro-F1 0,838 (accuracy 94,0 %). TF-IDF đạt 0,711 (89,7 %).
- **Lớp hiếm:** Khoảng cách đến từ lớp trung tính, chỉ chiếm 4-5 % dữ liệu. F1 của lớp này là 0,60 với PhoBERT và 0,30 với TF-IDF.
- **Điểm yếu:** Transformer xử lý tốt câu phủ định và đối lập nhưng không xử lý được câu mỉa mai. Với văn bản viết tắt, không dấu, Transformer thấp hơn TF-IDF.
- **Cách sửa:** Thêm bản sao không dấu của dữ liệu huấn luyện nâng độ chính xác trên câu viết tắt từ 0,58 lên 0,83, đổi lại macro-F1 giảm 1,5 điểm. Trọng số lớp không có tác dụng.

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
| Bài toán | Phân loại một câu phản hồi là tiêu cực, trung tính hoặc tích cực. |
| Dữ liệu | UIT-VSFC gồm 11.426 câu train, 1.583 câu validation và 3.166 câu test. Lớp trung tính chiếm 4-5 %. |
| Làm sạch | Bỏ câu train trùng lặp, và câu train cũng xuất hiện trong validation hoặc test. |
| Chỉ số | Macro-F1, vì accuracy che giấu lớp trung tính hiếm. |
| Mô hình | TF-IDF với Logistic Regression, ba mạng hồi quy (LSTM, GRU, BiLSTM), PhoBERT (`vinai/phobert-base`) và XLM-R (`xlm-roberta-base`). |
| Seed | Các mô hình neural chạy với seed 42, 22 và 202, báo cáo trung bình ± độ lệch chuẩn. TF-IDF mang tính xác định. |
| Bộ câu khó | 60 câu viết tay trong `data/hard_set.csv`, mỗi nhóm 12 câu: phủ định, đối lập, mỉa mai, viết tắt và câu thường. |
| Xử lý văn bản | Văn bản được chuẩn hóa và mở rộng các cách viết tắt phổ biến. Giữ stopword để từ phủ định đến được mô hình. Đầu vào PhoBERT được tách từ bằng `pyvi`. |

Transformer được fine-tune 4 epoch (batch 16, learning rate 2e-5). Mạng hồi quy có 2 lớp, huấn luyện bằng Adam (learning rate 1e-3) và dừng sớm.

## Kết quả

| Mô hình | Accuracy | Macro-F1 | F1 tiêu cực | F1 trung tính | F1 tích cực | Acc câu khó |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,897 | 0,711 | 0,916 | 0,296 | 0,921 | 0,600 |
| LSTM | 0,899 | 0,726 ± 0,014 | 0,917 | 0,337 | 0,925 | 0,572 |
| GRU | 0,902 | 0,740 ± 0,008 | 0,920 | 0,374 | 0,926 | 0,578 |
| BiLSTM | 0,903 | 0,756 ± 0,014 | 0,920 | 0,419 | 0,928 | 0,628 |
| XLM-R | 0,933 | 0,823 ± 0,006 | 0,951 | 0,567 | 0,950 | 0,717 |
| PhoBERT | 0,940 | 0,838 ± 0,003 | 0,955 | 0,601 | 0,957 | 0,739 |

- **Accuracy che giấu khác biệt:** Mọi mô hình đạt accuracy từ 0,90 đến 0,94, nhưng macro-F1 dao động từ 0,71 đến 0,84.
- **Tiền huấn luyện riêng cho tiếng Việt:** PhoBERT hơn XLM-R 0,015 macro-F1, lớn hơn biến động giữa các seed.
- **Mạng hồi quy:** Accuracy ngang baseline, macro-F1 cao hơn. BiLSTM tốt nhất trong nhóm.
- **Thời gian huấn luyện:** Trên một GPU T4, mỗi lần chạy mất 4 giây với TF-IDF, 27-37 giây với mạng hồi quy, khoảng 340 giây với PhoBERT và khoảng 590 giây với XLM-R.

Số liệu của từng lần chạy nằm trong `results/`.

## Bộ câu khó

![Độ chính xác của từng mô hình trên bộ câu khó, theo nhóm](.github/assets/hard_set_vi.png)

- **Đối lập và phủ định:** Transformer dẫn đầu. PhoBERT đạt 0,92 và 0,69, so với 0,58 và 0,33 của TF-IDF.
- **Mỉa mai:** Không mô hình nào xử lý được. Điểm cao nhất là 0,69.
- **Văn bản viết tắt:** Transformer đạt 0,58 và 0,61, thấp hơn TF-IDF (0,75).
- **Cỡ mẫu:** Mỗi nhóm có 12 câu, nên một câu làm lệch điểm 8 điểm.

## Cải thiện PhoBERT

Hai thay đổi nhắm vào các điểm yếu ở trên. Mỗi thay đổi được thử riêng và cùng nhau, với ba seed. Lần chạy PhoBERT chuẩn được chạy lại và cho cùng kết quả.

![Tác động của trọng số lớp và bản sao không dấu lên PhoBERT](.github/assets/experiments_vi.png)

| Biến thể | Accuracy | Macro-F1 | F1 trung tính | Acc câu khó | Acc câu viết tắt |
|---|---|---|---|---|---|
| PhoBERT (chuẩn) | 0,940 | 0,838 ± 0,003 | 0,601 | 0,739 | 0,58 |
| Thêm trọng số lớp | 0,938 | 0,839 ± 0,010 | 0,608 | 0,711 | 0,61 |
| Thêm bản sao không dấu | 0,938 | 0,823 ± 0,004 | 0,560 | 0,767 | 0,83 |
| Thêm cả hai | 0,938 | 0,844 ± 0,004 | 0,621 | 0,717 | 0,78 |

- **Trọng số lớp:** Loss được nhân theo nghịch đảo tần suất lớp. Macro-F1 không đổi trong phạm vi biến động giữa các seed, còn độ chính xác trên bộ câu khó giảm.
- **Bản sao không dấu:** 30 % câu train được thêm lại ở dạng bỏ dấu. Độ chính xác trên câu viết tắt tăng từ 0,58 lên 0,83, cao hơn TF-IDF. Macro-F1 giảm 1,5 điểm vì tập test chủ yếu có dấu.
- **Cả hai:** Macro-F1 cao nhất (0,844) nhưng chỉ hơn bản chuẩn 0,006, và câu đối lập, phủ định kém đi (0,81 và 0,58).
- **Quyết định:** PhoBERT chuẩn vẫn là mặc định. Dùng bản sao không dấu khi đầu vào là văn bản viết tắt.

Số liệu theo nhóm nằm trong `results/hard_set_by_category_experiments.md`. Nhóm viết tắt chỉ có 12 câu, nên mức tăng từ 0,58 lên 0,83 tương ứng ba câu.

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

Cài thư viện:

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

Bản Hugging Face của UIT-VSFC dùng script tải dữ liệu mà các phiên bản `datasets` mới không chạy, nên `src/data.py` chuyển sang bản parquet. Nếu vẫn lỗi, đặt `train.csv`, `validation.csv` và `test.csv` (cột `sentence,sentiment`) vào `data/`. Tác giả không nêu giấy phép, nên dữ liệu được tải khi chạy và không nằm trong repo này.

`predict.py` nạp mô hình đã train trước đó. Với Transformer, train kèm `--save`.

## Hạn chế

- **Miền dữ liệu:** UIT-VSFC chỉ gồm phản hồi của một trường đại học, nên kết quả có thể không áp dụng được cho miền khác.
- **Bộ câu khó:** Nhỏ và viết tay, một số nhãn (câu đối lập và trung tính) mang tính đánh giá chủ quan.
- **Seed:** Seed chỉ thay đổi khởi tạo và thứ tự dữ liệu, nên độ lệch chuẩn thấp hơn biến động thật do cách chia tập.
- **Tách từ:** `pyvi` kém chính xác hơn bộ tách từ VnCoreNLP dùng trong công trình PhoBERT gốc.
- **Embedding:** Mạng hồi quy dùng embedding khởi tạo ngẫu nhiên.

## Tài liệu tham khảo

- Nguyen et al., *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*, KSE 2018.
- Nguyen và Nguyen, *PhoBERT: Pre-trained language models for Vietnamese*, Findings of EMNLP 2020.
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020 (XLM-R).

## Giấy phép

MIT
