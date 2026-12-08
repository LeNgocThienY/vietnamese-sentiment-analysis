# Phân loại cảm xúc phản hồi sinh viên tiếng Việt

[![CI](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/LeNgocThienY/vietnamese-sentiment-analysis/actions/workflows/ci.yml)

Phân loại cảm xúc ba lớp (tiêu cực, trung tính, tích cực) cho phản hồi của sinh viên bằng tiếng Việt ([UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)). So sánh baseline TF-IDF, mạng hồi quy (LSTM, GRU, BiLSTM) và các Transformer fine-tune (PhoBERT, XLM-R) trên tập test chính thức và trên một bộ câu khó tự viết (phủ định, đối lập, mỉa mai, viết tắt/không dấu).

**PhoBERT fine-tune đạt macro-F1 0,838 (accuracy 94,0 %), so với 0,711 (89,7 %) của baseline TF-IDF; chênh lệch gần như hoàn toàn đến từ lớp trung tính hiếm (F1 0,60 so với 0,30).**

## Kết quả

Tập test chính thức (3.166 câu). Trung bình ± độ lệch chuẩn trên ba seed (42, 22, 202); baseline TF-IDF mang tính xác định nên chỉ có một lần chạy.

| Mô hình | Accuracy | Macro-F1 | F1 tiêu cực | F1 trung tính | F1 tích cực | Acc câu khó |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0,8973 | 0,7111 | 0,9158 | 0,2963 | 0,9211 | 0,600 |
| LSTM | 0,8995 ± 0,0024 | 0,7263 ± 0,0141 | 0,9167 ± 0,0023 | 0,3368 ± 0,0380 | 0,9254 ± 0,0019 | 0,572 ± 0,019 |
| GRU | 0,9021 ± 0,0036 | 0,7401 ± 0,0084 | 0,9197 ± 0,0047 | 0,3741 ± 0,0191 | 0,9265 ± 0,0019 | 0,578 ± 0,035 |
| BiLSTM | 0,9027 ± 0,0014 | 0,7558 ± 0,0144 | 0,9201 ± 0,0017 | 0,4189 ± 0,0403 | 0,9283 ± 0,0019 | 0,628 ± 0,019 |
| XLM-R | 0,9335 ± 0,0007 | 0,8226 ± 0,0056 | 0,9506 ± 0,0012 | 0,5674 ± 0,0171 | 0,9497 ± 0,0007 | 0,717 ± 0,000 |
| **PhoBERT** | **0,9403 ± 0,0014** | **0,8380 ± 0,0029** | **0,9554 ± 0,0021** | **0,6015 ± 0,0119** | **0,9573 ± 0,0014** | **0,739 ± 0,026** |

Thời gian huấn luyện trên một GPU T4: TF-IDF 4 giây, RNN 22-44 giây, PhoBERT khoảng 340 giây, XLM-R khoảng 590 giây mỗi lần chạy. Số liệu gốc nằm trong `results/`.

- **Accuracy che giấu sự khác biệt.** Mọi mô hình đều đạt accuracy từ 0,90 đến 0,94, nhưng macro-F1 dao động từ 0,71 đến 0,84. Lớp trung tính chỉ chiếm khoảng 4-5 % dữ liệu và là nơi các mô hình khác nhau nhiều nhất.
- **PhoBERT hơn XLM-R** (macro-F1 0,838 ± 0,003 so với 0,823 ± 0,006), nên tiền huấn luyện riêng cho tiếng Việt có ích; với ba seed, chênh lệch nhỏ nhưng lớn hơn biến động giữa các seed.
- **Các mô hình hồi quy gần baseline về accuracy** (+0,2 đến +0,5 điểm) và tốt hơn về macro-F1 (+1,5 đến +4,5 điểm). BiLSTM tốt nhất trong nhóm này.

### Bộ câu khó

`data/hard_set.csv` gồm 60 câu viết tay chia thành năm nhóm (mỗi nhóm 12 câu), mỗi câu có nhãn ba lớp. Độ chính xác theo nhóm, trung bình trên các seed:

| Nhóm | TF-IDF | LSTM | GRU | BiLSTM | PhoBERT | XLM-R |
|---|---|---|---|---|---|---|
| Đối lập ("... nhưng ...") | 0,58 | 0,50 | 0,47 | 0,61 | 0,92 | 0,92 |
| Phủ định | 0,33 | 0,44 | 0,47 | 0,50 | 0,69 | 0,61 |
| Câu thường | 0,67 | 0,72 | 0,69 | 0,69 | 1,00 | 0,94 |
| Mỉa mai | 0,67 | 0,50 | 0,58 | 0,69 | 0,50 | 0,50 |
| Viết tắt, không dấu | 0,75 | 0,69 | 0,67 | 0,64 | 0,58 | 0,61 |
| Tất cả | 0,60 | 0,57 | 0,58 | 0,63 | 0,74 | 0,72 |

- Các Transformer dẫn đầu rõ rệt ở câu đối lập và câu phủ định.
- Không mô hình nào xử lý tốt câu mỉa mai (cao nhất 0,69).
- Với văn bản viết tắt, không dấu, các Transformer thấp hơn baseline TF-IDF. Một lý do có thể là chúng được huấn luyện trước chủ yếu trên văn bản chuẩn, có dấu; điều này chưa được kiểm chứng.
- Mỗi nhóm có 12 câu nên một câu làm lệch điểm nhóm khoảng 8 điểm: kết quả theo nhóm chỉ mang tính tham khảo.

## Bài toán và dữ liệu

- **Dữ liệu:** UIT-VSFC, 11.426 câu train, 1.583 validation, 3.166 test, nhãn tiêu cực, trung tính hoặc tích cực. Các lớp mất cân bằng (lớp trung tính hiếm) nên macro-F1 là chỉ số chính, accuracy được báo cáo kèm theo. Tác giả bộ dữ liệu không nêu giấy phép; dữ liệu được tải khi chạy và không được phân phối lại trong repo này.
- **Bộ câu khó:** `data/hard_set.csv`, 60 câu viết tay chia thành năm nhóm (phủ định, đối lập, mỉa mai, viết tắt/không dấu, câu thường) với nhãn ba lớp.
- **Làm sạch:** loại câu train trùng và câu train cũng xuất hiện trong validation hoặc test.

## Phương pháp

- **Tiền xử lý:** Unicode NFC, chữ thường, tách âm tiết, mở rộng các cách viết tắt phổ biến (`ko`, `đc`, `gv`, ...). Giữ stopword để từ phủ định (`không`, `chẳng`, `chưa`) đến được mô hình.
- **Baseline:** TF-IDF unigram và bigram, Logistic Regression.
- **Mô hình hồi quy:** embedding, LSTM hoặc GRU 2 lớp (có thể hai chiều) trên chuỗi đã đóng gói, pooling max và mean có mask, lớp tuyến tính. Adam (learning rate 1e-3), gradient clipping, early stopping theo validation loss.
- **Transformer:** `vinai/phobert-base` (đầu vào tách từ bằng `pyvi`) và `xlm-roberta-base`, fine-tune bằng `Trainer` của Hugging Face (4 epoch, batch 16, learning rate 2e-5, chọn epoch tốt nhất theo macro-F1 trên validation).
- **Đánh giá:** mỗi mô hình neural huấn luyện với ba seed (42, 22, 202); kết quả báo cáo dạng trung bình ± độ lệch chuẩn.

## Cách chạy

```bash
pip install -r requirements.txt
python src/data.py                  # tải dữ liệu, in kích thước các tập và phân bố nhãn
python src/baseline.py
python src/train_rnn.py --cell lstm [--bidirectional] [--seed 42]
python src/train_bert.py --model phobert [--seed 42] [--save]
python src/train_bert.py --model xlmr
python src/compare.py               # bảng kết quả
python src/analyze_errors.py        # báo cáo bộ câu khó
python src/predict.py --model phobert "giảng viên dạy không hề khó hiểu"
```

Bản Hugging Face của UIT-VSFC dùng script tải dữ liệu mà các phiên bản `datasets` mới từ chối chạy; `src/data.py` khi đó chuyển sang bản parquet. Phương án cuối: đặt `train.csv`, `validation.csv`, `test.csv` (cột `sentence,sentiment`) vào `data/`.

`notebooks/kaggle_train.ipynb` chạy toàn bộ quy trình trên GPU của Kaggle. Test và lint: `pip install -r requirements-dev.txt`, sau đó `pytest` và `ruff check src tests`.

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
  train_bert.py      fine-tune Transformer
  metrics.py         chỉ số và file kết quả
  predict.py         dự đoán với mọi mô hình đã train
  compare.py         bảng kết quả (trung bình ± độ lệch chuẩn)
  analyze_errors.py  báo cáo bộ câu khó
data/hard_set.csv    các câu đánh giá tự viết
notebooks/           notebook huấn luyện trên Kaggle
results/             số liệu của lần chạy đã báo cáo
tests/
```

## Hạn chế

- UIT-VSFC gồm phản hồi của một trường đại học, nên kết quả có thể không chuyển sang miền khác.
- Bộ câu khó nhỏ và viết tay; một số nhãn (câu đối lập và trung tính) mang tính đánh giá chủ quan.
- Đầu vào PhoBERT được tách từ bằng `pyvi`, kém chính xác hơn bộ tách từ VnCoreNLP dùng trong công trình PhoBERT gốc.
- Kết quả lấy từ cách chia chính thức với ba seed; seed chỉ thay đổi khởi tạo và thứ tự dữ liệu, nên độ lệch chuẩn báo cáo thấp hơn biến động thật do cách chia tập.
- Mô hình hồi quy dùng embedding khởi tạo ngẫu nhiên.

## Giấy phép

MIT
