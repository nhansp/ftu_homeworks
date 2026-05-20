---
marp: true
theme: default
paginate: true
size: 16:9
header: 'Phân loại cảm xúc phản hồi sinh viên Việt Nam - Bài tập lập trình 2 - Học máy'
style: |
 section { font-size: 26px; }
 h1 { font-size: 44px; }
 h2 { font-size: 34px; }
 table { font-size: 22px; }
 code { font-size: 0.85em; }
---

# Phân loại cảm xúc phản hồi sinh viên Việt Nam với PhoBERT

Bài tập lập trình 2 - Học máy

Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc

20/05/2026

---

## Bài toán và bộ dữ liệu

Đây là bài toán phân loại cảm xúc ba lớp trên các câu phản hồi ngắn của sinh viên, gồm tiêu cực, trung tính và tích cực. Bộ dữ liệu cung cấp kèm đề bài có khoảng 16.000 câu đã được con người gán nhãn, được chia sẵn thành 11.426 câu cho tập huấn luyện, 1.583 câu cho tập phát triển, và 3.166 câu cho tập kiểm tra. Nhóm chọn cách đánh giá bằng các độ đo precision, recall và F1, cả theo từng lớp và theo dạng trung bình macro và weighted.

Bộ dữ liệu này thú vị vì nhãn rất đáng tin cậy, với Am bằng 91.20 phần trăm về mức đồng thuận giữa các annotator cho nhiệm vụ cảm xúc, nhưng lại mất cân bằng rất nặng. Lớp trung tính chỉ chiếm khoảng 4% dữ liệu. Baseline Maximum Entropy được công bố đạt 87.94 macro F1, nhưng riêng lớp trung tính chỉ dừng ở 33.99 F1. Khoảng cách đó là mục tiêu nhóm chúng mình muốn xử lý.

---

## Tổng quan đường ống xử lý

```
sents.txt và sentiments.txt
                 |
                 v
   chuẩn hóa, sau đó tách từ bằng pyvi
                 |     (từ ghép nối bằng "_", ví dụ "giáo_trình", "đầy_đủ")
                 v
   PhoBERT base v2 tokenizer, rồi tinh chỉnh
                 |     (5 epoch, AdamW, lr 2e 5)
                 v
   lớp phân loại (3 logits)
                 |
                 v
   Precision, Recall, F1, ma trận nhầm lẫn, phân tích lỗi
```

và backbone là `vinai/phobert-base-v2`, với bốn cấu hình hàm `loss` khác nhau.

---

## Kỹ thuật thứ nhất, PhoBERT base v2

PhoBERT là một encoder dạng RoBERTa của VinAI Research, được huấn luyện trước trên 20 GB văn bản tiếng Việt. Mô hình có khoảng 135 triệu tham số. Từ vựng của PhoBERT học trên dữ liệu tiếng Việt đã tách từ, vì thế bước pyvi là bắt buộc. Nhóm tinh chỉnh toàn bộ encoder theo lối end-to-end, với một lớp tuyến tính phân loại đặt trên biểu diễn `[CLS]`.

---

### Siêu tham số

| Cài đặt | Giá trị |
|---|---|
| Độ dài tối đa | 128 token |
| Kích thước batch | 32 cho `train`, 64 cho `eval` |
| Bộ tối ưu | AdamW, `weight_decay` 0.01 |
| Tốc độ học | 2e 5, tuyến tính, warmup 10% |
| Số epoch | 5 |
| Độ chính xác số học | fp16 |
| Tiêu chí chọn mô hình | macro F1 tốt nhất trên dev |

---

## Kỹ thuật thứ hai, xử lý mất cân bằng lớp

Lớp trung tính chỉ chiếm 4 phần trăm dữ liệu, nên cross entropy thông thường sẽ dự đoán thiếu lớp này một cách hệ thống.

Cross entropy có trọng số lớp nhân loss của từng mẫu với một trọng số theo nghịch đảo tần suất:
    `w_y = N / (C * n_y)`,
rồi chuẩn hóa cho trọng số trung bình bằng một.

Focal loss (Lin et al, 2017) được viết là 
    `L_focal = -alpha_y * (1 - p_y) ^ gamma * log p_y`. 
Số mũ `gamma` làm giảm đóng góp của các ví dụ dễ, tức các ví dụ mô hình đã dự đoán tự tin. 

Trong bài này, ta chọn `gamma = 2`. Tham số alpha theo từng lớp cho phép kết hợp focal loss với hiệu chỉnh mất cân bằng.

---

## Thiết kế ablation

Cùng backbone và cùng siêu tham số cho cả 4 lần chạy, chỉ riêng hàm mất mát thay đổi.

| Biến thể | Loss | Trọng số lớp |
|---|---|---|
| `vanilla` | CE | không |
| `weighted_ce` | CE | nghịch đảo tần suất |
| `focal_g2` | Focal, gamma 2 | không |
| `focal_weighted` | Focal, gamma 2 | nghịch đảo tần suất |

Benchmark: 4 lần chạy mất 50 phút (GPU T4, Google Colab)

---

## Kết quả chính trên tập kiểm tra

| Model | Acc | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 |
|---|---|---|---|---|---|---|
| vanilla | 0.9387 | 0.8271 | 0.9355 | 0.9568 | 0.5694 | 0.9551 |
| weighted_ce | 0.9397 | 0.8443 | 0.9391 | 0.9567 | 0.6192 | 0.9571 |
| focal_g2 | 0.9425 | 0.8363 | 0.9388 | 0.9592 | 0.5926 | 0.9571 |
| focal_weighted | 0.9416 | 0.8452 | 0.9403 | 0.9588 | 0.6194 | 0.9576 |

Mô hình tốt nhất: `focal_weighted`.

Macro F1: 84.52%, cao hơn baseline MaxEnt -3.42%.

F1 lớp trung tính: 61.94%, cao hơn mức 33.99 của baseline +27.95%.

---

## Báo cáo theo từng lớp của mô hình tốt nhất

| Class | Precision | Recall | F1 score | Support |
|---|---|---|---|---|
| negative | 0.9511 | 0.9666 | 0.9588 | 1409 |
| neutral | 0.6713 | 0.5749 | 0.6194 | 167 |
| positive | 0.9573 | 0.9579 | 0.9576 | 1590 |
| macro avg | 0.8599 | 0.8331 | 0.8452 | 3166 |
| weighted avg | 0.9394 | 0.9416 | 0.9403 | 3166 |

---

Để so sánh với baseline MaxEnt của Nguyen et al, 2018:

| Lớp | Precision | Recall | F1 |
|---------|-----------|-------|-------|
| Tích cực | 91.69 | 90.94 | 91.32 |
| Tiêu cực | 87.69 | 93.54 | 90.52 |
| Trung tính | 50.00 | 25.75 | 33.99 |
| Trung bình | 87.71 | 88.66 | 87.94 |

---

## Confusion matrix và mô hình tốt nhất

![w:540 center](cm_focal_weighted.png)

Phần lớn các lỗi còn lại nằm giữa lớp trung tính và lớp tích cực. Nhiều lỗi rơi vào các câu mô tả ngắn, vô tình mang vài cụm từ có sắc thái tích cực nhẹ.

---

## F1 score theo độ dài câu

![w:640 center](length_focal_weighted.png)

Mô hình làm tốt nhất với các câu từ 6 đến 15 từ, cũng là phần đông của bộ dữ liệu. Các câu rất ngắn, từ năm từ trở xuống, khó hơn vì thiếu ngữ cảnh. Các câu trên 20 từ ít gặp, nên kết quả của nhóm này cũng nhiễu hơn.

---

## Phân tích lỗi, định tính

Các nguyên nhân chính của lỗi rơi vào ba nhóm:

- Thứ nhất, câu mỉa mai hoặc đan xen cảm xúc, ví dụ "dễ_hiểu nhưng nhiều lúc hơi nhanh", được `annotator` gán nhãn tiêu cực vì vế sau mang tín hiệu mạnh hơn. Mô hình lại bám vào vế đầu và chọn tích cực.

- Thứ hai, các câu góp ý nói lịch sự, ví dụ "nên cải_thiện chiếu_sáng", được gán nhãn tiêu cực nhưng bề mặt câu lại nghe như một lời đề nghị.

- Thứ ba, các phản hồi chỉ một, hai từ như "ổn" hay "tạm được", bản thân chúng không mang đủ tín hiệu để phân loại.

- Đây cũng là những hạn chế đã được biết tới của các mô hình cảm xúc tiếng Việt ở mức câu, và bài báo gốc cũng coi đó là hướng phát triển trong tương lai.

---

## Điểm mới, đóng góp của bài

**Trực tiếp tấn công vào lớp trung tính**: F1 của lớp này tăng từ 33.99% -> 61.94% trong biến thể tốt nhất của nhóm.

Mỗi kỹ thuật được tách biệt rõ ràng: Trọng số lớp, focal loss, và kết hợp cả hai, mỗi cách đều có một dòng riêng, mọi siêu tham số khác giữ cố định.

Tính kỹ thuật chắc chắn: Mỗi thí nghiệm có một dataclass cấu hình tái lập được, có bước tách từ pyvi rõ ràng mà nhiều người hay bỏ qua, và toàn bộ độ đo, dự đoán cùng hình ảnh đều được lưu dưới dạng JSON và PNG để cung cấp dữ liệu cho báo cáo.

---

## Hạn chế và hướng phát triển

* Seed = 42, và trung bình 3 seed có thể thu hẹp dao động khoảng nửa điểm F1.

* Chỉ dùng PhoBERT base. PhoBERT large có thể thêm khoảng một điểm F1, nhưng chi phí tính toán tăng gấp ba.

* Chưa áp dụng tăng cường dữ liệu. Back translation hay diễn giải lại câu cho lớp trung tính là bước tiếp theo rõ ràng.

* Chưa có pretraining tiếp tục theo miền. Việc tiền huấn luyện thêm trên văn bản giáo dục tiếng Việt có thể giúp ích.

* Đây là bài toán ở mức câu, chưa xử lý được các bộ dữ liệu ở mức tài liệu.
---

## Kiểm thử

Tất cả nằm trong repo:

```
src/         Python dạng module, gồm data, preprocess, losses, model, metrics, analysis
notebooks/   một notebook Colab duy nhất, chạy toàn bộ quy trình
scripts/     CLI để chạy thí nghiệm ngoài Colab
outputs/     các độ đo, hình ảnh, báo cáo và slide được sinh tự động
```

Để kiểm thử: mở `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb` trên Google Colab (T4 runtime).

---

## Cảm ơn thầy cô và các bạn đã lắng nghe!

Nhóm rất mong nhận được đóng góp từ mọi người!

Tài liệu tham khảo:

* Nguyen et al. Vietnamese Students' Feedback Corpus for Sentiment Analysis. KSE 2018.

* Nguyen, Nguyen. PhoBERT, Pre trained language models for Vietnamese. Findings of EMNLP 2020.

* Lin et al. Focal Loss for Dense Object Detection. ICCV 2017.
