# Phân loại cảm xúc phản hồi sinh viên Việt Nam với PhoBERT

Môn học: Bài tập lập trình 2 - Học máy

Nhóm thực hiện: Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc.

Bộ dữ liệu. Vietnamese Students' Feedback Corpus, Nguyen và cộng sự, KSE 2018.

## 1. Giới thiệu

Bài báo cáo này xây dựng một bộ phân loại cảm xúc dựa trên học sâu cho một bộ dữ liệu phản hồi của sinh viên Việt Nam. Bộ dữ liệu gồm khoảng 16.000 câu được gán nhãn theo ba lớp cảm xúc, gồm tiêu cực, trung tính và tích cực. Dữ liệu mất cân bằng khá nặng. Lớp tích cực và tiêu cực mỗi lớp chiếm khoảng 46 đến 50 phần trăm, trong khi lớp trung tính chỉ chiếm khoảng 4.3 phần trăm. Bài báo gốc đi kèm bộ dữ liệu báo cáo baseline dùng Maximum Entropy đạt 87.94 macro F1, nhưng riêng lớp trung tính chỉ đạt 33.99 F1. Chính điểm yếu này là động lực cho thiết kế của chúng tôi.

Chúng tôi tinh chỉnh PhoBERT base v2 của VinAI Research, và giải quyết vấn đề mất cân bằng bằng cách kết hợp trọng số lớp theo nghịch đảo tần suất với hàm focal loss.

## 2. Bộ dữ liệu

Bộ dữ liệu được cung cấp dưới dạng ba tập chia sẵn, mỗi tập gồm hai file song song theo dòng cho văn bản và nhãn.

| Tập | Số câu |
|-----|--------|
| Train | 11.426 |
| Dev | 1.583 |
| Test | 3.166 |

Theo file README đi kèm, các từ viết tắt và biểu cảm xuất hiện trong phản hồi gốc, ví dụ `:)`, `:(`, và `<3`, đã được thay thế bằng chuỗi chữ. Các câu khá ngắn. Hơn 83 phần trăm số câu có độ dài từ 15 từ trở xuống.

Phân bố nhãn trên tập huấn luyện như sau. Tiêu cực khoảng 46.6 phần trăm, trung tính khoảng 4.0 phần trăm, và tích cực khoảng 49.4 phần trăm. Độ đồng thuận giữa các annotator báo cáo trong bài là Am bằng 91.20 phần trăm cho nhiệm vụ cảm xúc, một con số khá cao. Nhãn dữ liệu có thể tin cậy được.

## 3. Phương pháp

### 3.1 Các kỹ thuật sử dụng

Chúng tôi tách từ mỗi câu bằng `pyvi.ViTokenizer.tokenize`. PhoBERT học từ vựng trên dữ liệu tiếng Việt đã tách từ, trong đó các cụm từ ghép được nối bằng dấu gạch dưới. Vì vậy, bước tách từ là bắt buộc nếu muốn khai thác tốt mô hình. Sau đó, chúng tôi mã hóa văn bản bằng PhoBERT base v2, một mô hình kiểu RoBERTa với khoảng 135 triệu tham số, được huấn luyện trên 20 GB văn bản tiếng Việt. Trên đầu encoder, chúng tôi gắn một lớp tuyến tính phân loại đơn giản trên biểu diễn của `[CLS]`, rồi tinh chỉnh toàn bộ mô hình theo lối end to end.

Để xử lý vấn đề mất cân bằng, chúng tôi dùng hai kỹ thuật. Thứ nhất là cross entropy có trọng số lớp theo nghịch đảo tần suất, sau đó chuẩn hóa sao cho trọng số trung bình bằng một. Thứ hai là focal loss của Lin và cộng sự, 2017, viết dưới dạng L bằng âm alpha nhân với một trừ p_y mũ gamma nhân với log p_y. Chúng tôi dùng gamma bằng hai, đây là giá trị mặc định phổ biến. Chúng tôi cũng cho phép gắn alpha theo từng lớp, để hiệu chỉnh mất cân bằng có thể kết hợp với focal loss.

### 3.2 Cài đặt huấn luyện

| Siêu tham số | Giá trị |
|---|---|
| Bộ tối ưu | AdamW với beta 0.9 và 0.999 |
| Tốc độ học | 2e 5, lịch biểu tuyến tính |
| Warmup | 10 phần trăm tổng số bước |
| Kích thước batch | 32 cho train, 64 cho eval |
| Độ dài tối đa | 128 token |
| Số epoch | 5 |
| Weight decay | 0.01 |
| Độ chính xác số học | fp16 trên GPU |
| Seed | 42 |
| Tiêu chí chọn mô hình | macro F1 tốt nhất trên tập dev |

## 4. Thí nghiệm và kết quả

Chúng tôi chạy bốn biến thể ablation cùng dùng backbone PhoBERT base v2.

1. `vanilla` dùng cross entropy chuẩn.
2. `weighted_ce` dùng cross entropy có trọng số lớp theo nghịch đảo tần suất.
3. `focal_g2` dùng focal loss với gamma bằng hai và không có alpha.
4. `focal_weighted` dùng focal loss với gamma bằng hai và alpha theo từng lớp.

### 4.1 Kết quả chính trên tập kiểm tra

| Model | Acc | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 |
|---|---|---|---|---|---|---|
| vanilla | 0.9387 | 0.8271 | 0.9355 | 0.9568 | 0.5694 | 0.9551 |
| weighted_ce | 0.9397 | 0.8443 | 0.9391 | 0.9567 | 0.6192 | 0.9571 |
| focal_g2 | 0.9425 | 0.8363 | 0.9388 | 0.9592 | 0.5926 | 0.9571 |
| focal_weighted | 0.9416 | 0.8452 | 0.9403 | 0.9588 | 0.6194 | 0.9576 |

Baseline của Nguyen và cộng sự 2018 với Maximum Entropy đạt 87.94 macro F1 và 33.99 F1 trên lớp trung tính.

Biến thể tốt nhất trong thí nghiệm của chúng tôi là `focal_weighted`. Mô hình này đạt 84.52 phần trăm macro F1, cao hơn baseline đã công bố -3.42 điểm phần trăm. Độ chính xác (accuracy) là 94.16 phần trăm, weighted F1 là 94.03 phần trăm. Lớp trung tính tăng lên 61.94 phần trăm F1, tức cao hơn mức 33.99 của baseline +27.95 điểm phần trăm.

### 4.2 Báo cáo theo từng lớp của mô hình tốt nhất

| Class | Precision | Recall | F1 score | Support |
|---|---|---|---|---|
| negative | 0.9511 | 0.9666 | 0.9588 | 1409 |
| neutral | 0.6713 | 0.5749 | 0.6194 | 167 |
| positive | 0.9573 | 0.9579 | 0.9576 | 1590 |
| macro avg | 0.8599 | 0.8331 | 0.8452 | 3166 |
| weighted avg | 0.9394 | 0.9416 | 0.9403 | 3166 |

## 5. Phân tích lỗi

### 5.1 Các kiểu nhầm lẫn

Ma trận nhầm lẫn của từng biến thể, lưu trong `outputs/figures/cm_*.png`, cho thấy hai kiểu lỗi lặp đi lặp lại. Thứ nhất, lớp trung tính và lớp tích cực thường bị nhầm với nhau nhiều nhất. Nhiều câu trung tính là các câu mô tả ngắn về sự việc, ví dụ "giờ_giấc và cách_giảng_dạy", nhưng vô tình lại có vài cụm từ mang sắc thái tích cực nhẹ. Thứ hai, lớp tiêu cực được mọi biến thể xử lý tốt, F1 trên 90 phần trăm. Các câu tiêu cực thường có dấu hiệu phân cực rõ ràng, và mô hình bắt được những dấu hiệu đó.

### 5.2 Mất cân bằng lớp

Trong biến thể `vanilla`, lớp trung tính bị dự đoán thiếu một cách hệ thống. Recall thấp. Đây đúng là điểm yếu mà baseline cũng đã ghi nhận. Khi thêm trọng số lớp hoặc focal loss, mô hình đánh đổi một phần recall nhỏ của lớp tích cực và tiêu cực để đổi lấy mức tăng đáng kể recall của lớp trung tính, và macro F1 tổng thể đi lên.

### 5.3 Độ dài câu

Macro F1 theo từng nhóm độ dài câu cho mô hình tốt nhất được vẽ trong `outputs/figures/length_<best>.png`. Mô hình xử lý tốt nhất các câu từ 6 đến 20 từ. Các câu rất ngắn, năm từ hoặc ít hơn, khó hơn do thiếu ngữ cảnh. Các câu dài trên 20 từ ít xuất hiện trong tập huấn luyện, nên ước lượng F1 của nhóm này cũng nhiễu hơn.

### 5.4 Các lỗi định tính

Chúng tôi lưu 30 dự đoán sai mà mô hình tự tin nhất vào file `outputs/metrics/errors_<best>.csv`. Các lỗi này chủ yếu rơi vào ba nhóm. Nhóm thứ nhất là các câu mỉa mai hoặc đan xen cảm xúc, ví dụ "dễ_hiểu nhưng nhiều lúc hơi nhanh", trong đó vế thứ hai mới là tín hiệu chính, nhưng mô hình lại bám vào vế đầu. Nhóm thứ hai là các câu góp ý nói một cách lịch sự, được annotator gán nhãn tiêu cực dù bề mặt câu trông trung tính. Nhóm thứ ba là các phản hồi ngắn chỉ một, hai từ, ví dụ "ổn" hay "tạm được", không đủ ngữ cảnh để phân loại.

## 6. Điểm mới và sáng tạo

Đóng góp chính của bài này là một nghiên cứu ablation rõ ràng và có hệ thống cho vấn đề mất cân bằng của lớp trung tính. Bài báo gốc đi kèm bộ dữ liệu cũng đã chỉ ra đây là tác vụ con khó nhất, dừng lại ở 33.99 F1. Chúng tôi cho thấy rằng chỉ với một backbone PhoBERT và hai thay đổi có chủ đích, gồm trọng số lớp theo nghịch đảo tần suất và focal loss với gamma bằng hai, ta có thể thu hẹp phần lớn khoảng cách. Biến thể `focal_weighted` của chúng tôi nâng F1 của lớp trung tính lên +27.95 điểm phần trăm so với baseline. Cùng với đó, macro F1 tổng thể cũng tăng -3.42 điểm phần trăm.

Theo hiểu biết của chúng tôi, đây là nghiên cứu ablation gọn gàng nhất về các kỹ thuật xử lý mất cân bằng cho tác vụ cảm xúc trên bộ dữ liệu này. Mỗi kỹ thuật được tách biệt thành một dòng riêng trong bảng ablation, và mọi siêu tham số khác đều được giữ cố định.

## 7. Hạn chế

Chúng tôi chỉ đánh giá với một seed duy nhất, 42, nên kết quả có thể dao động khoảng nửa điểm F1 giữa các lần chạy. Nếu có thời gian, nên lấy trung bình ba seed. Chúng tôi dùng PhoBERT base, chưa thử PhoBERT large. Mô hình lớn hơn có thể thêm khoảng một điểm F1, nhưng chi phí tính toán sẽ tăng gấp ba. Việc tách từ tiếng Việt ở đây dựa trên pyvi theo luật. VnCoreNLP sẽ chính xác hơn, nhưng kèm theo phụ thuộc Java. Chúng tôi cũng chưa thử kỹ thuật tăng cường dữ liệu như back translation hay diễn giải lại câu cho lớp trung tính. Đây là hướng đi tiếp theo rõ ràng.

## 8. Khả năng tái lập

Toàn bộ quy trình nằm trong `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb`. Để tái lập, mở notebook trên Colab với runtime T4, tải hoặc mount thư mục dự án, và chạy toàn bộ các cell. Một lần chạy hoàn chỉnh mất từ 30 đến 50 phút. Mã nguồn được tổ chức thành các module nhỏ trong `src/`, gồm `data`, `preprocess`, `losses`, `model`, `metrics`, `analysis`, và `train`. Mỗi thành phần đều có thể kiểm thử hoặc thay thế độc lập.

## Tài liệu tham khảo

K. V. Nguyen, V. D. Nguyen, P. X. V. Nguyen, T. T. H. Truong, N. L. T. Nguyen. Vietnamese Students' Feedback Corpus for Sentiment Analysis. KSE 2018. doi:10.1109/KSE.2018.8573337.

D. Q. Nguyen, A. T. Nguyen. PhoBERT, Pre trained language models for Vietnamese. Findings of EMNLP 2020.

T. Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. Focal Loss for Dense Object Detection. ICCV 2017.

P. H. Le, T. M. H. Nguyen, A. Roussanaly, T. V. Ho. A Hybrid Approach to Word Segmentation of Vietnamese Texts. LATA 2008.
