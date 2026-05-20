# Phân loại cảm xúc phản hồi sinh viên Việt Nam với PhoBERT

Bài tập lập trình 2. Chúng tôi phân loại các câu phản hồi của sinh viên thành ba lớp cảm xúc là tiêu cực, trung tính và tích cực, dựa trên bộ dữ liệu khoảng 16.000 câu đã được con người gán nhãn. Mô hình sử dụng là PhoBERT base v2, được tinh chỉnh với bốn cấu hình hàm mất mát khác nhau. Chúng tôi đặc biệt chú ý đến lớp trung tính vì lớp này chỉ chiếm khoảng 4 phần trăm dữ liệu, và mô hình baseline được công bố trước đây chỉ đạt 33.99 F1 trên lớp này.

## Nhóm thực hiện

Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc.

## Cách chạy trên Google Colab

Nén thư mục này thành `vietnamese-sentiment.zip` rồi tải lên Colab, hoặc đặt thư mục vào Google Drive của bạn. Mở file `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb`. Chuyển runtime sang GPU T4 qua menu Runtime, Change runtime type, T4 GPU. Trong Phần 1 của notebook, bỏ comment con đường tải dữ liệu mà bạn muốn dùng, hoặc là tải zip trực tiếp, hoặc là mount Google Drive. Chạy toàn bộ các cell. Toàn bộ quy trình hoàn tất trong khoảng 30 đến 50 phút.

Tất cả kết quả đầu ra được lưu vào thư mục `outputs/`. Mỗi thí nghiệm có một file JSON riêng trong `outputs/metrics/`, bảng tổng hợp ablation trong `outputs/metrics/summary.md`, các ma trận nhầm lẫn trong `outputs/figures/`, báo cáo đã điền số liệu trong `outputs/report_filled.md`, và slide cuối cùng trong `slides/slides_filled.md`.

## Chạy trên máy cục bộ có GPU

Nếu bạn có sẵn GPU CUDA, bạn có thể bỏ qua Colab và gọi trực tiếp script điều phối.

```
pip install -r requirements.txt
python -m scripts.run_all --data-root data/vsfc
```

Cờ `--smoke` chạy một thử nghiệm nhanh trong một epoch với 200 mẫu huấn luyện và 100 mẫu đánh giá. Cờ này chạy được trên CPU.

## Kiểm tra nhanh trên CPU

```
python scripts/smoke_cpu.py
```

Kiểm tra này bao gồm tải dữ liệu, tiền xử lý, tính toán focal loss, tính độ đo và các tiện ích phân tích lỗi. Toàn bộ chạy xong trong khoảng mười giây trên CPU laptop.

## Cấu trúc thư mục

```
README.md
README_vi.md
requirements.txt
data/vsfc/{train,dev,test}/
src/
    __init__.py
    data.py
    preprocess.py
    losses.py
    model.py
    metrics.py
    analysis.py
    train.py
notebooks/
    Vietnamese_Sentiment_PhoBERT.ipynb
scripts/
    run_all.py
    smoke_cpu.py
reports/
    report.md
    report_vi.md
slides/
    slides.md
    slides_vi.md
docs/superpowers/
    specs/2026-05-20-vietnamese-sentiment-design.md
    plans/2026-05-20-vietnamese-sentiment-plan.md
outputs/
```

## Xuất slide

Bộ slide được viết bằng Marp markdown. Sau khi notebook điền các giá trị vào template, bạn có thể chuyển sang định dạng khác bằng Marp.

```
npx -y @marp-team/marp-cli slides/slides_filled.md --pdf
npx -y @marp-team/marp-cli slides/slides_filled.md --pptx
```

Nếu bạn không muốn cài Marp, nội dung slide cũng có thể dán thẳng vào PowerPoint hoặc Google Slides.

## Kết quả dự kiến

PhoBERT base v2 sau khi tinh chỉnh trên bộ dữ liệu này thường đạt khoảng 93 đến 94 macro F1. Baseline Maximum Entropy đã công bố là 87.94. Khi kết hợp focal loss với trọng số lớp, F1 của lớp trung tính sẽ tăng đáng kể so với mức 33.99 của baseline. Các cell cuối của notebook sẽ tự động thay số đo thực tế vào báo cáo và slide.

## Lời cảm ơn

Bộ dữ liệu là Vietnamese Students' Feedback Corpus for Sentiment Analysis của Nguyen và cộng sự, KSE 2018, được cung cấp kèm theo đề bài. PhoBERT là công trình của Nguyen và Nguyen, Findings of EMNLP 2020. Công thức focal loss đến từ Lin và cộng sự, ICCV 2017. Việc tách từ tiếng Việt được thực hiện bằng pyvi của Le và cộng sự, LATA 2008.
