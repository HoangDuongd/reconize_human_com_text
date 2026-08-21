# Phân loại chữ người và chữ máy bằng CNN PyTorch

Project giải bài toán phân loại nhị phân ảnh văn bản:

- Nhãn `0`: chữ viết bởi người (`Human`).
- Nhãn `1`: chữ tạo bởi máy tính (`Computer`).

Mô hình nhận trực tiếp ảnh RGB và tự học đặc trưng trong quá trình huấn luyện. Không cần thiết kế thủ công các đặc trưng về nét chữ, hình dạng hoặc texture.

## Nguyên lý

CNN sử dụng các kernel tích chập để quét qua ảnh. Ở các tầng đầu, kernel thường học những đặc trưng đơn giản như cạnh, đường thẳng và nét cong. Các tầng sâu hơn kết hợp chúng thành đặc trưng phức tạp như độ dày nét, khoảng cách ký tự, cấu trúc chữ và texture của vùng văn bản.

Quá trình huấn luyện điều chỉnh toàn bộ kernel và trọng số phân loại bằng lan truyền ngược:

```text
Ảnh → CNN → logits → CrossEntropyLoss → backpropagation → Adam cập nhật trọng số
```

Đây là phương pháp học end-to-end: đầu vào là pixel ảnh và đầu ra là lớp `Human` hoặc `Computer`.

## Luồng xử lý dữ liệu

```text
Đường dẫn ảnh
    ↓
OpenCV đọc ảnh theo định dạng BGR
    ↓
Resize giữ nguyên tỷ lệ
    ↓
Padding nền trắng thành 64×64
    ↓
Chuyển BGR → RGB
    ↓
Chuyển sang tensor float32 và chuẩn hóa pixel về [0, 1]
    ↓
Tensor có shape (C=3, H=64, W=64)
    ↓
DataLoader ghép thành batch (N, 3, 64, 64)
```

Resize giữ tỷ lệ giúp hình dạng ký tự không bị kéo giãn. Padding trắng phù hợp với nền tài liệu và giúp tất cả ảnh có cùng kích thước để đưa vào batch.

## Kiến trúc mạng

Mạng gồm ba block tích chập và một đầu phân loại:

```text
Input (N, 3, 64, 64)
    ↓
Conv2d 3 → 32 + BatchNorm + ReLU + MaxPool
    ↓
Conv2d 32 → 64 + BatchNorm + ReLU + MaxPool
    ↓
Conv2d 64 → 128 + BatchNorm + ReLU + MaxPool
    ↓
Adaptive Average Pooling (1, 1)
    ↓
Flatten: 128 đặc trưng
    ↓
Linear 128 → 64 + ReLU + Dropout(0.3)
    ↓
Linear 64 → 2 logits
```

Vai trò của các thành phần:

- `Conv2d`: học các bộ lọc trích xuất đặc trưng từ ảnh.
- `BatchNorm2d`: ổn định phân phối activation, giúp quá trình tối ưu ổn định hơn.
- `ReLU`: bổ sung tính phi tuyến để mạng học quan hệ phức tạp.
- `MaxPool2d`: giảm kích thước không gian và giữ activation nổi bật.
- `AdaptiveAvgPool2d`: biến feature map thành vector có kích thước cố định.
- `Dropout`: ngẫu nhiên tắt một phần neuron khi train để hạn chế overfitting.
- `Linear`: kết hợp đặc trưng và tạo hai điểm số lớp.

Hai giá trị đầu ra là logits, không phải xác suất. Vì vậy `forward()` không đặt `Softmax` ở cuối mạng.

## Loss và thuật toán tối ưu

Model sử dụng `CrossEntropyLoss`. Hàm loss nhận trực tiếp hai logits và nhãn nguyên `0` hoặc `1`. Bên trong, PyTorch kết hợp `LogSoftmax` với `Negative Log-Likelihood Loss`, nên không cần gọi `Softmax` trước khi tính loss.

Optimizer là Adam. Adam duy trì trung bình động của gradient và bình phương gradient để điều chỉnh tốc độ cập nhật riêng cho từng tham số:

```text
zero_grad → forward → loss → backward → optimizer.step
```

Mỗi epoch, model được đánh giá trên tập validation. Checkpoint có validation accuracy cao nhất được ghi vào `best.pth`; các checkpoint theo epoch được lưu riêng để có thể phân tích hoặc khôi phục quá trình huấn luyện.

## Logic dự đoán

Khi predict, model được chuyển sang chế độ `eval()` để tắt Dropout và dùng running statistics của BatchNorm. Hai logits được chuyển thành xác suất bằng `Softmax`. Lớp có xác suất lớn nhất là kết quả dự đoán:

```text
Ảnh → tiền xử lý → CNN → 2 logits → Softmax → Argmax → Human/Computer
```

## Công nghệ và kỹ thuật sử dụng

- Python.
- PyTorch và Torchvision.
- OpenCV để đọc, resize và padding ảnh.
- NumPy để xử lý mảng ảnh.
- CNN và học end-to-end.
- Mini-batch training với `DataLoader`.
- Cross-entropy cho phân loại hai lớp.
- Adam optimizer.
- Batch Normalization, Dropout và Global Average Pooling.
- Tự động chọn CPU hoặc CUDA GPU.
- Best-checkpoint theo validation accuracy.

## Train

Chạy từ thư mục này:

```bash
python -m train.main \
  --train-com /path/to/train/data_com \
  --train-per /path/to/train/data_per \
  --val-com /path/to/val/data_com \
  --val-per /path/to/val/data_per \
  --output-dir artifacts/torch \
  --epochs 100 \
  --device auto
```

Checkpoint tốt nhất được lưu tại `artifacts/torch/best.pth`; checkpoint từng epoch nằm trong `artifacts/torch/checkpoints`.

## Predict

```bash
python -m predict.predict_classify \
  --weight artifacts/torch/best.pth \
  --image /path/to/image.jpg
```
