# Phân loại chữ người và chữ máy bằng SIFT, BoVW và Logistic Regression

Project giải bài toán phân loại nhị phân ảnh văn bản:

- Nhãn `0`: chữ viết bởi người (`Human`).
- Nhãn `1`: chữ tạo bởi máy tính (`Computer`).

Khác với CNN học trực tiếp từ pixel, pipeline này sử dụng SIFT để trích xuất đặc trưng, KMeans để xây dựng từ điển hình ảnh và Logistic Regression để phân loại vector đặc trưng.

## Nguyên lý

Mỗi ảnh có số lượng SIFT descriptor khác nhau. Logistic Regression lại cần mọi quan sát có cùng số chiều. Bag of Visual Words giải quyết vấn đề này bằng cách ánh xạ descriptor vào một bộ từ điển gồm `K` visual words và đếm tần suất xuất hiện của từng word.

Với `K=50`, mọi ảnh được biến đổi thành một vector histogram có đúng 50 chiều:

```text
Ảnh → SIFT descriptors → KMeans visual words → histogram BoVW 50 chiều
```

Vector BoVW sau đó được đưa vào Logistic Regression để tính xác suất ảnh thuộc lớp `Computer`.

## Luồng huấn luyện

```text
Ảnh train
    ↓
Resize giữ tỷ lệ + padding trắng 512×512
    ↓
Chuyển grayscale
    ↓
SIFT phát hiện keypoint và tạo descriptor 128 chiều
    ↓
Gộp descriptor của toàn bộ ảnh train
    ↓
KMeans học 50 tâm cụm
    ↓
Mỗi descriptor được gán vào tâm cụm gần nhất
    ↓
Đếm số descriptor thuộc từng cụm
    ↓
Histogram BoVW 50 chiều + chuẩn hóa L1
    ↓
Logistic Regression + Binary Cross-Entropy
    ↓
Adam cập nhật weight
```

KMeans chỉ được fit trên tập train. Tập validation và ảnh predict phải dùng lại đúng KMeans này để ý nghĩa của 50 chiều đặc trưng không thay đổi.

## Tiền xử lý ảnh

Ảnh được resize vào canvas `512×512` nhưng giữ nguyên tỷ lệ ban đầu. Phần còn trống được padding màu trắng. Cách xử lý này tránh kéo giãn ký tự và hạn chế việc SIFT phát hiện đường biên giả trên nền tài liệu.

Ảnh sau đó được chuyển sang grayscale vì SIFT mô tả cấu trúc cục bộ dựa trên gradient cường độ sáng, không yêu cầu ba kênh màu.

## SIFT

SIFT, Scale-Invariant Feature Transform, thực hiện hai nhiệm vụ chính:

1. Phát hiện các keypoint ổn định tại vùng có thay đổi gradient đáng chú ý.
2. Tạo descriptor 128 chiều mô tả hướng và độ lớn gradient xung quanh mỗi keypoint.

SIFT có khả năng chống chịu tương đối với thay đổi tỷ lệ, xoay và độ sáng. Tuy nhiên, mỗi ảnh có thể tạo ra số descriptor khác nhau nên chưa thể đưa trực tiếp vào Logistic Regression.

## KMeans và từ điển visual words

Toàn bộ SIFT descriptor của tập train được gom lại và phân cụm bằng KMeans. Mỗi tâm cụm đại diện cho một mẫu đặc trưng cục bộ và được xem như một visual word.

Với `K=50`:

```text
Descriptor 128 chiều → khoảng cách tới 50 tâm cụm → chọn tâm gần nhất
```

KMeans tối ưu tổng bình phương khoảng cách từ descriptor tới tâm cụm tương ứng. Sau khi fit, 50 tâm cụm tạo thành từ điển hình ảnh dùng chung cho train, validation và predict.

## Bag of Visual Words

BoVW không giữ trực tiếp từng descriptor. Nó đếm số descriptor của ảnh được gán vào mỗi visual word:

```text
[count_word_0, count_word_1, ..., count_word_49]
```

Histogram được chuẩn hóa L1 để tổng các phần tử bằng `1`. Nhờ đó, đặc trưng ít phụ thuộc vào việc một ảnh có nhiều hay ít keypoint:

```text
histogram = histogram / sum(histogram)
```

BoVW tạo đầu vào cố định 50 chiều nhưng làm mất phần lớn thông tin vị trí không gian giữa các keypoint. Đây là giới hạn chính so với CNN.

## Logistic Regression

Mô hình nhận vector `x` gồm 50 đặc trưng, cộng thêm một bias, rồi tính:

```text
logit = W·x + b
probability_computer = sigmoid(logit)
```

Hàm sigmoid đưa logit về khoảng `[0,1]`. Quy tắc phân lớp:

```text
probability >= 0.5 → Computer
probability <  0.5 → Human
```

Loss sử dụng Binary Cross-Entropy. Gradient được tính trung bình trên từng batch và trọng số được cập nhật bằng Adam với `beta1=0.9`, `beta2=0.999`.

## Artifact được lưu

Quá trình train tạo các file chính:

```text
artifacts/logistic/
├── preprocessor.pkl
├── train_features.npz
├── val_features.npz
├── best_model.npz
├── last_model.npz
└── training_log.csv
```

- `preprocessor.pkl`: KMeans đã fit, kích thước ảnh và cấu hình tiền xử lý.
- `train_features.npz`: vector BoVW và nhãn của tập train.
- `val_features.npz`: vector BoVW và nhãn của tập validation.
- `best_model.npz`: trọng số Logistic có validation accuracy tốt nhất.
- `last_model.npz`: trọng số sau epoch cuối cùng.
- `training_log.csv`: loss, accuracy và thông tin từng epoch.

Predict bắt buộc sử dụng đồng thời `preprocessor.pkl` và `best_model.npz`:

```text
Ảnh mới
    ↓
preprocessor.pkl: resize + SIFT + KMeans + BoVW
    ↓
Vector 50 chiều
    ↓
best_model.npz: Logistic Regression
    ↓
Human/Computer
```

## Công nghệ, kỹ thuật và thuật toán sử dụng

- Python và NumPy.
- OpenCV SIFT.
- Scikit-learn KMeans.
- Bag of Visual Words.
- Chuẩn hóa histogram L1.
- Logistic Regression nhị phân viết bằng NumPy.
- Binary Cross-Entropy.
- Mini-batch training.
- Adam optimizer.
- Lưu mảng bằng NPZ và lưu KMeans bằng Pickle.
- Best-model selection theo validation accuracy.

## Train

Chạy từ thư mục này:

```bash
python -m train.main \
  --train-com /path/to/train/data_com \
  --train-per /path/to/train/data_per \
  --val-com /path/to/val/data_com \
  --val-per /path/to/val/data_per \
  --output-dir artifacts/logistic \
  --clusters 50 \
  --epochs 100
```

## Predict

```bash
python -m predict.predict_classify \
  --preprocessor artifacts/logistic/preprocessor.pkl \
  --model artifacts/logistic/best_model.npz \
  --image /path/to/image.jpg
```
