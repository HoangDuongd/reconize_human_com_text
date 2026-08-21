# Human vs Computer Text Classification

Project gồm hai baseline độc lập để phân loại ảnh chữ:

- `reconize_human_com_text_with_torch`: CNN PyTorch học trực tiếp từ pixel ảnh.
- `reconize_human_com_logistic2`: SIFT -> Bag of Visual Words -> Logistic Regression viết bằng NumPy.

Quy ước nhãn dùng chung:

- `0`: Human text
- `1`: Computer text

## Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Mỗi project con có README riêng với lệnh train và predict. Dataset không được đưa vào Git; truyền đường dẫn dataset bằng tham số dòng lệnh.

## Khởi tạo Git

```bash
cd reconize_human_com_project
git init
git add .
git commit -m "Initial human-vs-computer text classifiers"
```

