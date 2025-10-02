## Habit-based Food Predictor

### Mô tả

Ứng dụng dự đoán điểm yêu thích món ăn theo bối cảnh (bữa ăn, thời tiết, nhiệt độ, sức khỏe, ngân sách) và gợi ý món từ dữ liệu lịch sử.

### Cấu trúc

- `main.py`: Điểm chạy chính, load/train model, dự đoán, in gợi ý.
- `data_utils.py`: Load dữ liệu, làm sạch, feature engineering (parse price, one-hot).
- `model_utils.py`: Train/Load/Save model (RandomForest hoặc XGBoost), scaler và đánh giá.
- `recommend.py`: Gợi ý món theo ngữ cảnh từ dữ liệu lịch sử (top-k có trọng số).
- `database.json`: Dữ liệu lịch sử.
- `artifacts/`: Thư mục lưu model, scaler, và danh sách cột.

### Yêu cầu

- Python 3.10+
- Thư viện: `pandas`, `numpy`, `scikit-learn`
- Tuỳ chọn: `xgboost` (nếu muốn dùng XGBoost)

Cài đặt nhanh (pip):

```bash
conda create -n habit_based_food_predictor python=3.10

conda activate habit_based_food_predictor

pip install -r requirements.txt  # nếu có
# hoặc
pip install pandas numpy scikit-learn
# tuỳ chọn XGBoost
pip install xgboost
```

### Chạy chương trình

```bash
python main.py
```

- Lần đầu: nếu chưa có artifacts, chương trình sẽ train và lưu vào `artifacts/`.
- Lần sau: tự động load artifacts và dự đoán ngay.

### Chọn loại model

- Mặc định: dùng XGBoost nếu cài đặt, ngược lại dùng RandomForest.
- Ép chọn model qua biến môi trường `MODEL_TYPE`:

```bash
# XGBoost
MODEL_TYPE=xgb python main.py

# RandomForest
MODEL_TYPE=rf python main.py
```

### Huấn luyện lại (retrain)

- Khi cập nhật `database.json` hoặc muốn tinh chỉnh lại model:

```bash
rm -rf artifacts
# XGBoost
MODEL_TYPE=xgb python main.py

# RandomForest
MODEL_TYPE=rf python main.py
```

### Thay đổi ngữ cảnh dự đoán

- Sửa biến `scenario_data` trong `main.py`:

```python
scenario_data = {
    'meal_type': 'Lunch',
    'weather': 'Rainy',
    'temperature_c': 20,
    'health_status': 'Normal',
    'price_k': 35
}
```

### Gợi ý món ăn

- Gợi ý được in sau phần điểm dự đoán, dựa trên:
  - Lọc theo `meal_type`, `weather`, `health_status`.
  - Gần ngân sách (`price_k`) và nhiệt độ (`temperature_c`) với ngưỡng.
  - Chọn ngẫu nhiên có trọng số trong top-k món có điểm trung bình cao nhất để tránh lặp.

### Ghi chú kỹ thuật

- Đặc trưng sử dụng: one-hot 3 biến phân loại (`meal_type`, `weather`, `health_status`) và 2 biến số (`temperature_c`, `price_k`).
- `price_k` được trích xuất từ `price_range` (lấy trung bình các con số, ví dụ "35k-50k" → 42.5).
- Với RandomForest: chuẩn hoá numeric trên train split, đánh giá trên test split.
- Với XGBoost: không cần scaler; nếu môi trường XGBoost cũ không hỗ trợ early stopping, mô hình vẫn train bình thường và đánh giá thủ công.

### Khắc phục sự cố

- Lỗi thiếu XGBoost: cài `pip install xgboost` hoặc dùng `MODEL_TYPE=rf`.
- Muốn thay đổi mức đa dạng gợi ý: chỉnh tham số `k`, `price_tol`, `temp_tol` trong `recommend.py`.
