import os
import pandas as pd
import numpy as np


from data_utils import load_raw_dataframe, build_feature_dataframes
from model_utils import (
    try_load_artifacts,
    train_and_evaluate,
    save_artifacts,
    train_xgb,
    HAS_XGB,
)
from recommend import recommend_dish


DATABASE_PATH = 'database.json'
df_raw = load_raw_dataframe(DATABASE_PATH)
Xy_df, y, df_raw_with_price = build_feature_dataframes(df_raw)

print(f"Số lượng mẫu dữ liệu ban đầu: {len(df_raw)}")
# print(df.head())

numerical_features = ['temperature_c', 'price_k']


X = Xy_df

print("\nKích thước tập dữ liệu sau tiền xử lý:")
print(f"Số hàng: {X.shape[0]}, Số cột (features): {X.shape[1]}")

MODEL_TYPE = os.getenv('MODEL_TYPE', 'xgb' if HAS_XGB else 'rf')
loaded_model, loaded_scaler, loaded_columns = try_load_artifacts(MODEL_TYPE)
if loaded_model is not None:
    rfr = loaded_model
    scaler = loaded_scaler
    model_columns = loaded_columns
    rmse = np.nan
else:
    if MODEL_TYPE == 'xgb' and HAS_XGB:
        rfr, scaler, rmse = train_xgb(X, y, numerical_features)
    else:
        rfr, scaler, rmse = train_and_evaluate(X, y, numerical_features)
    model_columns = X.columns
    save_artifacts(rfr, scaler, model_columns, MODEL_TYPE)

print("\n--- Đánh giá Mô hình ---")
if not np.isnan(rmse):
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
else:
    print("Đã tải model từ artifacts, bỏ qua đánh giá.")

# *Lưu ý: Với dữ liệu giả lập nhỏ, RMSE có thể rất cao hoặc rất thấp. Với dữ liệu 2 tháng thực tế, bạn sẽ có kết quả đánh giá ý nghĩa hơn.*

# --- 6. Tạo Đầu vào Dự đoán với tập đặc trưng rút gọn ---
def prepare_prediction_input(dish_data, model_columns, scaler):
    # 1. Tạo DataFrame rỗng với tất cả các cột của tập huấn luyện
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0 # Điền 0 vào tất cả các cột
    
    # 2. Điền giá trị số và chuẩn hóa (giữ tên cột để tránh cảnh báo)
    temp_value = dish_data.get('temperature_c')
    price_value = dish_data.get('price_k') or dish_data.get('price')
    scale_input = {}
    if temp_value is not None:
        scale_input['temperature_c'] = [temp_value]
    if price_value is not None:
        scale_input['price_k'] = [price_value]
    if scale_input:
        df_scale_in = pd.DataFrame(scale_input)
        if scaler is not None:
            scaled = scaler.transform(df_scale_in)
            for idx, key in enumerate(df_scale_in.columns):
                input_df[key] = scaled[0][idx]
        else:
            for key in df_scale_in.columns:
                input_df[key] = df_scale_in.iloc[0][key]
    
    # 3. Điền giá trị One-Hot Encoding cho các biến danh mục (đã rút gọn)
    for col in ['meal_type', 'weather', 'health_status']:
        value = dish_data.get(col)
        if value is None:
            continue
        col_name = f"{col}_{value}"
        if col_name in input_df.columns:
            input_df[col_name] = 1
                 
    return input_df


# Dữ liệu bối cảnh hiện tại (chỉ dùng các feat yêu cầu)
scenario_data = {
    'meal_type': 'Lunch',
    'weather': 'Rainy',
    'temperature_c': 30,
    'health_status': 'Normal',
    'price_k': 50
}

model_columns = list(model_columns) if loaded_model is not None else list(X.columns)
input_for_prediction = prepare_prediction_input(scenario_data, model_columns, scaler)

# Dự đoán
predicted_rating = rfr.predict(input_for_prediction)[0]

print("\n--- Đề xuất Hàng ngày ---")
print(f"Bối cảnh: {scenario_data['weather']} ({scenario_data['temperature_c']}°C), Ngân sách ~{scenario_data['price_k']}k")
print(f"Bữa ăn: {scenario_data['meal_type']}, Tình trạng sức khỏe: {scenario_data['health_status']}")
print(f"Điểm Rating Dự đoán: {predicted_rating:.2f} / 5")

best_dish = recommend_dish(df_raw_with_price, scenario_data)
if best_dish:
    print(f"Gợi ý món: {best_dish}")