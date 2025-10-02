import os
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False


MODEL_DIR = "artifacts"

def _paths(model_name: str):
    model_path = os.path.join(MODEL_DIR, f"{model_name}_model.joblib")
    scaler_path = os.path.join(MODEL_DIR, f"{model_name}_scaler.joblib")
    columns_path = os.path.join(MODEL_DIR, f"{model_name}_columns.joblib")
    return model_path, scaler_path, columns_path


def ensure_dirs() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)


def try_load_artifacts(model_name: str):
    model_path, scaler_path, columns_path = _paths(model_name)
    if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(columns_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        columns = joblib.load(columns_path)
        return model, scaler, columns
    return None, None, None


def fit_scaler_and_scale_train_only(
    X_train: pd.DataFrame, X_test: pd.DataFrame, numeric_cols: list[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train_scaled[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test_scaled[numeric_cols])
    return X_train_scaled, X_test_scaled, scaler


def train_and_evaluate(
    X: pd.DataFrame, y: pd.Series, numeric_cols: list[str]
) -> Tuple[RandomForestRegressor, StandardScaler, float]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train_scaled, X_test_scaled, scaler = fit_scaler_and_scale_train_only(
        X_train, X_test, numeric_cols
    )
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        oob_score=False,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    return model, scaler, rmse


def save_artifacts(model, scaler: Optional[StandardScaler], columns, model_name: str) -> None:
    ensure_dirs()
    model_path, scaler_path, columns_path = _paths(model_name)
    joblib.dump(model, model_path)
    if scaler is not None:
        joblib.dump(scaler, scaler_path)
    joblib.dump(columns, columns_path)


def train_xgb(
    X: pd.DataFrame, y: pd.Series, numeric_cols: list[str]
) -> Tuple[object, Optional[StandardScaler], float]:
    if not HAS_XGB:
        raise RuntimeError("XGBoost not installed")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # XGBoost không cần scaler, nhưng có thể giữ nếu muốn đồng nhất
    scaler = None
    model = XGBRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    # Fit tối giản để tương thích nhiều phiên bản xgboost
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    rmse = float(np.sqrt(mean_squared_error(y_valid, preds)))
    return model, scaler, rmse


