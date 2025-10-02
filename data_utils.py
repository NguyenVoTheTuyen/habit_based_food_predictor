import json
import re
from typing import Tuple

import numpy as np
import pandas as pd


def load_raw_dataframe(database_path: str) -> pd.DataFrame:
    with open(database_path, 'r') as f:
        data = json.load(f)
    return pd.DataFrame(data)


def extract_price_k(price_text: object) -> float:
    if not isinstance(price_text, str):
        return np.nan
    numbers = re.findall(r"(\d+)", price_text)
    if not numbers:
        return np.nan
    values = [float(n) for n in numbers]
    return float(sum(values)) / float(len(values))


def build_feature_dataframes(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    df = df_raw.copy()
    df['price_k'] = df['price_range'].apply(extract_price_k)

    required_columns = ['temperature_c', 'price_k', 'meal_type', 'weather', 'health_status', 'personal_rating']
    df = df.dropna(subset=required_columns)

    y = df['personal_rating']

    categorical_features = ['meal_type', 'weather', 'health_status']
    df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)

    allowed_prefixes = ['meal_type_', 'weather_', 'health_status_']
    allowed_columns = [
        col for col in df_encoded.columns
        if col in ['temperature_c', 'price_k', 'personal_rating']
        or any(col.startswith(p) for p in allowed_prefixes)
    ]
    df_final = df_encoded[allowed_columns]

    return df_final.drop(columns=['personal_rating']), y, df_raw.assign(price_k=df_raw['price_range'].apply(extract_price_k))


