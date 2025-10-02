from typing import Optional

import numpy as np
import pandas as pd
from numpy.random import choice


def recommend_dish(df_raw: pd.DataFrame, context: dict) -> Optional[str]:
    try:
        rec_df = df_raw.dropna(subset=['temperature_c', 'price_k', 'meal_type', 'weather', 'health_status', 'dish_name', 'personal_rating'])
        rec_df = rec_df[
            (rec_df['meal_type'] == context['meal_type']) &
            (rec_df['weather'] == context['weather']) &
            (rec_df['health_status'] == context['health_status'])
        ]
        if rec_df.empty:
            rec_df = df_raw.dropna(subset=['temperature_c', 'price_k', 'meal_type', 'dish_name', 'personal_rating'])
            rec_df = rec_df[rec_df['meal_type'] == context['meal_type']]

        price_tol = 10.0
        temp_tol = 3.0
        rec_df = rec_df[(rec_df['price_k'].astype(float) - float(context['price_k'])).abs() <= price_tol]
        rec_df = rec_df[(rec_df['temperature_c'].astype(float) - float(context['temperature_c'])).abs() <= temp_tol]

        # Lấy top-k và chọn ngẫu nhiên có trọng số theo điểm trung bình để đa dạng hoá
        k = 5
        if rec_df.empty:
            pool = (
                df_raw[df_raw['meal_type'] == context['meal_type']]
                .groupby('dish_name')['personal_rating']
                .mean()
                .sort_values(ascending=False)
                .head(k)
            )
        else:
            pool = (
                rec_df.groupby('dish_name')['personal_rating']
                .mean()
                .sort_values(ascending=False)
                .head(k)
            )
        if len(pool) > 0:
            scores = pool.values.astype(float)
            probs = scores / scores.sum() if scores.sum() > 0 else np.ones_like(scores) / len(scores)
            idx = choice(len(pool), p=probs)
            return pool.index[idx]
    except Exception:
        return None
    return None


