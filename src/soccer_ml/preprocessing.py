from __future__ import annotations

from typing import Tuple

import pandas as pd


def basic_feature_engineering(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Simple feature engineering for shot outcome prediction.

    Uses numeric features:
    - shot_distance
    - shot_angle
    - x
    - y

    Target:
    - is_goal (0/1)
    """
    df = df.copy()

    if "is_goal" not in df.columns:
        raise ValueError("DataFrame must contain 'is_goal' as the target column.")

    feature_cols = []
    for col in ["shot_distance", "shot_angle", "x", "y"]:
        if col in df.columns:
            feature_cols.append(col)

    if not feature_cols:
        raise ValueError("No numeric feature columns found for modeling.")

    X = df[feature_cols]
    y = df["is_goal"].astype(int)

    return X, y
