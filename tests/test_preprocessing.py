import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.append(str(SRC_PATH))

from soccer_ml.preprocessing import basic_feature_engineering


def test_basic_feature_engineering_shapes():
    df = pd.DataFrame(
        {
            "x": [80.0, 90.0, 95.0],
            "y": [40.0, 60.0, 50.0],
            "shot_distance": [15.0, 10.0, 8.0],
            "shot_angle": [30.0, 20.0, 10.0],
            "is_goal": [0, 1, 0],
        }
    )

    X, y = basic_feature_engineering(df)

    assert len(X) == len(y) == 3
    assert all(col in X.columns for col in ["shot_distance", "shot_angle", "x", "y"])
    assert set(y.unique()).issubset({0, 1})
