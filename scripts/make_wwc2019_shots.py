from pathlib import Path
import math
from typing import Tuple

import numpy as np
import pandas as pd
from statsbombpy import sb


def get_wwc2019_comp_ids() -> Tuple[int, int]:
    """
    Find the competition_id and season_id for the 2019 Women's World Cup.
    """
    comps = sb.competitions()
    mask = (comps["competition_name"] == "Women's World Cup") & (
        comps["season_name"] == "2019"
    )
    row = comps.loc[mask].iloc[0]
    return int(row["competition_id"]), int(row["season_id"])


def compute_distance_angle(location):
    """
    StatsBomb pitch: 120 x 80. Assume goal center at (120, 40).
    location is [x, y]. Returns (distance, angle_degrees).
    """
    if not isinstance(location, (list, tuple)) or len(location) < 2:
        return None, None

    x, y = location
    dx = 120 - x
    dy = 40 - y
    distance = math.sqrt(dx**2 + dy**2)
    angle = math.degrees(math.atan2(abs(dy), dx)) if dx != 0 else 90.0
    return distance, angle


def extract_outcome_value(shot_row: pd.Series, shots_df: pd.DataFrame):
    """
    Try several possible outcome columns and formats and return a string like 'Goal'
    if we can find one, otherwise None.
    """
    # any column whose name contains 'outcome'
    outcome_cols = [c for c in shots_df.columns if "outcome" in c]

    for col in ["shot_outcome_name", "shot_outcome", "outcome_name", "outcome"]:
        if col in shots_df.columns:
            val = shot_row.get(col, None)
            if isinstance(val, dict):
                return val.get("name")
            return val

    # fall back to the first 'outcome' column, if any
    if outcome_cols:
        val = shot_row.get(outcome_cols[0], None)
        if isinstance(val, dict):
            return val.get("name")
        return val

    return None


def collect_shots() -> pd.DataFrame:
    """
    Use statsbombpy.events(..., split=True) and take the 'shots' table directly.
    """
    comp_id, season_id = get_wwc2019_comp_ids()
    matches = sb.matches(competition_id=comp_id, season_id=season_id)

    all_shots = []

    for _, m in matches.iterrows():
        match_id = m["match_id"]

        events_dict = sb.events(match_id=match_id, split=True)

        if "shots" not in events_dict or events_dict["shots"].empty:
            continue

        shots = events_dict["shots"].copy()

        for _, s in shots.iterrows():
            loc = s.get("location", None)
            dist, ang = compute_distance_angle(loc)

            outcome_str = extract_outcome_value(s, shots)
            # Anything containing "Goal" counts as a goal
            is_goal = 1 if isinstance(outcome_str, str) and "Goal" in outcome_str else 0

            row = {
                "match_id": match_id,
                "team": s.get("team_name", None),
                "player": s.get("player_name", None),
                "x": loc[0] if isinstance(loc, (list, tuple)) else None,
                "y": loc[1] if isinstance(loc, (list, tuple)) else None,
                "shot_distance": dist,
                "shot_angle": ang,
                "body_part": s.get("shot_body_part_name", None),
                "technique": s.get("shot_technique_name", None),
                "is_goal": is_goal,
            }

            all_shots.append(row)

    df = pd.DataFrame(all_shots)
    return df


def main():
    project_root = Path(__file__).resolve().parents[1]
    out_dir = project_root / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting 2019 Women's World Cup shots from StatsBomb open data...")
    df = collect_shots()
    print("Value counts for is_goal BEFORE saving:")
    print(df["is_goal"].value_counts())
    out_path = out_dir / "shots.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} shots to {out_path}")


if __name__ == "__main__":
    main()
