import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_pitches():
    events = [
        "ball",
        "called_strike",
        "foul",
        "swinging_strike",
        "hit_into_play",
        "foul_tip",
    ]
    rows = []
    for appearance in range(12):
        for pitch, event in enumerate(events, 1):
            batted = event in {"hit_into_play", "foul"}
            rows.append(
                {
                    "game_pk": 1,
                    "game_date": "2024-06-10",
                    "at_bat_number": appearance,
                    "pitch_number": pitch,
                    "batter": appearance,
                    "balls": 0,
                    "strikes": 0,
                    "pitcher": 1,
                    "player_name": "Pitcher",
                    "pitch_type": "FF",
                    "stand": "L" if appearance % 2 else "R",
                    "description": event,
                    "vx0": 3,
                    "vy0": -132 + pitch,
                    "vz0": -2,
                    "ax": 8,
                    "ay": 28,
                    "az": -21,
                    "plate_x": pitch / 10,
                    "plate_z": 2.5,
                    "sz_top": 3.5,
                    "sz_bot": 1.5,
                    "pfx_x": -0.4,
                    "pfx_z": 1.1,
                    "release_speed": 92,
                    "release_extension": 6,
                    "bat_speed": 70 if batted else np.nan,
                    "launch_speed": 95 if batted else np.nan,
                    "launch_angle": 10 + pitch if batted else np.nan,
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=3)
