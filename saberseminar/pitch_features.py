"""Statcast pitch labels, trajectories and within-appearance features."""

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

PITCH_KEY = ["game_pk", "at_bat_number", "pitch_number"]
MOTION = ["vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z"]
CONTACT_EVENTS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "hit_into_play",
}
SWING_EVENTS = CONTACT_EVENTS | {"foul_bunt", "missed_bunt", "bunt_foul_tip"}
STRIKE_FEATURES = [
    "plate_x",
    "plate_z",
    "pfx_x",
    "pfx_z",
    "sz_top",
    "sz_bot",
    "vx0",
    "vy0",
    "vz0",
]
HISTORY = 15
REFERENCE_BAT_SPEED = 69.48015495800347


def prepare_pitches(raw):
    """Return eligible pitches in game, plate appearance and pitch order."""
    columns = list(
        dict.fromkeys(
            PITCH_KEY
            + MOTION
            + STRIKE_FEATURES
            + [
                "stand",
                "description",
                "player_name",
                "pitcher",
                "pitch_type",
                "game_date",
                "batter",
                "balls",
                "strikes",
                "launch_angle",
                "launch_speed",
                "release_extension",
                "release_speed",
            ]
        )
    )
    pitches = raw[columns].copy()
    # The 2023 history model predates public bat tracking.
    pitches["bat_speed"] = raw.get("bat_speed", np.nan)
    numeric = list(
        dict.fromkeys(
            MOTION
            + STRIKE_FEATURES
            + [
                "launch_angle",
                "launch_speed",
                "bat_speed",
                "release_extension",
                "release_speed",
            ]
        )
    )
    pitches[numeric] = (
        pitches[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)
    )
    pitches = pitches.dropna(subset=PITCH_KEY + MOTION + ["description"])
    discriminant = pitches.vy0**2 - 2 * pitches.ay * 50
    valid = (
        pitches.stand.isin(["R", "L"])
        & (pitches.vy0 < 0)
        & (discriminant >= 0)
        & (pitches.vy0**2 + 20 * pitches.ay >= 0)
    )
    pitches = pitches.loc[valid].sort_values(PITCH_KEY, ignore_index=True)
    if pitches.empty:
        raise ValueError(
            "No pitches with valid tracking and batter stance in the selected dates."
        )
    if pitches.duplicated(PITCH_KEY).any():
        raise ValueError("Expected one row per game, at-bat and pitch number.")
    pitches["plate_speed"] = 0.681818 * np.sqrt(pitches.vy0**2 - 100 * pitches.ay)
    pitches["collision_efficiency"] = (
        (pitches.launch_speed - pitches.plate_speed)
        / (pitches.bat_speed + pitches.plate_speed)
    ).replace([np.inf, -np.inf], np.nan)
    pitches["swing"] = pitches.description.isin(SWING_EVENTS).astype(int)
    pitches["contact"] = pitches.description.isin(["foul", "hit_into_play"]).astype(int)
    return pitches


def pitch_trajectories(pitches):
    """Return [pitch, step, (x, z, y-velocity)] on the original -10 to 49 ft grid."""
    result = np.empty((len(pitches), 60, 3), dtype=np.float32)
    distance = np.arange(-10, 50)
    for start in range(0, len(pitches), 8192):
        batch = pitches.iloc[start : start + 8192]
        vx, vy, vz, ax, ay, az, plate_x, plate_z = (
            batch[MOTION].to_numpy().T[:, :, None]
        )
        # Rationalized flight time also handles zero acceleration.
        plate_time = 100 / (-vy + np.sqrt(vy**2 - 100 * ay))
        time = 2 * distance / (-vy + np.sqrt(vy**2 - 2 * ay * distance))
        dt = time - plate_time
        dt_squared = time**2 - plate_time**2
        out = result[start : start + len(batch)]
        out[:, :, 0] = plate_x + vx * dt + 0.5 * ax * dt_squared
        out[:, :, 1] = plate_z + vz * dt + 0.5 * az * dt_squared
        out[:, :, 2] = vy + ay * time
    return result


def history_features(pitches, trajectories, baseline):
    """Build both 31-feature swing inputs and the three original distance summaries."""
    baseline = np.asarray(baseline, dtype=np.float32)
    swing = pitches.swing.to_numpy()
    prob_inputs = np.zeros((len(pitches), 2 * HISTORY + 1), dtype=np.float32)
    tunnel_inputs = np.zeros_like(prob_inputs)
    prob_inputs[:, -1] = tunnel_inputs[:, -1] = baseline
    summaries = np.full((len(pitches), 3), np.nan)
    for indices in pitches.groupby(PITCH_KEY[:2], sort=False).indices.values():
        for offset, current in enumerate(indices[1:], start=1):
            prior = indices[:offset]
            displacement = trajectories[prior, :36, :2] - trajectories[current, :36, :2]
            distances = np.linalg.norm(displacement, axis=2)
            distance30 = trapezoid(distances[:, :30], axis=1)
            distance36 = trapezoid(distances, axis=1)
            summaries[current] = (
                distance30.mean(),
                (1 / (distance30 + 1e-6)).sum(),
                distance36.sum(),
            )
            recent = prior[-HISTORY:][::-1]
            # Left padding followed by the newest prior pitch first, as in training.
            start = 2 * (HISTORY - len(recent))
            prob_inputs[current, start:-1:2] = baseline[current] - baseline[recent]
            tunnel_inputs[current, start:-1:2] = distance36[-HISTORY:][::-1]
            prob_inputs[current, start + 1 : -1 : 2] = swing[recent]
            tunnel_inputs[current, start + 1 : -1 : 2] = swing[recent]
    scores = pd.DataFrame(
        summaries,
        index=pitches.index,
        columns=[
            "mean_distance_30",
            "inverse_distance_30",
            "tunneling_score",
        ],
    )
    return prob_inputs, tunnel_inputs, scores
