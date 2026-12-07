import numpy as np
import pandas as pd
import pytest

from saberseminar.pitch_features import (
    history_features,
    pitch_trajectories,
    prepare_pitches,
)


def test_trajectory_matches_original_equations(raw_pitches):
    pitches = prepare_pitches(raw_pitches)
    row = pitches.iloc[0]
    positions = np.arange(-10, 50)
    plate_time = (-row.vy0 - np.sqrt(row.vy0**2 - 100 * row.ay)) / row.ay
    t = (-row.vy0 - np.sqrt(row.vy0**2 - 2 * row.ay * positions)) / row.ay
    expected = np.stack(
        (
            row.plate_x
            + row.vx0 * (t - plate_time)
            + 0.5 * row.ax * (t**2 - plate_time**2),
            row.plate_z
            + row.vz0 * (t - plate_time)
            + 0.5 * row.az * (t**2 - plate_time**2),
            row.vy0 + row.ay * t,
        ),
        axis=1,
    )
    np.testing.assert_allclose(
        pitch_trajectories(pitches)[0], expected, rtol=1e-6, atol=1e-6
    )
    pitches.loc[0, "ay"] = 0
    assert np.isfinite(pitch_trajectories(pitches)[0]).all()


def test_history_order_padding_and_plate_appearance_boundary(raw_pitches):
    pitches = prepare_pitches(raw_pitches)
    paths = pitch_trajectories(pitches)
    baseline = np.linspace(0, 1, len(pitches), dtype=np.float32)
    prob, tunnel, summary = history_features(pitches, paths, baseline)
    np.testing.assert_array_equal(prob[[0, 6], :-1], 0)
    np.testing.assert_array_equal(tunnel[[0, 6], :-1], 0)
    assert summary.iloc[[0, 6]].isna().all().all()
    i = 3
    recent = [2, 1, 0]
    np.testing.assert_allclose(prob[i, -7:-1:2], baseline[i] - baseline[recent])
    np.testing.assert_allclose(prob[i, -6:-1:2], pitches.swing.iloc[recent])
    distances = np.linalg.norm(paths[recent, :36, :2] - paths[i, :36, :2], axis=2)
    integrals = ((distances[:, 1:] + distances[:, :-1]) / 2).sum(axis=1)
    np.testing.assert_allclose(tunnel[i, -7:-1:2], integrals)
    np.testing.assert_allclose(summary.tunneling_score.iloc[i], integrals.sum())


def test_labels_and_duplicate_keys(raw_pitches):
    raw = raw_pitches
    pitches = prepare_pitches(raw)
    tip = pitches[pitches.description == "foul_tip"]
    assert tip.swing.eq(1).all() and tip.contact.eq(0).all()
    with pytest.raises(ValueError, match="one row"):
        prepare_pitches(pd.concat([raw, raw.iloc[:1]]))
