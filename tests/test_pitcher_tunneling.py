import pandas as pd
import pytest

from scripts.rank_tunneling import (
    LSTM,
    STRIKE,
    TOKEN,
    decision_scores,
    eligible_history,
    rank_pitchers,
)


def test_observed_and_model_credit_have_the_pitchers_sign():
    pitches = pd.DataFrame(
        {
            "pitcher": [1] * 4,
            "player_name": ["Pitcher"] * 4,
            "game_pk": [1, 1, 2, 2],
            "swing": [1, 0, 0, 1],
            STRIKE: [0.1, 0.9, 0.2, 0.8],
            LSTM: [0.2, 0.8, 0.2, 0.8],
            TOKEN: [0.3, 0.7, 0.3, 0.7],
            "paths": [0.31, 0.69, 0.31, 0.69],
            "decisions": [0.3, 0.7, 0.3, 0.7],
            "intercept": 0.0,
            "slope": 1.0,
        }
    )
    scores = decision_scores(pitches)
    assert scores.observed_excess.tolist() == pytest.approx([0.8, 0.8, -0.2, -0.2])
    row = rank_pitchers(scores, min_pitches=4, min_games=2).iloc[0]
    assert row.observed_per_100 == pytest.approx(30)
    assert row.chases_per_100 + row.takes_per_100 == pytest.approx(row.observed_per_100)
    assert row.sequence_per_100 == pytest.approx(10)
    assert row.earlier_paths_per_100 == pytest.approx(1)
    assert row.low_95 < row.observed_per_100 < row.high_95
    assert rank_pitchers(scores, min_pitches=5, min_games=2).empty


def test_credit_requires_the_pitchers_own_prior_pitches_in_a_regular_game(tmp_path):
    snapshot = tmp_path / "games.csv"
    pd.DataFrame({"game_pk": [1, 2], "game_type": ["R", "S"]}).to_csv(
        snapshot, index=False
    )
    pitches = pd.DataFrame(
        {
            "game_pk": [1, 1, 1, 1, 1, 1, 2, 2],
            "at_bat_number": [1, 1, 1, 1, 2, 2, 1, 1],
            "pitcher": [9, 9, 8, 9, 8, 8, 9, 9],
            "description": ["ball"] * 5 + ["hit_by_pitch", "ball", "ball"],
            "balls": 1,
            "strikes": 1,
        }
    )
    assert eligible_history(pitches, snapshot).tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
