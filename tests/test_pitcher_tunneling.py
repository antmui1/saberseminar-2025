import pandas as pd
import pytest

from saberseminar.evaluation.pitchers import (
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
            STRIKE: [0.0, 1.0, 0.2, 0.8],
            LSTM: [0.2, 0.8, 0.2, 0.8],
            TOKEN: [0.3, 0.7, 0.3, 0.7],
            "paths": [0.31, 0.69, 0.31, 0.69],
            "decisions": [0.3, 0.7, 0.3, 0.7],
            "intercept": 0.0,
            "slope": 1.0,
        }
    )
    scores = decision_scores(pitches)
    assert scores.observed_excess.tolist() == pytest.approx([0.8, 0.8, -0.12, -0.12])
    row = rank_pitchers(scores, min_pitches=4, min_games=2).iloc[0]
    assert row.favorable_decisions == pytest.approx(2.4)
    assert row.expected_decisions == pytest.approx(1.04)
    assert row.observed_per_100 == pytest.approx(34)
    assert row.chases_per_100 + row.takes_per_100 == pytest.approx(row.observed_per_100)
    assert row.sequence_per_100 == pytest.approx(8)
    assert row.earlier_paths_per_100 == pytest.approx(0.8)
    assert row.low_95 < row.observed_per_100 < row.high_95
    assert rank_pitchers(scores, min_pitches=5, min_games=2).empty


def test_rank_uses_the_two_unadjusted_predictions_and_reverses_strike_sign():
    pitches = pd.DataFrame(
        {
            "pitcher": [1, 1, 2, 2],
            "player_name": ["A", "A", "B", "B"],
            "game_pk": [1, 2, 1, 2],
            "swing": [0, 1, 1, 0],
            STRIKE: [0.5, 0.9, 0.1, 0.8],
            LSTM: [0.2, 0.8, 0.3, 0.7],
            TOKEN: [0.35, 0.60, 0.50, 0.85],
            "paths": 0.5,
            "decisions": 0.5,
            "intercept": 1.5,
            "slope": 0.5,
        }
    )
    scores = decision_scores(pitches)
    assert scores.predicted_gain.iloc[0] == 0
    assert scores.predicted_chase_gain.iloc[0] == pytest.approx(0.075)
    assert scores.predicted_take_gain.iloc[0] == pytest.approx(-0.075)
    ranked = rank_pitchers(scores, 2, 2)
    assert ranked.pitcher.tolist() == [1, 2]
    assert ranked.swing_delta_rank.tolist() == [2, 1]
    assert ranked.swing_delta_pp.tolist() == pytest.approx([-2.5, 17.5])
    assert ranked.chase_rank.tolist() == [2, 1]
    assert ranked.expected_strikes.tolist() == pytest.approx([1.4, 0.9])
    assert ranked.expected_balls.tolist() == pytest.approx([0.6, 1.1])
    assert ranked.predicted_chases_per_100.tolist() == pytest.approx([2.75, 10.5])
    assert ranked.predicted_strike_takes_per_100.tolist() == pytest.approx([5.25, -7.0])
    assert ranked.token_minus_lstm_per_100.tolist() == pytest.approx([8.0, 3.5])
    assert ranked.observed_per_100.iloc[0] < ranked.observed_per_100.iloc[1]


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
