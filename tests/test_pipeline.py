import json

import numpy as np
import pandas as pd
import pytest
import torch

from saberseminar.pipeline import score, train


def test_train_reload_score_and_grouped_results(tmp_path, raw_pitches):
    torch.set_num_threads(1)
    raw = raw_pitches
    current = tmp_path / "pitches.csv"
    historical = tmp_path / "history.csv"
    raw.to_csv(current, index=False)
    raw.drop(columns=["bat_speed"]).to_csv(historical, index=False)
    run, output = tmp_path / "run", tmp_path / "result"
    train(run, current, None, historical, None, 1, torch.device("cpu"))
    assert len(list(run.glob("*.pth"))) == 8
    assert len(pd.read_csv(run / "validation.csv")) == 8
    assert json.loads((run / "run.json").read_text())["history_training"][
        "eligible_rows"
    ] == len(raw)
    raw.loc[raw.index[0], "sz_bot"] = np.nan
    raw.to_csv(current, index=False)
    score(run, output, current, None, torch.device("cpu"))

    result = pd.read_csv(output / "scored_pitches.csv")
    assert len(result) == len(raw)
    assert result.predicted_ball_strike.isna().sum() == 1
    for column in [
        "predicted_swing_prob",
        "predicted_swing_prob_mlp",
        "predicted_swing_prob_tunnel",
        "predicted_contact_prob",
    ]:
        assert result[column].between(0, 1).all()
    for column in [
        "predicted_swing_prob_hierarchical",
        "predicted_swing_prob_trajectory_difference",
    ]:
        assert result[column].isna().equals(result.pitch_number.eq(1))
        assert result[column].dropna().between(0, 1).all()
    np.testing.assert_allclose(
        result.swstr_diff,
        (result.predicted_swing_prob_tunnel - result.predicted_swing_prob)
        * (1 - result.predicted_contact_prob),
        atol=1e-7,
    )
    assert pd.read_csv(output / "grouped.csv").pitch_count.sum() == len(raw)
    with pytest.raises(FileExistsError):
        score(run, output, current, None, torch.device("cpu"))
