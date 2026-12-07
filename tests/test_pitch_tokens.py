import json
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
from scipy.integrate import trapezoid

from saberseminar.pitch_features import pitch_trajectories, prepare_pitches
from saberseminar.pitch_models import PitchLSTM
from saberseminar.pitch_tokens import (
    CONTEXT_WIDTH,
    PATH_WIDTH,
    VARIANTS,
    PitchTokenAttention,
    TokenBatches,
    encode_pitches,
)
from saberseminar.token_study import score, train


def test_complete_prefix_and_feature_ablation(raw_pitches):
    raw = raw_pitches.sort_values(["at_bat_number", "pitch_number"]).iloc[:21].copy()
    raw["at_bat_number"] = [1] * 19 + [2, 2]
    raw["pitch_number"] = list(range(1, 20)) + [1, 2]
    pitches = prepare_pitches(raw)
    paths = pitch_trajectories(pitches)
    baseline = PitchLSTM(classifier=True)
    season = encode_pitches(pitches, paths, baseline)
    data = TokenBatches([season], "cpu")
    rows = np.array([18, 19, 20])
    distance, valid = data.inputs(rows, "distance")
    assert valid.sum(dim=1).tolist() == [19, 1, 2]
    assert distance[0, 18, -4] == pitches.swing.iloc[0]
    area = trapezoid(np.linalg.norm(paths[18, :36, :2] - paths[0, :36, :2], axis=1))
    np.testing.assert_allclose(distance[0, 18, -1], np.log1p(area) / 4)

    decisions, _ = data.inputs(rows, "decisions")
    trajectories, _ = data.inputs(rows, "paths")
    torch.testing.assert_close(decisions[:, 0], distance[:, 0])
    torch.testing.assert_close(trajectories[:, :, :-1], distance[:, :, :-1])
    assert not trajectories[:, :, -1].any()
    assert not decisions[:, 1:, CONTEXT_WIDTH : CONTEXT_WIDTH + PATH_WIDTH].any()
    # Change this target and every later pitch, then reconstruct its prefix.
    data.swings[18:] = 1 - data.swings[18:]
    data.features[19:] += 100
    changed, _ = data.inputs(rows[:1], "distance")
    torch.testing.assert_close(distance[:1], changed)
    single, mask = data.inputs(np.array([19]), "distance")
    model = PitchTokenAttention().eval()
    for variant in VARIANTS:
        padded, padded_mask = data.inputs(rows, variant)
        torch.testing.assert_close(model(single, mask), model(padded, padded_mask)[1:2])


def test_train_and_reload_token_models(raw_pitches, tmp_path):
    torch.set_num_threads(1)
    for year in [2021, 2023, 2025]:
        raw_pitches.assign(game_date=f"{year}-06-10", game_pk=year).to_csv(
            tmp_path / f"statcast-{year}.csv.gz", index=False
        )
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    torch.save(PitchLSTM(classifier=True).state_dict(), baseline / "swing.pth")
    (baseline / "run.json").write_text("{}")
    args = Namespace(
        baseline_run=baseline,
        input_dir=tmp_path,
        run_dir=tmp_path / "run",
        validation_year=2023,
        earlier_years=[2021],
        variants=VARIANTS,
        updates=2,
        batch_size=8,
        year=2025,
        output_dir=tmp_path / "scored",
    )
    train(args, torch.device("cpu"))
    score(args, torch.device("cpu"))
    manifest = json.loads((args.run_dir / "run.json").read_text())
    fits = manifest["models"]
    assert set(fits) == set(VARIANTS)
    assert fits["distance"]["training_pitches"] + manifest[
        "validation_pitches"
    ] == 2 * len(raw_pitches)
    scored = pd.read_csv(args.output_dir / "swing.csv.gz")
    assert len(scored) == len(raw_pitches)
    assert all(scored[name].between(0, 1).all() for name in fits)
