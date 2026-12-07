import json
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
from scipy.integrate import trapezoid

from saberseminar.pitch_features import pitch_trajectories, prepare_pitches
from saberseminar.pitch_models import PitchLSTM
from saberseminar.pitch_tokens import (
    BASELINE_VARIANTS,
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
    for variant in BASELINE_VARIANTS:
        padded, padded_mask = data.inputs(rows, variant)
        torch.testing.assert_close(model(single, mask), model(padded, padded_mask)[1:2])


def test_trajectory_only_contains_current_and_earlier_paths(raw_pitches):
    pitches = prepare_pitches(raw_pitches)
    paths = pitch_trajectories(pitches)
    season = encode_pitches(pitches, paths)
    data = TokenBatches([season], "cpu")
    rows = np.array([0, 4, 6])
    tokens, valid = data.inputs(rows, "trajectory_only")
    assert tokens.shape == (3, 5, PATH_WIDTH)
    assert valid.sum(1).tolist() == [1, 5, 1]
    torch.testing.assert_close(tokens[1], data.features[[4, 3, 2, 1, 0], -PATH_WIDTH:])
    torch.testing.assert_close(tokens[2, 0], data.features[6, -PATH_WIDTH:])
    context, _ = data.inputs(rows, "trajectory_context")
    torch.testing.assert_close(context[:, :, 3:-1], tokens)
    torch.testing.assert_close(context[1, 1:, -1], data.swings[[3, 2, 1, 0]])
    assert not context[:, 0, -1].any()
    with_baseline = TokenBatches(
        [encode_pitches(pitches, paths, PitchLSTM(classifier=True))], "cpu"
    )
    torch.testing.assert_close(
        with_baseline.inputs(rows, "trajectory_context")[0], context
    )
    stance_and_count = pitches.iloc[rows]
    np.testing.assert_allclose(
        context[:, 0, :3],
        np.column_stack(
            (
                stance_and_count.stand.eq("L"),
                stance_and_count.balls / 3,
                stance_and_count.strikes / 2,
            )
        ),
    )
    data.swings[4:] = 1 - data.swings[4:]
    torch.testing.assert_close(data.inputs(rows, "trajectory_context")[0], context)
    changed = pitches.assign(swing=1 - pitches.swing, balls=3, strikes=2, stand="L")
    altered_paths = paths.copy()
    altered_paths[5] += 10  # Future pitch for row 4, different appearance for row 6.
    changed_data = TokenBatches([encode_pitches(changed, altered_paths)], "cpu")
    changed_tokens, mask = changed_data.inputs(rows, "trajectory_only")
    torch.testing.assert_close(changed_tokens, tokens)
    torch.testing.assert_close(mask, valid)
    model = PitchTokenAttention("trajectory_only").eval()
    first, first_mask = data.inputs(np.array([6]), "trajectory_only")
    torch.testing.assert_close(model(first, first_mask), model(tokens, valid)[2:3])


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

    args.run_dir, args.output_dir = tmp_path / "pure", tmp_path / "pure_scores"
    args.variants, args.baseline_run = ["trajectory_only", "trajectory_context"], None
    train(args, torch.device("cpu"))
    score(args, torch.device("cpu"))
    assert not (args.run_dir / "swing.pth").exists()
    for name in args.variants:
        assert pd.read_csv(args.output_dir / "swing.csv.gz")[name].between(0, 1).all()


def test_plateau_checks_start_at_requested_epoch(raw_pitches, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr("saberseminar.token_study.PLATEAU_BLOCK", 2)
    raw_pitches.assign(game_date="2023-06-10").to_csv(
        tmp_path / "statcast-2023.csv.gz", index=False
    )
    args = Namespace(
        input_dir=tmp_path,
        run_dir=tmp_path / "plateau",
        validation_year=2023,
        earlier_years=[],
        variants=["trajectory_context"],
        epochs=2,
        updates=None,
        until_marginal=True,
        batch_size=8,
        year=2023,
        output_dir=tmp_path / "scored",
    )
    # The first full window improves. The next window has constant loss.
    margins = iter([0.0, 1.0, 1.0, 1.0])

    def validation_logits(model, data, rows, variant, batch_size):
        return (2 * data.swings[rows].cpu() - 1) * next(margins)

    with monkeypatch.context() as patch:
        patch.setattr("saberseminar.token_study.predict_rows", validation_logits)
        train(args, torch.device("cpu"))
    manifest = json.loads((args.run_dir / "run.json").read_text())
    fit = manifest["models"]["trajectory_context"]
    first = (2 * fit["training_pitches"] + 7) // 8
    assert manifest["stopping_rule"]["start_update"] == first
    assert fit["completed_updates"] == first + 6
    assert fit["selected_update"] == first + 2
    assert fit["final_window_gain"] == 0
    args.run_dir /= "epoch-2"
    boundary = json.loads((args.run_dir / "run.json").read_text())
    assert boundary["models"]["trajectory_context"]["selected_update"] == first
    score(args, torch.device("cpu"))
    assert len(pd.read_csv(args.output_dir / "swing.csv.gz")) == len(raw_pitches)
