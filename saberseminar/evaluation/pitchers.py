"""Rank pitchers by the change in predicted chases and takes from LSTM to token model."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from saberseminar.pipeline import load_pitches, new_directory
from saberseminar.pitch_features import PITCH_KEY, SWING_EVENTS, pitch_trajectories
from saberseminar.pitch_models import PitchLSTM
from saberseminar.study import pitch_inputs
from saberseminar.training import predict

TOKEN = "trajectory_context_2021-2023_plateau"
LSTM = "predicted_swing_prob"
STRIKE = "predicted_ball_strike"
COUNT = ["balls", "strikes"]
DECISIONS = SWING_EVENTS | {"ball", "blocked_ball", "called_strike"}


def eligible_history(pitches, snapshot):
    """Use only sequences for which the current pitcher threw every eligible pitch."""
    games = pd.read_csv(snapshot, usecols=["game_pk", "game_type"]).drop_duplicates()
    game_type = games.set_index("game_pk", verify_integrity=True).game_type
    types = pitches.game_pk.map(game_type)
    if types.isna().any():
        raise ValueError("Missing game type for a scored game.")
    groups = [pitches[key] for key in PITCH_KEY[:2]]
    pitchers = pitches.pitcher.groupby(groups, sort=False)
    same_pitcher = pitches.pitcher.eq(pitchers.transform("first"))
    return (
        types.eq("R")
        & pitchers.cumcount().gt(0)
        & same_pitcher.groupby(groups, sort=False).cummin()
        & pitches.description.isin(DECISIONS)
        & pitches.balls.isin(range(4))
        & pitches.strikes.isin(range(3))
    )


def pitch_logit(probability):
    return logit(np.clip(probability.to_numpy(dtype=float), 1e-6, 1 - 1e-6))


def fit_count_baseline(snapshot, run_dir, manifest, device):
    """Calibrate the frozen swing LSTM on its 2024 validation pitches."""
    pitches, source = load_pitches(snapshot, None, "release_extension")
    if source != manifest["pitch_training"]:
        raise ValueError("Calibration requires the original swing training snapshot.")
    _, validation = train_test_split(
        pitches.index, test_size=0.20, random_state=manifest["pitch_seed"]
    )
    eligible = eligible_history(pitches, snapshot)
    sample = pitches.loc[eligible & pitches.index.isin(validation)].copy()
    model = PitchLSTM(classifier=True)
    model.load_state_dict(
        torch.load(run_dir / "swing.pth", map_location="cpu", weights_only=True)
    )
    dataset = TensorDataset(*pitch_inputs(sample, pitch_trajectories(sample)))
    sample[LSTM] = predict(
        model.to(device), DataLoader(dataset, batch_size=512), "classification"
    )
    fits = []
    for (balls, strikes), group in sample.groupby(COUNT):
        adjustment = LogisticRegression(C=1.0).fit(
            pitch_logit(group[LSTM])[:, None], group.swing
        )
        fits.append(
            (
                balls,
                strikes,
                len(group),
                adjustment.intercept_[0],
                adjustment.coef_[0, 0],
            )
        )
    return pd.DataFrame(fits, columns=[*COUNT, "pitches", "intercept", "slope"])


def decision_scores(pitches):
    """Weight chases by P(ball if taken) and strike takes by P(strike if taken)."""
    strike = pitches[STRIKE]
    ball = 1 - strike
    baseline = expit(pitches.intercept + pitches.slope * pitch_logit(pitches[LSTM]))
    direction = ball - strike
    observed_delta = pitches.swing - baseline
    swing_delta = pitches[TOKEN] - pitches[LSTM]
    return pitches.assign(
        baseline=baseline,
        favorable=ball * pitches.swing + strike * (1 - pitches.swing),
        expected=ball * baseline + strike * (1 - baseline),
        swing_delta=swing_delta,
        predicted_gain=direction * swing_delta,
        predicted_chase_gain=ball * swing_delta,
        predicted_take_gain=-strike * swing_delta,
        observed_excess=direction * observed_delta,
        sequence_excess=direction * (pitches[TOKEN] - baseline),
        path_excess=direction * (pitches.paths - pitches.decisions),
        chase_excess=ball * observed_delta,
        take_excess=-strike * observed_delta,
    )


def rank_pitchers(scores, min_pitches, min_games):
    totals = scores.groupby("pitcher").agg(
        player_name=("player_name", "first"),
        pitches=("swing", "size"),
        games=("game_pk", "nunique"),
        lstm_swing_probability=(LSTM, "mean"),
        token_swing_probability=(TOKEN, "mean"),
        swing_delta_pp=("swing_delta", "mean"),
        token_minus_lstm_per_100=("predicted_gain", "mean"),
        predicted_chases_per_100=("predicted_chase_gain", "mean"),
        predicted_strike_takes_per_100=("predicted_take_gain", "mean"),
        expected_strikes=(STRIKE, "sum"),
        favorable_decisions=("favorable", "sum"),
        expected_decisions=("expected", "sum"),
        observed_per_100=("observed_excess", "mean"),
        sequence_per_100=("sequence_excess", "mean"),
        earlier_paths_per_100=("path_excess", "mean"),
        chases_per_100=("chase_excess", "mean"),
        takes_per_100=("take_excess", "mean"),
    )
    by_game = scores.groupby(["pitcher", "game_pk"]).observed_excess.agg(
        ["sum", "size"]
    )
    mean = by_game.index.get_level_values("pitcher").map(totals.observed_per_100)
    squared = (by_game["sum"] - by_game["size"] * mean) ** 2
    games = totals.games.where(totals.games.gt(1))
    se = (
        np.sqrt(squared.groupby(level="pitcher").sum() * games / (games - 1))
        / totals.pitches
    )
    margin = t.ppf(0.975, games - 1) * se
    totals["low_95"] = totals.observed_per_100 - margin
    totals["high_95"] = totals.observed_per_100 + margin
    totals["expected_balls"] = totals.pitches - totals.expected_strikes
    totals = totals.loc[
        totals.pitches.ge(min_pitches) & totals.games.ge(min_games)
    ].copy()
    cols = [
        "swing_delta_pp",
        "token_minus_lstm_per_100",
        "predicted_chases_per_100",
        "predicted_strike_takes_per_100",
        "observed_per_100",
        "sequence_per_100",
        "earlier_paths_per_100",
        "chases_per_100",
        "takes_per_100",
        "low_95",
        "high_95",
    ]
    totals[cols] *= 100
    totals["chase_rank"] = totals.predicted_chases_per_100.rank(
        method="min", ascending=False
    ).astype(int)
    totals["swing_delta_rank"] = totals.swing_delta_pp.rank(
        method="min", ascending=False
    ).astype(int)
    return totals.sort_values(
        ["token_minus_lstm_per_100", "pitcher"], ascending=[False, True]
    ).reset_index()


def score_season(year, results_dir, snapshot, fits, manifest):
    study = (results_dir if year == 2025 else results_dir / str(year)) / "full-study"
    tokens_dir = results_dir / "trajectory-plateau"
    scoring = json.loads((study / "scoring.json").read_text())
    if scoring["training_manifest"] != manifest:
        raise ValueError(
            f"The {year} baseline scores require the same LSTM run as calibration."
        )
    baseline_source = scoring["input"]
    sequence_source = json.loads((tokens_dir / "receipt.json").read_text())["sources"][
        str(year)
    ]
    if baseline_source != sequence_source or baseline_source["csv"] != snapshot.name:
        raise ValueError(
            f"The two scoring runs require matching Statcast snapshots for {year}."
        )
    cols = [
        *PITCH_KEY,
        *COUNT,
        "pitcher",
        "player_name",
        "description",
        "swing",
        LSTM,
        STRIKE,
    ]
    pitches = (
        pd.read_csv(study / "scored_pitches.csv", usecols=cols)
        .set_index(PITCH_KEY, verify_integrity=True)
        .sort_index()
    )
    tokens = pd.read_csv(
        tokens_dir / f"scored-{year}.csv.gz",
        usecols=[*PITCH_KEY, *COUNT, "swing", "prior_pitches", TOKEN],
    )
    tokens = tokens.set_index(PITCH_KEY, verify_integrity=True).sort_index()
    if not pitches[[*COUNT, "swing"]].equals(tokens[[*COUNT, "swing"]]):
        raise ValueError(f"Mismatched pitch keys, counts, or swing labels in {year}.")
    history = pitches.groupby(level=PITCH_KEY[:2]).cumcount()
    if not history.equals(tokens.prior_pitches):
        raise ValueError(f"Mismatched pitch histories in {year}.")
    pitches[TOKEN] = tokens[TOKEN]
    path_scores = (
        pd.read_csv(
            study.parent / "tokens-2021-2023/swing.csv.gz",
            usecols=[*PITCH_KEY, "swing", "prior_pitches", "paths", "decisions"],
        )
        .set_index(PITCH_KEY, verify_integrity=True)
        .sort_index()
    )
    if not path_scores[["swing", "prior_pitches"]].equals(
        tokens[["swing", "prior_pitches"]]
    ):
        raise ValueError(
            f"Mismatched pitch keys, labels, or histories in the path comparison for {year}."
        )
    pitches[["paths", "decisions"]] = path_scores[["paths", "decisions"]]
    pitches = pitches.reset_index()
    sample = pitches.loc[eligible_history(pitches, snapshot)].copy()
    missing_strike = int(sample[STRIKE].isna().sum())
    sample = sample.dropna(subset=[STRIKE]).merge(
        fits, on=COUNT, how="left", validate="many_to_one"
    )
    if sample.empty or sample.slope.isna().any() or not sample.swing.isin([0, 1]).all():
        raise ValueError(f"Invalid decision or missing count calibration in {year}.")
    if not all(
        sample[c].between(0, 1).all()
        for c in [LSTM, STRIKE, TOKEN, "paths", "decisions"]
    ):
        raise ValueError(f"Invalid model probabilities in {year}.")
    scores = decision_scores(sample)
    diagnostics = {
        "year": year,
        "scored_pitches": len(pitches),
        "eligible_pitches": len(scores),
        "missing_strike_probability": missing_strike,
        "observed_swing_rate": scores.swing.mean(),
        "adjusted_swing_rate": scores.baseline.mean(),
        "token_swing_rate": scores[TOKEN].mean(),
        "raw_lstm_log_loss": log_loss(scores.swing, scores[LSTM]),
        "adjusted_lstm_log_loss": log_loss(scores.swing, scores.baseline),
        "token_log_loss": log_loss(scores.swing, scores[TOKEN]),
        "league_swing_delta_pp": 100 * scores.swing_delta.mean(),
        "league_token_minus_lstm_per_100": 100 * scores.predicted_gain.mean(),
        "league_observed_per_100": 100 * scores.observed_excess.mean(),
        "league_sequence_per_100": 100 * scores.sequence_excess.mean(),
    }
    return scores, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("runs/statcast-inputs"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/full-study"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-pitches", type=int, default=500)
    parser.add_argument("--min-games", type=int, default=10)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.min_pitches < 1 or args.min_games < 2:
        parser.error("Use at least one pitch and two games.")
    with new_directory(args.output_dir) as output:
        manifest = json.loads((args.run_dir / "run.json").read_text())
        fits = fit_count_baseline(
            args.input_dir / "statcast-2024.csv.gz", args.run_dir, manifest, args.device
        )
        fits.to_csv(output / "baseline-by-count.csv", index=False)
        leaders, diagnostics = [], []
        for year in (2025, 2026):
            scores, values = score_season(
                year,
                args.results_dir,
                args.input_dir / f"statcast-{year}.csv.gz",
                fits,
                manifest,
            )
            table = rank_pitchers(scores, args.min_pitches, args.min_games)
            table.insert(0, "rank", range(1, len(table) + 1))
            table.insert(0, "year", year)
            leaders.append(table)
            diagnostics.append(
                {
                    **values,
                    "min_pitches": args.min_pitches,
                    "min_games": args.min_games,
                    "qualified_pitchers": len(table),
                }
            )
        pd.concat(leaders).to_csv(
            output / "leaderboard.csv", index=False, float_format="%.6f"
        )
        pd.DataFrame(diagnostics).to_csv(output / "validation.csv", index=False)


if __name__ == "__main__":
    main()
