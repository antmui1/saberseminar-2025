"""Evaluate a scored season using the same pitches for all five swing models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

from saberseminar.pitch_features import CONTACT_EVENTS, PITCH_KEY

SWING_MODELS = {
    "Single-pitch LSTM": "predicted_swing_prob",
    "Hierarchical LSTM": "predicted_swing_prob_hierarchical",
    "Trajectory-difference MLP": "predicted_swing_prob_trajectory_difference",
    "Swing-history MLP": "predicted_swing_prob_mlp",
    "Tunneling MLP": "predicted_swing_prob_tunnel",
}


def classification_metrics(observed, scores):
    observed = np.asarray(observed)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isin(observed, [0, 1]).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Expected binary outcomes and finite probabilities in [0, 1].")
    threshold = 0.5
    tn, fp, fn, tp = confusion_matrix(
        observed, scores > threshold, labels=[0, 1]
    ).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return {
        "n": len(observed),
        "observed_rate": observed.mean(),
        "mean_prediction": scores.mean(),
        "log_loss": log_loss(observed, scores, labels=[0, 1]),
        "brier": brier_score_loss(observed, scores),
        "roc_auc": roc_auc_score(observed, scores)
        if observed.min() != observed.max()
        else np.nan,
        "average_precision": average_precision_score(observed, scores)
        if tp + fn
        else np.nan,
        "threshold": threshold,
        "accuracy": (tp + tn) / len(observed),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate(scored_csv, output):
    pitches = pd.read_csv(scored_csv, low_memory=False)
    if pitches.duplicated(PITCH_KEY).any():
        raise ValueError("Expected one result per pitch.")
    common = pitches.dropna(subset=list(SWING_MODELS.values()))
    observed = common.swing.to_numpy()
    games, game_index = np.unique(common.game_pk, return_inverse=True)
    game_counts = np.bincount(game_index)
    rng = np.random.default_rng(42)
    # Resample games jointly so each model comparison uses the same pitch clusters.
    draws = rng.integers(0, len(games), size=(1000, len(games)), dtype=np.int32)
    denominator = game_counts[draws].sum(axis=1)
    comparisons, calibration = [], []
    epsilon = np.finfo(np.float64).eps

    def pitch_loss(scores):
        prob = np.clip(scores, epsilon, 1 - epsilon)
        return -np.where(observed == 1, np.log(prob), np.log1p(-prob))

    reference_loss = pitch_loss(common["predicted_swing_prob"].to_numpy())
    count_keys = ["balls", "strikes"]
    counts = common.groupby(count_keys).swing.agg(n="size", observed_swing_rate="mean")
    losses = {}
    for model, column in SWING_MODELS.items():
        scores = common[column].to_numpy()
        if not np.logical_and(scores >= 0, scores <= 1).all():
            raise ValueError(f"Invalid swing probability for {model}")
        losses[model] = pitch_loss(scores)
        delta = reference_loss - losses[model]
        counts[model] = (
            common.assign(loss=losses[model]).groupby(count_keys).loss.mean()
        )
        by_game = np.bincount(game_index, weights=delta)
        lo, hi = np.quantile(by_game[draws].sum(axis=1) / denominator, [0.025, 0.975])
        comparisons.append(
            {
                "model": model,
                **classification_metrics(observed, scores),
                "log_loss_gain": delta.mean(),
                "gain_low": lo,
                "gain_high": hi,
            }
        )
        bins = pd.cut(scores, np.linspace(0, 1, 11), include_lowest=True)
        deciles = pd.DataFrame({"bin": bins, "predicted": scores, "observed": observed})
        points = (
            deciles.groupby("bin", observed=True)
            .agg(
                n=("observed", "size"),
                predicted=("predicted", "mean"),
                observed=("observed", "mean"),
            )
            .reset_index()
        )
        calibration.append(points.assign(model=model))

    output.mkdir(parents=True, exist_ok=True)
    counts["tunnel_gain_vs_single_pitch"] = (
        counts["Single-pitch LSTM"] - counts["Tunneling MLP"]
    )
    counts["tunnel_gain_vs_swing_history"] = (
        counts["Swing-history MLP"] - counts["Tunneling MLP"]
    )
    counts.to_csv(output / "swing-by-count.csv")

    tunnel_gain = losses["Swing-history MLP"] - losses["Tunneling MLP"]
    game_gains = np.bincount(game_index, weights=tunnel_gain)
    low, high = np.quantile(game_gains[draws].sum(axis=1) / denominator, [0.025, 0.975])
    pd.DataFrame(
        [
            {
                "n": len(common),
                "games": len(games),
                "tunnel_gain_vs_swing_history": tunnel_gain.mean(),
                "gain_low": low,
                "gain_high": high,
            }
        ]
    ).to_csv(output / "tunnel-vs-history.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "swing-comparison.csv", index=False)
    calibration = pd.concat(calibration, ignore_index=True)
    calibration.to_csv(output / "calibration.csv", index=False)
    figure = Figure(figsize=(8, 5), layout="constrained")
    ax = figure.subplots()
    ax.plot(
        [0, 1], [0, 1], "--", color="0.65", linewidth=1, label="Perfect calibration"
    )
    for model, group in calibration.groupby("model", sort=False):
        points = group.loc[group.n >= 100]
        ax.plot(
            points.predicted, points.observed, marker="o", markersize=4, label=model
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted swing probability",
        ylabel="Observed swing rate",
        aspect="equal",
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    figure.savefig(output / "swing-calibration.png", dpi=160)

    contact = pitches.loc[pitches.description.isin(CONTACT_EVENTS)]
    takes = pitches.loc[pitches.description.isin(["called_strike", "ball"])].dropna(
        subset=["predicted_ball_strike"]
    )
    other = [
        {
            "model": "Contact",
            **classification_metrics(contact.contact, contact.predicted_contact_prob),
        },
        {
            "model": "Called strike",
            **classification_metrics(
                takes.description.eq("called_strike"), takes.predicted_ball_strike
            ),
        },
    ]
    batted = pitches.loc[pitches.collision_efficiency.lt(0.3001)]
    for label, target in [
        ("Collision efficiency", "collision_efficiency"),
        ("Launch angle", "launch_angle"),
    ]:
        data = batted.dropna(subset=[target, f"predicted_{target}"])
        truth, prediction = data[target], data[f"predicted_{target}"]
        other.append(
            {
                "model": label,
                "n": len(data),
                "rmse": np.sqrt(np.mean((truth - prediction) ** 2)),
                "mae": mean_absolute_error(truth, prediction),
                "r2": r2_score(truth, prediction),
            }
        )
    pd.DataFrame(other).to_csv(output / "other-outcomes.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    evaluate(args.scored_csv, args.output_dir)


if __name__ == "__main__":
    main()
