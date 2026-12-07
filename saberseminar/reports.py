"""Pitch-level effects, pitcher summaries and diagnostics from the original analysis."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .pitch_features import REFERENCE_BAT_SPEED


def write_scoring_reports(scored, output):
    scored["expected_launch_speed"] = (
        REFERENCE_BAT_SPEED
        + scored.predicted_collision_efficiency
        * (scored.plate_speed + REFERENCE_BAT_SPEED)
    )
    scored["history_diff"] = (
        scored.predicted_swing_prob_mlp - scored.predicted_swing_prob
    )
    scored["tunneled_diff"] = (
        scored.predicted_swing_prob_tunnel - scored.predicted_swing_prob
    )
    scored["swstr_diff"] = scored.tunneled_diff * (1 - scored.predicted_contact_prob)
    scored["oswing"] = (
        1 - scored.predicted_ball_strike
    ) * scored.predicted_swing_prob_mlp
    scored["cs"] = scored.predicted_ball_strike * (1 - scored.predicted_swing_prob_mlp)
    scored.to_csv(output / "scored_pitches.csv", index=False)

    summary = scored.groupby(["player_name", "pitch_type"], as_index=False).agg(
        pitch_count=("pitch_type", "size"),
        avg_predicted_swing_prob=("predicted_swing_prob", "mean"),
        avg_predicted_swing_prob_tunnel=("predicted_swing_prob_tunnel", "mean"),
        avg_predicted_swing_prob_mlp=("predicted_swing_prob_mlp", "mean"),
        avg_trajectory_difference_prob=(
            "predicted_swing_prob_trajectory_difference",
            "mean",
        ),
        avg_tunneled_diff=("tunneled_diff", "mean"),
        avg_history_diff=("history_diff", "mean"),
        avg_swstr_diff=("swstr_diff", "mean"),
        avg_oswing=("oswing", "mean"),
        avg_cs=("cs", "mean"),
    )
    summary.to_csv(output / "grouped.csv", index=False)

    # The exploratory history analysis used inverse distance over 30 steps. The
    # final tunneling MLP instead uses raw 36-step pairwise distances.
    pairs = scored.dropna(subset=["inverse_distance_30", "history_diff"])
    correlations = []
    for (pitcher, pitch_type), group in scored.groupby(["pitcher", "pitch_type"]):
        if len(group) < 100:
            continue
        sample = group.dropna(subset=["inverse_distance_30", "history_diff"])
        if (
            len(sample) >= 10
            and sample.inverse_distance_30.nunique() > 1
            and sample.history_diff.nunique() > 1
        ):
            corr, p_value = spearmanr(sample.inverse_distance_30, sample.history_diff)
            correlations.append((pitcher, pitch_type, len(sample), corr, p_value))
    pd.DataFrame(
        correlations, columns=["pitcher", "pitch_type", "n", "spearman_r", "p_value"]
    ).to_csv(output / "pitcher_correlations.csv", index=False)
    change = pairs.history_diff.abs()
    pearson = spearman = p_value = np.nan
    if (
        len(pairs) >= 2
        and pairs.inverse_distance_30.nunique() > 1
        and change.nunique() > 1
    ):
        pearson = pairs.inverse_distance_30.corr(change)
        spearman, p_value = spearmanr(pairs.inverse_distance_30, change)
    pd.DataFrame(
        [
            {
                "n": len(pairs),
                "pearson_r": pearson,
                "spearman_r": spearman,
                "p_value": p_value,
            }
        ]
    ).to_csv(output / "overall_correlation.csv", index=False)
    if len(pairs):
        from matplotlib.figure import Figure

        sample = pairs.sample(min(2000, len(pairs)), random_state=42)
        figure = Figure(figsize=(7, 4), layout="constrained")
        ax = figure.subplots()
        ax.scatter(
            sample.inverse_distance_30, sample.history_diff.abs(), s=8, alpha=0.35
        )
        ax.set(
            xlabel="Sum of inverse 30-step trajectory distances",
            ylabel="Absolute swing probability change",
        )
        figure.savefig(output / "tunneling.png", dpi=150)
