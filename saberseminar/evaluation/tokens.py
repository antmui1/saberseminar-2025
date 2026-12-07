"""Compare token inputs and training seasons on the original study's common pitches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from saberseminar.pipeline import new_directory
from saberseminar.pitch_features import PITCH_KEY
from saberseminar.pitch_tokens import BASELINE_VARIANTS

from .study import SWING_MODELS, classification_metrics


def matched_swing_scores(pooled_csv, control_csv, study_csv):
    pooled = pd.read_csv(pooled_csv).set_index(PITCH_KEY, verify_integrity=True)
    control = pd.read_csv(control_csv).set_index(PITCH_KEY, verify_integrity=True)
    study = pd.read_csv(
        study_csv, usecols=[*PITCH_KEY, "swing", *SWING_MODELS.values()]
    ).set_index(PITCH_KEY, verify_integrity=True)
    for frame in [pooled, control]:
        if len(frame) != len(study) or not study.index.isin(frame.index).all():
            raise ValueError("Expected the same pitch keys in all three scoring files.")
        if not np.array_equal(frame.swing.reindex(study.index), study.swing):
            raise ValueError("Swing outcomes differ across scoring files.")
    common = study[list(SWING_MODELS.values())].notna().all(axis=1)
    for frame in [pooled, control]:
        if not common.equals(frame.prior_pitches.reindex(study.index).gt(0)):
            raise ValueError("Eligible pitch histories differ across scoring files.")
    scores = pooled.loc[study.index[common], list(BASELINE_VARIANTS)].copy()
    scores["distance_control"] = control.distance.reindex(scores.index)
    for name, column in SWING_MODELS.items():
        key = name.lower().replace("-", "_").replace(" ", "_")
        scores[key] = study.loc[scores.index, column]
    if not ((scores >= 0) & (scores <= 1)).all().all():
        raise ValueError("A model returned a missing or invalid probability.")

    return study.loc[common, "swing"], scores


def paired_comparisons(observed, scores, pairs):
    observed = np.asarray(observed)
    epsilon = np.finfo(np.float64).eps
    probability = scores.astype(np.float64).clip(epsilon, 1 - epsilon)
    losses = -np.where(
        observed[:, None] == 1, np.log(probability), np.log1p(-probability)
    )
    games = scores.index.get_level_values("game_pk")
    loss_by_game = (
        pd.DataFrame(losses, columns=scores.columns, index=games).groupby(level=0).sum()
    )
    counts = games.value_counts().reindex(loss_by_game.index).to_numpy()
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(counts), size=(1000, len(counts)), dtype=np.int32)
    sampled_counts = counts[draws].sum(axis=1)
    comparisons = []
    for reference, candidate in pairs:
        gain = (loss_by_game[reference] - loss_by_game[candidate]).to_numpy()
        low, high = np.quantile(
            gain[draws].sum(axis=1) / sampled_counts, [0.025, 0.975]
        )
        comparisons.append(
            {
                "reference": reference,
                "candidate": candidate,
                "log_loss_gain": gain.sum() / len(scores),
                "low_95": low,
                "high_95": high,
                "games": len(counts),
                "pitches": len(scores),
            }
        )
    return pd.DataFrame(comparisons)


def evaluate(pooled_csv, control_csv, study_csv, output_dir):
    observed, scores = matched_swing_scores(pooled_csv, control_csv, study_csv)
    metrics = [
        {"model": name, **classification_metrics(observed, scores[name])}
        for name in scores
    ]
    comparisons = paired_comparisons(
        observed,
        scores,
        [
            ("decisions", "paths"),
            ("paths", "distance"),
            ("distance_control", "distance"),
            ("swing_history_mlp", "distance"),
            ("swing_history_mlp", "distance_control"),
            ("single_pitch_lstm", "distance_control"),
        ],
    )
    with new_directory(output_dir) as out:
        pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
        comparisons.to_csv(out / "comparisons.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("pooled_csv", "control_csv", "study_csv", "output_dir"):
        parser.add_argument(argument, type=Path)
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
