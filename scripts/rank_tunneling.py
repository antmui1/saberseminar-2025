"""Compatibility entry point for the packaged pitchers evaluation."""

from saberseminar.evaluation.pitchers import (
    COUNT,
    DECISIONS,
    LSTM,
    STRIKE,
    TOKEN,
    decision_scores,
    eligible_history,
    fit_count_baseline,
    main,
    pitch_logit,
    rank_pitchers,
    score_season,
)

__all__ = [
    "COUNT",
    "DECISIONS",
    "LSTM",
    "STRIKE",
    "TOKEN",
    "decision_scores",
    "eligible_history",
    "fit_count_baseline",
    "main",
    "pitch_logit",
    "rank_pitchers",
    "score_season",
]


if __name__ == "__main__":
    main()
