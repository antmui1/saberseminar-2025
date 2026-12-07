"""Compatibility entry point for the packaged tokens evaluation."""

from saberseminar.evaluation.tokens import (
    evaluate,
    main,
    matched_swing_scores,
    paired_comparisons,
)

__all__ = [
    "evaluate",
    "main",
    "matched_swing_scores",
    "paired_comparisons",
]


if __name__ == "__main__":
    main()
