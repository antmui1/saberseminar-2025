"""Compatibility entry point for the packaged study evaluation."""

from saberseminar.evaluation.study import (
    SWING_MODELS,
    classification_metrics,
    evaluate,
    main,
)

__all__ = [
    "SWING_MODELS",
    "classification_metrics",
    "evaluate",
    "main",
]


if __name__ == "__main__":
    main()
