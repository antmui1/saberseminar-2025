"""Compatibility entry point for the packaged trajectories evaluation."""

from saberseminar.evaluation.trajectories import (
    evaluate,
    grouped_validation,
    main,
)

__all__ = [
    "evaluate",
    "grouped_validation",
    "main",
]


if __name__ == "__main__":
    main()
