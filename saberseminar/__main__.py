"""Command-line entry point for training and scoring."""

import argparse
from datetime import date
from pathlib import Path

import torch

from .pipeline import score, train


def add_source(parser, name, year):
    prefix = f"{name}-" if name else ""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        f"--{prefix}csv", type=Path, help="Local Statcast CSV in place of a download."
    )
    group.add_argument(
        f"--{prefix}dates",
        nargs=2,
        metavar=("START", "END"),
        default=[f"{year}-01-01", f"{year}-12-31"],
        help=f"Inclusive ISO dates (default: {year}).",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Model pitch trajectories and swing decisions with Statcast."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", help="Fit all models and save one training run.")
    training.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="New directory for checkpoints and metrics.",
    )
    training.add_argument(
        "--epochs", type=int, help="Override the epoch count for every neural model."
    )
    add_source(training, "pitch", 2024)
    add_source(training, "history", 2023)
    scoring = sub.add_parser(
        "score", help="Load a trusted training run and score pitches."
    )
    scoring.add_argument("--run-dir", required=True, type=Path)
    scoring.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New directory for scoring tables.",
    )
    add_source(scoring, "", 2025)
    for command in (training, scoring):
        command.add_argument(
            "--device",
            choices=["cpu", "cuda"],
            default=None,
            help="Defaults to CUDA when available.",
        )
    args = parser.parse_args()
    for name, dates in vars(args).items():
        if name.endswith("dates"):
            try:
                start, end = map(date.fromisoformat, dates)
            except ValueError:
                parser.error("Dates must be in YYYY-MM-DD format.")
            if start > end:
                parser.error("The start date must precede or equal the end date.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.command == "train":
        if args.epochs is not None and args.epochs < 1:
            parser.error("--epochs must be positive.")
        train(
            args.run_dir,
            args.pitch_csv,
            args.pitch_dates,
            args.history_csv,
            args.history_dates,
            args.epochs,
            device,
        )
        print(f"Saved training run to {args.run_dir}")
    else:
        score(args.run_dir, args.output_dir, args.csv, args.dates, device)
        print(f"Saved scored pitches and summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
