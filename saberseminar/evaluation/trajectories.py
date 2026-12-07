"""Evaluate the baseline-free trajectory models on the study's swing populations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from saberseminar.pipeline import load_pitches, new_directory
from saberseminar.pitch_features import PITCH_KEY, pitch_trajectories
from saberseminar.pitch_tokens import TokenBatches, encode_pitches
from saberseminar.token_study import checkpoint_probabilities

from .study import classification_metrics
from .tokens import matched_swing_scores, paired_comparisons


def grouped_validation(rows, groups, fraction):
    split = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
    _, selected = next(split.split(rows, groups=groups[rows]))
    return rows[selected]


def evaluate(args):
    fits = {}
    receipt = {"checkpoints": {}, "sources": {}}
    years_by_fit = ("2021-2023", "2023")
    runs = [
        (variant, years, args.runs_dir / f"{variant.replace('_', '-')}-{years}", "")
        for variant in ("trajectory_context", "trajectory_only")
        for years in years_by_fit
    ]
    if args.longer_runs_dir:
        runs.extend(
            (
                "trajectory_context",
                years,
                args.longer_runs_dir / f"trajectory-context-{years}",
                "_longer",
            )
            for years in years_by_fit
        )
    if args.pooled_plateau_run:
        folder = args.pooled_plateau_run
        rule = json.loads((folder / "run.json").read_text())["stopping_rule"]
        runs.extend(
            [
                (
                    "trajectory_context",
                    "2021-2023",
                    folder / f"epoch-{rule['start_epochs']}",
                    "_initial_epochs",
                ),
                ("trajectory_context", "2021-2023", folder, "_plateau"),
            ]
        )
    for variant, years, folder, suffix in runs:
        manifest = json.loads((folder / "run.json").read_text())
        if manifest["validation_year"] != 2023 or manifest["earlier_years"] != (
            [2021, 2022] if years == "2021-2023" else []
        ):
            raise ValueError(f"Unexpected training seasons in {folder}.")
        name = f"{variant}_{years}"
        if suffix:
            original = fits[name][2]
            completed = manifest["models"][variant].get(
                "completed_updates", manifest["updates"]
            )
            original_completed = original["models"][variant].get(
                "completed_updates", original["updates"]
            )
            if completed <= original_completed or any(
                manifest[key] != original[key]
                for key in (
                    "batch_size",
                    "seed",
                    "sources",
                    "validation_pitches",
                    "validation_appearances",
                )
            ):
                raise ValueError(
                    f"Expected a larger update budget with matching data, batch size and seed in {folder}."
                )
            name += suffix
        fits[name] = (folder, variant, manifest)
        receipt["checkpoints"][name] = {
            **manifest["models"][variant],
            "updates": manifest["models"][variant].get(
                "completed_updates", manifest["updates"]
            ),
            "batch_size": manifest["batch_size"],
            "sha256": hashlib.sha256(
                (folder / f"{variant}.pth").read_bytes()
            ).hexdigest(),
        }

    metrics, count_metrics, comparisons = [], [], []
    with new_directory(args.output_dir) as out:
        for year in (2023, 2024, 2025, 2026):
            print(f"Scoring {year}", flush=True)
            required = {2023: None, 2024: "release_extension"}.get(
                year, "release_speed"
            )
            pitches, source = load_pitches(
                args.input_dir / f"statcast-{year}.csv.gz", None, required
            )
            if not pd.to_datetime(pitches.game_date).dt.year.eq(year).all():
                raise ValueError(f"Input contains games outside {year}.")
            receipt["sources"][year] = source
            season = encode_pitches(pitches, pitch_trajectories(pitches))
            data = TokenBatches([season], args.device)
            groups = pitches.groupby(PITCH_KEY[:2], sort=False).ngroup().to_numpy()
            rows = np.arange(len(pitches))
            if year == 2023:
                rows = grouped_validation(rows, groups, 0.2)
                for _, _, manifest in fits.values():
                    if manifest["sources"]["2023"]["pitch_data_sha256"] != source[
                        "pitch_data_sha256"
                    ] or manifest["validation_pitches"] != len(rows):
                        raise ValueError(
                            "The 2023 validation input differs from training."
                        )
            scored = pitches.iloc[rows][
                PITCH_KEY + ["balls", "strikes", "swing"]
            ].copy()
            scored["prior_pitches"] = season.prior_counts[rows]
            for name, (folder, variant, manifest) in fits.items():
                scored[name] = checkpoint_probabilities(
                    folder, variant, data, rows, manifest["batch_size"]
                )
            scored.to_csv(out / f"scored-{year}.csv.gz", index=False)
            del data, season, pitches

            history = scored.loc[scored.prior_pitches.gt(0)]
            cohorts = {
                "all": scored,
                "first": scored.loc[scored.prior_pitches.eq(0)],
                "with_history": history,
            }
            if year == 2024:
                # Reproduce the row split for swing and the grouped split for both prior models.
                _, pitch_val = train_test_split(rows, test_size=0.2, random_state=173)
                prior_val = grouped_validation(history.index.to_numpy(), groups, 0.25)
                cohorts["single_pitch_validation"] = scored.loc[pitch_val]
                cohorts["prior_model_validation"] = scored.loc[prior_val]
            for population, frame in cohorts.items():
                for name in fits:
                    metrics.append(
                        {
                            "year": year,
                            "population": population,
                            "model": name,
                            **classification_metrics(frame.swing, frame[name]),
                        }
                    )

            if year < 2025:
                continue
            reference_dir = (
                args.results_dir if year == 2025 else args.results_dir / str(year)
            )
            observed, benchmark = matched_swing_scores(
                reference_dir / "tokens-2021-2023/swing.csv.gz",
                reference_dir / "tokens-2023/swing.csv.gz",
                reference_dir / "full-study/scored_pitches.csv",
            )
            indexed = history.set_index(PITCH_KEY, verify_integrity=True).sort_index()
            reference = observed.sort_index()
            if not indexed.index.equals(reference.index) or not np.array_equal(
                indexed.swing, reference
            ):
                raise ValueError(
                    f"Swing labels or comparison pitches differ for {year}."
                )
            for name in benchmark:
                metrics.append(
                    {
                        "year": year,
                        "population": "with_history",
                        "model": name,
                        **classification_metrics(observed, benchmark[name]),
                    }
                )
            for name in fits:
                benchmark[name] = indexed[name]
            pairs = [
                ("trajectory_only_2021-2023", "trajectory_context_2021-2023"),
                ("trajectory_only_2023", "trajectory_context_2023"),
                ("trajectory_context_2023", "trajectory_context_2021-2023"),
                ("paths", "trajectory_context_2021-2023"),
                ("distance", "trajectory_context_2021-2023"),
                ("distance_control", "trajectory_context_2023"),
                ("swing_history_mlp", "trajectory_context_2021-2023"),
                ("single_pitch_lstm", "trajectory_context_2021-2023"),
            ]
            if args.longer_runs_dir:
                for years in ("2021-2023", "2023"):
                    name = f"trajectory_context_{years}"
                    pairs.append((name, name + "_longer"))
                pairs.extend(
                    [
                        ("distance", "trajectory_context_2021-2023_longer"),
                        ("distance_control", "trajectory_context_2023_longer"),
                    ]
                )
            if args.pooled_plateau_run:
                initial = "trajectory_context_2021-2023_initial_epochs"
                final = "trajectory_context_2021-2023_plateau"
                previous = "trajectory_context_2021-2023" + (
                    "_longer" if args.longer_runs_dir else ""
                )
                pairs.extend([(previous, initial), (initial, final), (previous, final)])
                if args.longer_runs_dir:
                    pairs.append(("trajectory_context_2023_longer", initial))
            comparisons.append(
                paired_comparisons(observed, benchmark, pairs).assign(year=year)
            )
            for (balls, strikes), frame in history.groupby(["balls", "strikes"]):
                for name in fits:
                    count_metrics.append(
                        {
                            "year": year,
                            "balls": balls,
                            "strikes": strikes,
                            "model": name,
                            **classification_metrics(frame.swing, frame[name]),
                        }
                    )
        pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(count_metrics).to_csv(out / "by-count.csv", index=False)
        pd.concat(comparisons, ignore_index=True).to_csv(
            out / "comparisons.csv", index=False
        )
        (out / "receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("runs/statcast-inputs"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--longer-runs-dir",
        type=Path,
        help="Also compare longer fits of both trajectory-context models.",
    )
    parser.add_argument(
        "--pooled-plateau-run",
        type=Path,
        help="Evaluate the pooled epoch-boundary and validation-selected checkpoints.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
