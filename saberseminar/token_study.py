"""Fit matched pitch-token models and score a season with their saved weights."""

import argparse
import hashlib
import json
import shutil
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from .pipeline import load_pitches, new_directory
from .pitch_features import PITCH_KEY, pitch_trajectories
from .pitch_models import PitchLSTM
from .pitch_tokens import (
    BASELINE_VARIANTS,
    VARIANTS,
    PitchTokenAttention,
    TokenBatches,
    encode_pitches,
)

PLATEAU_BLOCK = 12288
PLATEAU_GAIN = 0.001


def load_baseline(checkpoint, device):
    model = PitchLSTM(classifier=True).to(device)
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    return model.eval()


def season_inputs(year, input_dir, baseline, *, scoring=False):
    csv = input_dir / f"statcast-{year}.csv.gz" if input_dir else None
    pitches, source = load_pitches(
        csv, [f"{year}-01-01", f"{year}-12-31"], "release_speed" if scoring else None
    )
    dates = pd.to_datetime(pitches.game_date)
    if not dates.dt.year.eq(year).all():
        raise ValueError(f"Found game dates outside {year} in {csv}.")
    source.update(first_date=str(dates.min().date()), last_date=str(dates.max().date()))
    keys = pitches[PITCH_KEY].copy()
    print(f"Encoding {len(keys):,} pitches from {year}", flush=True)
    tokens = encode_pitches(pitches, pitch_trajectories(pitches), baseline)
    return keys, tokens, source


def shuffled_batches(rows, size, rng):
    """Visit every training row before reshuffling. Carry partial batches forward."""
    pending = np.empty(0, dtype=rows.dtype)
    while True:
        order = np.concatenate((pending, rng.permutation(rows)))
        boundary = len(order) // size * size
        for start in range(0, boundary, size):
            yield order[start : start + size]
        pending = order[boundary:]


@torch.inference_mode()
def predict_rows(model, data, rows, variant, batch_size):
    model.eval()
    logits = []
    for start in range(0, len(rows), batch_size):
        inputs = data.inputs(rows[start : start + batch_size], variant)
        logits.append(model(*inputs).cpu())
    return torch.cat(logits)


def fit_one(variant, data, train, val, out, updates, batch_size, epoch_checkpoint=None):
    torch.manual_seed(42)
    model = PitchTokenAttention(variant).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    batches = shuffled_batches(train, batch_size, np.random.default_rng(42))
    best = float("inf")
    curve = []
    block_bests = []
    val_targets = data.swings[torch.as_tensor(val, device=data.device)].cpu()
    steps = count(1) if epoch_checkpoint is not None else range(1, updates + 1)
    for step in steps:
        model.train()
        rows = next(batches)
        logits = model(*data.inputs(rows, variant))
        target = data.swings[torch.as_tensor(rows, device=data.device)]
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        block_edge = (
            epoch_checkpoint is not None
            and step >= updates
            and (step - updates) % PLATEAU_BLOCK == 0
        )
        if step % 512 == 0 or step == updates or block_edge:
            val_logits = predict_rows(model, data, val, variant, batch_size)
            val_loss = F.binary_cross_entropy_with_logits(
                val_logits, val_targets
            ).item()
            if not np.isfinite(val_loss):
                raise ValueError(
                    f"{variant} produced a nonfinite validation loss at {step}."
                )
            curve.append({"update": step, "validation_log_loss": val_loss})
            if val_loss < best:
                best, selected = val_loss, step
                torch.save(model.state_dict(), out / f"{variant}.pth")
            if epoch_checkpoint is None or step % 4096 == 0 or block_edge:
                print(
                    f"{variant} update {step}: validation loss {val_loss:.5f}, best {best:.5f}",
                    flush=True,
                )
            if block_edge:
                if step == updates:
                    torch.save(model.state_dict(), epoch_checkpoint / f"{variant}.pth")
                block_bests.append(best)
                if len(block_bests) >= 3 and block_bests[-3] - best < PLATEAU_GAIN:
                    break
    summary = {
        "training_pitches": len(train),
        "selected_update": selected,
        "completed_updates": step,
    }
    if epoch_checkpoint is not None:
        summary["final_window_gain"] = block_bests[-3] - best
    return summary, curve


def train(args, device):
    earlier = args.earlier_years
    if len(set(earlier)) != len(earlier) or any(
        y >= args.validation_year for y in earlier
    ):
        raise ValueError(
            "Each extra season must be unique and precede the validation season."
        )
    epochs = getattr(args, "epochs", None)
    adaptive = getattr(args, "until_marginal", False)
    if adaptive and epochs is None:
        raise ValueError("Supply --epochs to set the first marginal-gain checkpoint.")
    if args.batch_size < 1 or any(
        v is not None and v < 1 for v in (epochs, args.updates)
    ):
        raise ValueError("Epoch count, update count and batch size must be positive.")
    with new_directory(args.run_dir) as out:
        baseline = None
        manifest = {
            "validation_year": args.validation_year,
            "earlier_years": earlier,
            "batch_size": args.batch_size,
            "seed": 42,
            "device": str(device),
            "torch": str(torch.__version__),
            "sources": {},
            "models": {},
        }
        epoch_checkpoint = None
        if adaptive:
            epoch_checkpoint = out / f"epoch-{epochs}"
            epoch_checkpoint.mkdir()
            manifest["stopping_rule"] = {
                "start_epochs": epochs,
                "metric": "best_validation_log_loss",
                "minimum_gain": PLATEAU_GAIN,
                "check_every_updates": PLATEAU_BLOCK,
                "window_updates": 2 * PLATEAU_BLOCK,
            }
        if any(v in BASELINE_VARIANTS for v in args.variants):
            if args.baseline_run is None:
                raise ValueError(
                    "Supply --baseline-run for decisions, paths or distance."
                )
            checkpoint = out / "swing.pth"
            shutil.copyfile(args.baseline_run / "swing.pth", checkpoint)
            baseline = load_baseline(checkpoint, device)
            manifest["baseline_sha256"] = hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            manifest["baseline_run"] = json.loads(
                (args.baseline_run / "run.json").read_text()
            )
        seasons = []
        for year in [args.validation_year, *earlier]:
            keys, season, source = season_inputs(year, args.input_dir, baseline)
            manifest["sources"][year] = source
            seasons.append(season)
            if year == args.validation_year:
                groups = keys.groupby(PITCH_KEY[:2], sort=False).ngroup().to_numpy()
                split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                anchor_train, val = next(split.split(keys, groups=groups))
                manifest.update(
                    validation_pitches=len(val),
                    validation_appearances=len(np.unique(groups[val])),
                )
        end_anchor = len(seasons[0].swings)
        data = TokenBatches(seasons, device)
        del seasons, season
        pooled = np.concatenate(
            (anchor_train, np.arange(end_anchor, len(data.prior_counts)))
        )
        updates = (
            (epochs * len(pooled) + args.batch_size - 1) // args.batch_size
            if epochs
            else (args.updates or 6144)
        )
        manifest["updates"] = None if adaptive else updates
        if epochs is not None:
            manifest["requested_epochs"] = epochs
        if adaptive:
            manifest["stopping_rule"]["start_update"] = updates
            initial_manifest = {
                **manifest,
                "updates": updates,
                "models": {},
                "checkpoint_selection": "epoch_boundary",
            }
            del initial_manifest["stopping_rule"]
            if (out / "swing.pth").is_file():
                shutil.copyfile(out / "swing.pth", epoch_checkpoint / "swing.pth")
        curves = []
        for variant in args.variants:
            summary, curve = fit_one(
                variant,
                data,
                pooled,
                val,
                out,
                updates,
                args.batch_size,
                epoch_checkpoint,
            )
            manifest["models"][variant] = summary
            curves.extend({"model": variant, **row} for row in curve)
            if adaptive:
                initial_manifest["models"][variant] = {
                    "training_pitches": len(pooled),
                    "selected_update": updates,
                    "completed_updates": updates,
                }
        if adaptive:
            (epoch_checkpoint / "run.json").write_text(
                json.dumps(initial_manifest, indent=2) + "\n", encoding="utf-8"
            )
        pd.DataFrame(curves).to_csv(out / "validation.csv", index=False)
        (out / "run.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


def checkpoint_probabilities(run_dir, variant, data, rows, batch_size):
    model = PitchTokenAttention(variant).to(data.device)
    weights = torch.load(
        run_dir / f"{variant}.pth", map_location=data.device, weights_only=True
    )
    model.load_state_dict(weights)
    return predict_rows(model, data, rows, variant, batch_size).sigmoid().numpy()


def score(args, device):
    manifest = json.loads((args.run_dir / "run.json").read_text())
    with new_directory(args.output_dir) as out:
        baseline = None
        if any(v in BASELINE_VARIANTS for v in manifest["models"]):
            baseline = load_baseline(args.run_dir / "swing.pth", device)
        keys, season, source = season_inputs(
            args.year, args.input_dir, baseline, scoring=True
        )
        data = TokenBatches([season], device)
        keys["prior_pitches"] = season.prior_counts
        keys["swing"] = season.swings.astype(int)
        rows = np.arange(len(keys))
        for name in manifest["models"]:
            keys[name] = checkpoint_probabilities(
                args.run_dir, name, data, rows, manifest["batch_size"]
            )
        keys.to_csv(out / "swing.csv.gz", index=False)
        (out / "scoring.json").write_text(
            json.dumps({"input": source, "training": manifest}, indent=2) + "\n",
            encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument(
        "--baseline-run", type=Path, help="Required for decisions, paths and distance."
    )
    training.add_argument("--validation-year", type=int, default=2023)
    training.add_argument("--earlier-years", type=int, nargs="*", default=[2021, 2022])
    budget = training.add_mutually_exclusive_group()
    budget.add_argument(
        "--updates", type=int, help="Fixed optimizer steps (default: 6144)."
    )
    budget.add_argument(
        "--epochs",
        type=int,
        help="Passes through the training rows, rounded up to a full batch.",
    )
    training.add_argument(
        "--until-marginal",
        action="store_true",
        help="Stop when 24,576 more updates reduce best validation loss by less than 0.001, checked every 12,288 updates.",
    )
    training.add_argument(
        "--variants", choices=VARIANTS, nargs="+", default=BASELINE_VARIANTS
    )
    training.add_argument("--batch-size", type=int, default=1024)
    scoring = commands.add_parser("score")
    scoring.add_argument("--year", type=int, default=2025)
    scoring.add_argument("--output-dir", type=Path, required=True)
    for command in (training, scoring):
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument(
            "--input-dir",
            type=Path,
            help="Directory containing statcast-YEAR.csv.gz files.",
        )
        command.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.command == "train":
        train(args, device)
    else:
        score(args, device)


if __name__ == "__main__":
    main()
