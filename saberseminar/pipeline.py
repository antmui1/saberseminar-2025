"""Train a self-contained run or score new Statcast data with its saved models."""

import hashlib
import json
import platform
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import torch

from .pitch_features import HISTORY, pitch_trajectories, prepare_pitches
from .pitch_models import HierarchicalLSTM, PitchLSTM, SwingMLP, TrajectoryDifferenceMLP
from .reports import write_scoring_reports
from .study import (
    PITCH_TARGETS,
    fit_called_strikes,
    fit_history_models,
    fit_pitch_models,
    fit_prior_models,
    score_pitches,
)

EPOCHS = {
    "collision_efficiency": 20,
    "launch_angle": 40,
    "swing": 20,
    "contact": 20,
    "hierarchical": 10,
    "trajectory_difference": 100,
    "swing_history": 20,
    "tunnel_history": 20,
}
RUN_FORMAT = 1


@contextmanager
def new_directory(destination):
    """Publish a complete output directory only after all its files are ready."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        dir=destination.parent, prefix=f".{destination.name}-"
    ) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        yield result
        result.rename(destination)


def load_pitches(csv_path, dates, required=None):
    if csv_path:
        raw = pd.read_csv(csv_path, low_memory=False)
        source = {"csv": Path(csv_path).name}
    else:
        from pybaseball import cache, statcast

        cache.enable()
        raw = statcast(*dates, verbose=False)
        source = {"statcast_dates": dates}
    if raw.empty:
        raise ValueError(f"No Statcast pitches returned for {source}.")
    pitches = prepare_pitches(raw)
    if required:
        pitches = pitches.dropna(subset=[required]).reset_index(drop=True)
    if pitches.empty:
        raise ValueError(f"No eligible pitches remain for {source}.")
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(pitches, index=False).to_numpy().tobytes()
    ).hexdigest()
    return pitches, dict(
        source, raw_rows=len(raw), eligible_rows=len(pitches), pitch_data_sha256=digest
    )


def train(
    run_dir, pitch_csv, pitch_dates, history_csv, history_dates, epoch_override, device
):
    epochs = EPOCHS if epoch_override is None else dict.fromkeys(EPOCHS, epoch_override)
    with new_directory(run_dir) as output:
        pitches, pitch_source = load_pitches(
            pitch_csv, pitch_dates, "release_extension"
        )
        paths = pitch_trajectories(pitches)
        pitch_models, metrics = fit_pitch_models(pitches, paths, epochs, output, device)
        _, prior_metrics = fit_prior_models(pitches, paths, epochs, output, device)
        del pitches, paths
        history, history_source = load_pitches(history_csv, history_dates)
        _, history_metrics = fit_history_models(
            history,
            pitch_trajectories(history),
            pitch_models["swing"],
            epochs,
            output,
            device,
        )
        strike_model, strike_report = fit_called_strikes(history)
        strike_report.to_csv(output / "called_strike_metrics.csv")
        joblib.dump(strike_model, output / "called_strike.joblib", compress=3)
        metrics.update(prior_metrics)
        metrics.update(history_metrics)
        selected = pd.concat(
            {name: df.loc[df.selected] for name, df in metrics.items()},
            names=["model", "row"],
        )
        selected.droplevel("row").to_csv(output / "validation.csv")
        code_digest = hashlib.sha256()
        for module in sorted(Path(__file__).parent.glob("*.py")):
            code_digest.update(module.name.encode())
            code_digest.update(module.read_text(encoding="utf-8").encode())
        manifest = {
            "code_sha256": code_digest.hexdigest(),
            "python": platform.python_version(),
            "format": RUN_FORMAT,
            "pitch_training": pitch_source,
            "history_training": history_source,
            "epochs": epochs,
            "device": str(device),
            "pitch_seed": 173,
            "sequence_seed": 42,
            "packages": {
                p: version(p)
                for p in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "torch",
                    "scikit-learn",
                    "pybaseball",
                )
            },
        }
        (output / "run.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


def score(run_dir, output_dir, csv_path, dates, device):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if manifest["format"] != RUN_FORMAT:
        raise ValueError(f"Unsupported training run format: {manifest['format']}")

    def restore(model, name):
        model.load_state_dict(
            torch.load(run_dir / f"{name}.pth", map_location="cpu", weights_only=True)
        )
        return model.to(device).eval()

    with new_directory(output_dir) as output:
        pitch_models = {
            name: restore(PitchLSTM(classifier=name in ("swing", "contact")), name)
            for name in PITCH_TARGETS
        }
        prior_models = {
            "hierarchical": restore(HierarchicalLSTM(), "hierarchical"),
            "trajectory_difference": restore(
                TrajectoryDifferenceMLP(), "trajectory_difference"
            ),
        }
        history_models = {
            name: restore(SwingMLP(2 * HISTORY + 1), name)
            for name in ("swing_history", "tunnel_history")
        }
        strike = joblib.load(run_dir / "called_strike.joblib")
        pitches, source = load_pitches(csv_path, dates, "release_speed")
        scored = score_pitches(
            pitches,
            pitch_trajectories(pitches),
            pitch_models,
            prior_models,
            history_models,
            strike,
        )
        write_scoring_reports(scored, output)
        (output / "scoring.json").write_text(
            json.dumps(
                {
                    "training_run": run_dir.resolve().name,
                    "training_manifest": manifest,
                    "input": source,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
