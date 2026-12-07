"""Fit the research models and assemble the pitch-level analysis."""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset

from .pitch_features import CONTACT_EVENTS, PITCH_KEY, STRIKE_FEATURES, history_features
from .pitch_models import (
    HierarchicalLSTM,
    PitchLSTM,
    PriorPitches,
    SwingMLP,
    TrajectoryDifferenceMLP,
    difference_batch,
    hierarchical_batch,
)
from .training import fit_model, predict

PITCH_TARGETS = {
    "collision_efficiency": "predicted_collision_efficiency",
    "launch_angle": "predicted_launch_angle",
    "swing": "predicted_swing_prob",
    "contact": "predicted_contact_prob",
}


def pitch_inputs(pitches, paths):
    left_handed = torch.tensor(
        pitches.stand.eq("L").to_numpy(dtype=bool), dtype=torch.float32
    )
    return torch.from_numpy(paths), left_handed


def fit_pitch_models(pitches, paths, epochs, run_dir, device):
    batted = pitches.collision_efficiency.lt(0.3001)
    cohorts = {
        "collision_efficiency": batted,
        "launch_angle": batted & pitches.launch_angle.notna(),
        "swing": pitches.swing.notna(),
        "contact": pitches.description.isin(CONTACT_EVENTS),
    }
    models, metrics = {}, {}
    inputs = pitch_inputs(pitches, paths)
    for target in PITCH_TARGETS:
        classification = target in ("swing", "contact")
        rows = np.flatnonzero(cohorts[target])
        labels = torch.tensor(
            pitches[target].to_numpy(),
            dtype=torch.long if classification else torch.float32,
        )
        dataset = Subset(TensorDataset(*inputs, labels), rows)
        torch.manual_seed(173)
        model = PitchLSTM(classifier=classification)
        metrics[target] = fit_model(
            model,
            dataset,
            name=target,
            task="classification" if classification else "regression",
            epochs=epochs[target],
            batch_size=128 if target == "swing" else 32,
            run_dir=run_dir,
            device=device,
        )
        models[target] = model
    return models, metrics


def fit_prior_models(pitches, paths, epochs, run_dir, device):
    prior = PriorPitches(pitches, paths)
    groups = pitches.groupby(PITCH_KEY[:2], sort=False).ngroup().to_numpy()[prior.rows]
    models, metrics = {}, {}
    for name, architecture, collate, batch in [
        ("hierarchical", HierarchicalLSTM, hierarchical_batch, 16),
        ("trajectory_difference", TrajectoryDifferenceMLP, difference_batch, 64),
    ]:
        torch.manual_seed(42)
        model = architecture()
        metrics[name] = fit_model(
            model,
            prior,
            name=name,
            task="binary",
            epochs=epochs[name],
            batch_size=batch,
            val_fraction=0.25,
            seed=42,
            groups=groups,
            collate=collate,
            run_dir=run_dir,
            device=device,
        )
        models[name] = model
    return models, metrics


def fit_history_models(pitches, paths, swing_model, epochs, run_dir, device):
    loader = DataLoader(TensorDataset(*pitch_inputs(pitches, paths)), batch_size=512)
    baseline = predict(swing_model, loader, "classification")
    prob_features, tunnel_features, _ = history_features(pitches, paths, baseline)
    labels = torch.tensor(pitches.swing.to_numpy(), dtype=torch.float32)
    groups = pitches.groupby(PITCH_KEY[:2], sort=False).ngroup().to_numpy()
    models, metrics = {}, {}
    for name, features in [
        ("swing_history", prob_features),
        ("tunnel_history", tunnel_features),
    ]:
        dataset = TensorDataset(torch.from_numpy(features), labels)
        torch.manual_seed(42)
        model = SwingMLP(features.shape[1])
        metrics[name] = fit_model(
            model,
            dataset,
            name=name,
            task="binary",
            epochs=epochs[name],
            batch_size=64,
            seed=42,
            groups=groups,
            select_auc=True,
            run_dir=run_dir,
            device=device,
        )
        models[name] = model
    return models, metrics


def fit_called_strikes(pitches):
    takes = pitches.loc[pitches.description.isin(["ball", "called_strike"])].dropna(
        subset=STRIKE_FEATURES
    )
    target = takes.description.eq("called_strike").astype(int)
    if target.value_counts().reindex([0, 1], fill_value=0).min() < 2:
        raise ValueError(
            "Called-strike training requires balls and called strikes in both split populations."
        )
    train, val = train_test_split(
        np.arange(len(takes)), test_size=0.2, random_state=42, stratify=target
    )
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(takes.iloc[train][STRIKE_FEATURES], target.iloc[train])
    report = classification_report(
        target.iloc[val],
        model.predict(takes.iloc[val][STRIKE_FEATURES]),
        labels=[0, 1],
        target_names=["ball", "called_strike"],
        output_dict=True,
        zero_division=0,
    )
    return model, pd.DataFrame(report).T


def score_pitches(
    pitches, paths, pitch_models, prior_models, history_models, strike_model
):
    scored = pitches.copy()
    loader = DataLoader(TensorDataset(*pitch_inputs(pitches, paths)), batch_size=512)
    for target, column in PITCH_TARGETS.items():
        task = "classification" if target in ("swing", "contact") else "regression"
        scored[column] = predict(pitch_models[target], loader, task)

    prior = PriorPitches(pitches, paths)
    for name, collate in [
        ("trajectory_difference", difference_batch),
        ("hierarchical", hierarchical_batch),
    ]:
        column = f"predicted_swing_prob_{name}"
        scored[column] = np.nan
        batches = DataLoader(prior, batch_size=64, collate_fn=collate)
        scored.loc[scored.index[prior.rows], column] = predict(
            prior_models[name],
            (batch[:-1] for batch in batches),
            "binary",
        )
    prob, tunnel, distances = history_features(
        pitches, paths, scored.predicted_swing_prob
    )
    scored[distances.columns] = distances
    for name, column, features in [
        ("swing_history", "predicted_swing_prob_mlp", prob),
        ("tunnel_history", "predicted_swing_prob_tunnel", tunnel),
    ]:
        scored[column] = predict(
            history_models[name],
            DataLoader(TensorDataset(torch.from_numpy(features)), batch_size=512),
            "binary",
        )

    valid = scored[STRIKE_FEATURES].notna().all(axis=1)
    scored["predicted_ball_strike"] = np.nan
    if valid.any():
        scored.loc[valid, "predicted_ball_strike"] = strike_model.predict_proba(
            scored.loc[valid, STRIKE_FEATURES]
        )[:, 1]
    return scored
