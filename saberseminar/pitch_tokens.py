"""Predict one swing from the tracked current pitch and its plate appearance."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import trapezoid
from torch import nn

from .pitch_features import PITCH_KEY
from .study import pitch_inputs
from .training import predict

BASELINE_VARIANTS = ("decisions", "paths", "distance")
VARIANTS = (*BASELINE_VARIANTS, "trajectory_only", "trajectory_context")
CONTEXT_WIDTH = 4  # Baseline swing probability, stance, balls, strikes.
PATH_WIDTH = 30  # Ten consecutive windows of x, z and y-velocity.


@dataclass
class PitchTokens:
    features: np.ndarray
    swings: np.ndarray
    prior_counts: np.ndarray
    distances: np.ndarray | None


def encode_pitches(pitches, paths, baseline_model=None):
    """Encode ordered, eligible rows. Distance column k compares with k pitches ago."""
    counts = pitches.groupby(PITCH_KEY[:2], sort=False).cumcount().to_numpy()
    swings = pitches.swing.to_numpy(dtype=np.float32)
    windows = paths.reshape(-1, 10, 6, 3).mean(axis=2)
    windows -= np.array([0, 4, -125], dtype=np.float32)
    windows /= np.array([3, 3, 20], dtype=np.float32)
    trajectories = windows.reshape(-1, PATH_WIDTH)
    path_tensor, stance = pitch_inputs(pitches, paths)
    features = np.column_stack(
        (
            stance.numpy(),
            pitches.balls.div(3).fillna(-1),
            pitches.strikes.div(2).fillna(-1),
            trajectories,
        )
    ).astype(np.float32)
    if baseline_model is None:
        return PitchTokens(features, swings, counts, None)

    batches = zip(path_tensor.split(512), stance.split(512))
    baseline = predict(baseline_model, batches, "classification")
    distance = np.zeros((len(pitches), int(counts.max()) + 1), dtype=np.float32)
    for lag in range(1, distance.shape[1]):
        eligible = np.flatnonzero(counts >= lag)
        for start in range(0, len(eligible), 8192):
            rows = eligible[start : start + 8192]
            delta = paths[rows, :36, :2] - paths[rows - lag, :36, :2]
            area = trapezoid(np.linalg.norm(delta, axis=2), axis=1)
            distance[rows, lag] = np.log1p(area) / 4

    return PitchTokens(np.column_stack((baseline, features)), swings, counts, distance)


class TokenBatches:
    """Keep one copy per pitch and gather only the requested prefixes on the device."""

    def __init__(self, seasons, device):
        self.prior_counts = np.concatenate([s.prior_counts for s in seasons])
        width = int(self.prior_counts.max()) + 1
        self.device = device
        self.distances = None
        if seasons[0].distances is not None:
            distances = np.concatenate(
                [
                    np.pad(s.distances, ((0, 0), (0, width - s.distances.shape[1])))
                    for s in seasons
                ]
            )
            self.distances = torch.from_numpy(distances).to(device)
        self.lags = torch.arange(width, device=device)
        self.features = torch.from_numpy(
            np.concatenate([s.features for s in seasons])
        ).to(device)
        self.swings = torch.from_numpy(np.concatenate([s.swings for s in seasons])).to(
            device
        )

    def inputs(self, rows, variant):
        counts = self.prior_counts[rows]
        lags = self.lags[: int(counts.max()) + 1]
        rows = torch.as_tensor(rows, device=self.device)
        valid = lags <= torch.as_tensor(counts, device=self.device)[:, None]
        # Map padding to the current row. The attention mask excludes it.
        indices = torch.where(valid, rows[:, None] - lags, rows[:, None])
        features = self.features[indices]
        if variant == "trajectory_only":
            return features[..., -PATH_WIDTH:], valid
        swings = self.swings[indices].masked_fill((lags == 0) | ~valid, 0)
        if variant == "trajectory_context":
            # Stand, balls, strikes, path. Drop the baseline column in mixed-model runs.
            observed = features[..., -(PATH_WIDTH + 3) :]
            return torch.cat((observed, swings.unsqueeze(-1)), dim=-1), valid
        if variant == "decisions":
            features[:, 1:, CONTEXT_WIDTH:] = 0
        elif variant not in VARIANTS:
            raise ValueError(f"Unknown pitch-token variant: {variant}")
        distance = self.distances[rows, : len(lags)]
        if variant != "distance":
            distance = torch.zeros_like(distance)
        age = torch.log1p(lags.float()).expand_as(swings)
        is_current = (lags == 0).expand_as(valid)
        tokens = torch.cat(
            (
                features,
                torch.stack((swings, age, is_current, distance), dim=-1),
            ),
            dim=-1,
        )
        return tokens, valid


class PitchTokenAttention(nn.Module):
    """The current pitch queries one token per eligible pitch, including itself."""

    def __init__(self, variant=None):
        super().__init__()
        width = 32
        self.encode_position = variant in ("trajectory_only", "trajectory_context")
        input_width = {
            "trajectory_only": PATH_WIDTH + 2,
            "trajectory_context": PATH_WIDTH + 6,
        }.get(variant, CONTEXT_WIDTH + PATH_WIDTH + 4)
        self.embedding = nn.Sequential(
            nn.Linear(input_width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)
        )

    def forward(self, tokens, valid):
        if self.encode_position:
            # Encode sequence position using the same lag and query marker as the contextual fits.
            lag = torch.arange(tokens.size(1), dtype=tokens.dtype, device=tokens.device)
            position = torch.stack((lag.log1p(), lag == 0), dim=-1)
            tokens = torch.cat(
                (tokens, position.expand(tokens.size(0), -1, -1)), dim=-1
            )
        embedded = self.embedding(tokens)
        current = embedded[:, :1]
        attended, _ = self.attention(
            current, embedded, embedded, key_padding_mask=~valid, need_weights=False
        )
        return self.readout(self.norm(current + attended))[:, 0, 0]
