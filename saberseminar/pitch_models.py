"""Models and batch layouts used by the SaberSeminar experiments."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .pitch_features import HISTORY, PITCH_KEY


class PitchLSTM(nn.Module):
    """Single-pitch LSTM with batter handedness appended to the last hidden state."""

    def __init__(self, *, classifier):
        super().__init__()
        width = 128 if classifier else 64
        self.lstm = nn.LSTM(
            3, width, num_layers=2, batch_first=True, dropout=0.3 if classifier else 0
        )
        self.fc = nn.Linear(width + 1, 2 if classifier else 1)

    def forward(self, path, left_handed):
        _, (hidden, _) = self.lstm(path)
        return self.fc(torch.cat((hidden[-1], left_handed[:, None]), dim=1))


def swing_network(input_size):
    return nn.Sequential(
        nn.Linear(input_size, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1),
    )


class SwingMLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = swing_network(input_size)

    def forward(self, features):
        return self.net(features)


class TrajectoryDifferenceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = swing_network((HISTORY + 1) * 180 + 1)

    def forward(self, features):
        return self.mlp(features)


class PriorPitches(Dataset):
    """Slice earlier pitches on demand. First pitches have no training or scoring row."""

    def __init__(self, pitches, trajectories):
        self.paths = torch.from_numpy(trajectories)
        self.context = torch.tensor(
            pitches[
                [
                    "swing",
                    "contact",
                    "collision_efficiency",
                    "launch_angle",
                ]
            ]
            .fillna(-1)
            .to_numpy(),
            dtype=torch.float32,
        )
        self.right = torch.tensor(
            pitches.stand.eq("R").to_numpy(dtype=bool), dtype=torch.float32
        )
        self.context = torch.cat((self.context, self.right[:, None]), dim=1)
        self.prior_counts = (
            pitches.groupby(PITCH_KEY[:2], sort=False).cumcount().to_numpy()
        )
        self.rows = self.prior_counts.nonzero()[0]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        prior = slice(row - self.prior_counts[row], row)
        return (
            self.paths[prior],
            self.context[prior],
            self.paths[row],
            self.right[row],
            self.context[row, 0],
        )


def difference_batch(examples):
    """Reproduce channel-first flattening, handedness placement and right padding."""
    features = torch.zeros(len(examples), (HISTORY + 1) * 180 + 1)
    for i, (prior, _, current, right, _) in enumerate(examples):
        differences = (current - prior[-HISTORY:]).transpose(1, 2).reshape(-1)
        size = differences.numel()
        features[i, :size] = differences
        features[i, size] = right
        features[i, size + 1 : size + 181] = current.T.reshape(-1)
    return features, torch.stack([example[-1] for example in examples])


def hierarchical_batch(examples):
    paths, extras, _, _, labels = zip(*examples)
    lengths = torch.tensor([len(history) for history in paths])
    return (
        torch.cat(paths),
        torch.cat(extras),
        lengths,
        torch.stack(labels),
    )


class HierarchicalLSTM(nn.Module):
    """Encode each past pitch, then the chronological sequence of pitch embeddings."""

    def __init__(self):
        super().__init__()
        self.pitch_lstm = nn.LSTM(3, 64, batch_first=True)
        self.pitch_fc = nn.Linear(64 + 5, 64)
        self.seq_lstm = nn.LSTM(64, 128, batch_first=True)
        self.output_fc = nn.Linear(128, 1)

    def forward(self, paths, extras, lengths):
        _, (hidden, _) = self.pitch_lstm(paths)
        embeddings = self.pitch_fc(torch.cat((hidden[-1], extras), dim=1))
        sequences = pad_sequence(embeddings.split(lengths.tolist()), batch_first=True)
        states, _ = self.seq_lstm(sequences)
        last = states[torch.arange(len(lengths), device=states.device), lengths - 1]
        return self.output_fc(last)
