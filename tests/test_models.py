import numpy as np
import torch

from saberseminar.pitch_features import pitch_trajectories, prepare_pitches
from saberseminar.pitch_models import (
    HierarchicalLSTM,
    PriorPitches,
    difference_batch,
    hierarchical_batch,
)


def test_difference_layout_and_hierarchy_padding(raw_pitches):
    pitches = prepare_pitches(raw_pitches)
    dataset = PriorPitches(pitches, pitch_trajectories(pitches))
    first, later = dataset[0], dataset[3]
    features, labels = difference_batch([first, later])
    for i, (history, _, current, right, target) in enumerate([first, later]):
        expected = torch.cat(
            [(current - h).T.flatten() for h in history]
            + [right[None], current.T.flatten()]
        )
        torch.testing.assert_close(features[i, : len(expected)], expected)
        assert features[i, len(expected) :].count_nonzero() == 0
        assert labels[i] == target
    torch.manual_seed(42)
    model = HierarchicalLSTM().eval()
    with torch.inference_mode():
        single = model(*hierarchical_batch([first])[:-1])
        mixed = model(*hierarchical_batch([first, later])[:-1])
    np.testing.assert_allclose(single.numpy(), mixed[:1].numpy(), atol=1e-6)
