import numpy as np
import pytest

from saberseminar.evaluation.study import classification_metrics


def test_threshold_ties_and_confusion_counts():
    metrics = classification_metrics(
        [1, 1, 1, 0, 0, 0, 0, 0], [0.9, 0.8, 0.5, 0.7, 0.51, 0.5, 0.2, 0.1]
    )
    assert [metrics[k] for k in ("tp", "fn", "tn", "fp")] == [2, 1, 3, 2]
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(3 / 5)
    assert metrics["accuracy"] == pytest.approx(5 / 8)
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 3 / 5) / 2)
    assert metrics["precision"] == pytest.approx(1 / 2)
    assert metrics["f1"] == pytest.approx(4 / 7)


def test_undefined_metrics_for_all_negative_sample():
    metrics = classification_metrics([0, 0], [0.1, 0.5])
    assert metrics["specificity"] == 1
    for name in ("sensitivity", "roc_auc", "precision", "f1", "average_precision"):
        assert np.isnan(metrics[name])
