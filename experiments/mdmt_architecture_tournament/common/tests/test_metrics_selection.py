import numpy as np
import pytest

from common.metrics import evaluate_cells
from common.selection import select_online


def test_five_cells_traffic_pooled_and_logloss():
    domains = np.repeat([0, 1, 2], [2, 4, 2])
    y = np.tile([[0, 0], [1, 1]], (4, 1))
    p = np.array([[1, np.nan], [0, np.nan], [0, 0], [1, 1],
                  [0, 0], [1, 1], [0.5, 0], [0.5, 1]])
    mask = np.ones(y.shape, dtype=bool)
    mask[domains == 0, 1] = False
    scores = evaluate_cells(y, p, domains, mask)
    assert scores["d0t0_auc"] == 0
    assert scores["d0t0_logloss"] == 100
    assert scores["d0t1_auc"] is None and scores["d0t1_logloss"] is None
    assert scores["d2t0_auc"] == 0.5
    assert scores["d2t0_logloss"] == pytest.approx(np.log(2))
    assert scores["macro_auc"] == pytest.approx(3.5 / 5)
    assert scores["traffic_auc"] == pytest.approx(11 / 14)
    assert scores["task1_pooled_auc"] == scores["t1_auc"] == 1
    assert scores["pooled_logloss"] == scores["traffic_logloss"]
    assert scores["pooled_task_mean_auc"] == (scores["task0_pooled_auc"] + 1) / 2


def test_eligible_cell_requires_both_classes():
    y = np.zeros((3, 2))
    with pytest.raises(ValueError, match="two classes"):
        evaluate_cells(y, np.full(y.shape, 0.5), np.arange(3), np.ones_like(y, dtype=bool))


def test_earliest_unrounded_online_max_and_order():
    rows = [{"epoch": i, "online": {"macro_auc": score}, "ema": {"macro_auc": 1 - score}}
            for i, score in enumerate([0.60000001, 0.60000002, 0.60000002], start=1)]
    assert select_online(rows) == 2
    with pytest.raises(ValueError, match="ordered"):
        select_online(rows[1:])
