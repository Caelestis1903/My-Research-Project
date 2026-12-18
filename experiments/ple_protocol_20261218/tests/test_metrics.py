import json
import math

import numpy as np
import pytest
from sklearn.metrics import log_loss

from experiments.ple_protocol_20261218.metrics import EPS64, diagnostics, probability_bce


def example():
    labels = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    probabilities = np.array([[.2, .3], [.8, .4], [.6, .7], [.1, .7]], dtype=np.float32)
    events = np.array([True, True, True, False])
    same = np.array([[True, True], [True, False], [True, True], [False, False]])
    metadata = {
        "support": {"seen": events, "unseen": ~events},
        "common": {
            "A": {"events": events, "same_labels": same},
            "empty": {"events": np.zeros(4, dtype=bool), "same_labels": np.zeros((4, 2), dtype=bool)},
            "single": {"events": np.array([True, False, False, False]),
                       "same_labels": np.array([[True, True], [False, False], [False, False], [False, False]])},
        },
        "train_positive_rate": [.25, .75],
        "coverage": {"seen": 3 / 4},
    }
    return labels, probabilities, metadata


def test_two_dimensional_paths_and_independent_binary():
    y, p, meta = example()
    result = diagnostics([y] * 3, [p] * 3, [meta] * 3)
    # Calculate row terms directly with the original fp32 probabilities cast to floats.
    p00, p01 = map(float, p[0])
    p10, p11 = map(float, p[1])
    p20, p21 = map(float, p[2])
    p30, p31 = map(float, p[3])
    direct = -(math.log(p10) + math.log(p20) + math.log(p21) + math.log(p31)) / 4
    normalized = -(math.log(p10 / (p10 + p11)) + math.log(p20 / (p20 + p21))
                   + math.log(p21 / (p20 + p21)) + math.log(p31 / (p30 + p31))) / 4
    independent = -(math.log(1-p00) + math.log(1-p01) + math.log(p10) + math.log(1-p11)
                    + math.log(p20) + math.log(p21) + math.log(1-p30) + math.log(p31)) / 8
    for scores in [result["domains"][0]["scoring"], result["scoring_pooled"], result["scoring_domain_mean"]]:
        assert scores["formula_1_6_1"] == pytest.approx(direct)
        assert scores["sklearn_1_6_1_2d_list"] == pytest.approx(direct)
        assert scores["formula_1_2_2"] == pytest.approx(normalized)
        assert scores["exp088_binary"] == pytest.approx(independent)
        assert scores["sklearn_binary_1d"] == pytest.approx(independent)
        assert scores["minus_exp088_binary"]["formula_1_2_2"] == pytest.approx(normalized-independent)
    assert result["domains"][0]["scoring"]["warnings"]
    assert result["domains"][0]["scoring"]["label_combinations"] == {"00": 1, "01": 1, "10": 1, "11": 1}
    assert sum(result["domains"][0]["scoring"]["row_sum"]["histogram_0_to_2_width_0_1"]) == 4
    assert result["macro"]["logloss"] == pytest.approx(independent)
    assert result["domains"][0]["coverage"] == {"seen": .75}
    json.dumps(result, allow_nan=False)


def test_exact_endpoints_and_calibration():
    y, p, meta = example()
    p[:, 0] = [0, 1, 0, 1]
    result = diagnostics([y]*3, [p]*3, [meta]*3)
    cell = result["native"]["d0t0"]
    assert cell["logloss"] == 50
    assert cell["sklearn_binary_1d"] == pytest.approx(log_loss(y[:, 0], p[:, 0].astype(np.float64)))
    assert cell["sklearn_binary_1d"] == pytest.approx(-(math.log(1-EPS64)+math.log(EPS64))/2)
    cal = cell["calibration"]
    assert cal["mean_prediction"] == .5
    assert cal["prediction_minus_rate"] == 0
    assert cal["brier"] == .5
    assert cal["ece"] == .5
    assert cal["below_0_01"] == cal["above_0_99"] == 2
    assert cal["bins"][0]["n"] == cal["bins"][9]["n"] == 2
    assert cal["bins"][0]["positive_rate"] == .5
    assert cal["bins"][5]["n"] == 0
    assert cal["bins"][5]["mean_prediction"] is None
    assert cal["train_rate_constant_logloss"] == pytest.approx(-.5*(math.log(.25)+math.log(.75)))


def test_common_label_masks_and_undefined_cells():
    y, p, meta = example()
    result = diagnostics([y]*3, [p]*3, [meta]*3)
    domain = result["domains"][0]
    event, matching = domain["common"]["A"][1]["events"], domain["common"]["A"][1]["same_labels"]
    assert domain["common"]["A"][1]["label_mismatch_count"] == 1
    assert event["n"] == 3 and event["positive"] == 1
    assert matching["n"] == 2 and matching["positive"] == 1
    expect = probability_bce(y[[0, 2], 1], p[[0, 2], 1].astype(np.float64)).mean()
    assert matching["logloss"] == pytest.approx(expect)
    for key, n in (("empty", 0), ("single", 1)):
        stats = domain["common"][key][0]["same_labels"]
        assert stats["n"] == n and stats["positive"] == 0
        assert stats["auc"] is None and stats["logloss"] is None
        assert stats["positive_rate"] == (0 if n else None)
    # Seen/unseen support reports the defined one-class BCE and undefined AUC.
    assert domain["support"]["unseen"][0]["logloss"] is not None
    assert domain["support"]["unseen"][0]["auc"] is None


def test_weighted_pooled_bce_different_population_sizes():
    y, p, meta = example()
    y1, p1 = np.tile(y, (2, 1)), np.tile(p, (2, 1))
    p1[:] = .5
    meta1 = {**meta, "support": {}, "common": {}}
    result = diagnostics([y, y1, y], [p, p1, p], [meta, meta1, meta])
    d0, d1, d2 = (entry["scoring"]["exp088_binary"] for entry in result["domains"])
    assert result["scoring_pooled"]["exp088_binary"] == pytest.approx((d0+2*d1+d2)/4)
    assert result["scoring_domain_mean"]["exp088_binary"] == pytest.approx((d0+d1+d2)/3)
