from math import sqrt

import pytest

from common.config import SEEDS
from common.paired_stats import compare


def test_five_seed_signed_paired_statistics():
    left = dict(zip(SEEDS, [0.69, 0.7, 0.71, 0.72, 0.73], strict=True))
    right = dict.fromkeys(SEEDS, 0.7)
    result = compare(left, right)
    assert result["deltas"] == dict(zip(SEEDS, [-0.01, 0, 0.01, 0.02, 0.03], strict=True))
    assert result["mean_delta"] == 0.01
    assert result["wins"] == 3
    assert result["sample_sd"] == pytest.approx(sqrt(0.00025))
    assert result["ci95_low"] == pytest.approx(-0.0096324316147756)
    assert result["ci95_high"] == pytest.approx(0.0296324316147756)
    assert result["leave_one_out"][2022] == 0.015
    assert result["leave_one_out"][2026] == 0.005


@pytest.mark.parametrize("invalid", [
    {seed: 0.7 for seed in SEEDS[:-1]},
    {**dict.fromkeys(SEEDS, 0.7), 2027: 0.8},
    {**dict.fromkeys(SEEDS, 0.7), 2026: float("nan")},
])
def test_rejects_nonregistered_or_nonfinite_panel(invalid):
    with pytest.raises(ValueError, match="one finite value"):
        compare(dict.fromkeys(SEEDS, 0.7), invalid)
