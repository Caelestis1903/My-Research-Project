import pytest

from common.config import SEEDS
from common.paired_stats import compare


def test_five_equal_weight_pairs():
    baseline = dict.fromkeys(SEEDS, 0.5)
    primary = dict(zip(SEEDS, (0.499, 0.503, 0.503, 0.503, 0.502), strict=True))
    comparison = compare(primary, baseline)
    assert comparison["mean_delta"] == 0.002
    assert comparison["deltas"][2022] == -0.001
    assert comparison["wins"] == 4
    assert comparison["leave_one_out"][2022] == 0.00275
    assert comparison["sample_sd"] > 0
    assert comparison["ci95_low"] < comparison["mean_delta"] < comparison["ci95_high"]
    del primary[2022]
    with pytest.raises(ValueError, match="each registered seed"):
        compare(primary, baseline)
