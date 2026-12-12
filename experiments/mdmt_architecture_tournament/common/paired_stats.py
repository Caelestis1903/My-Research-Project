"""Equal-weight paired summaries for the five registered seeds."""

from decimal import Decimal
from math import isfinite, sqrt
from statistics import mean, stdev

from .config import SEEDS

# Two-sided 95% Student t interval with five paired observations.
_T_CRITICAL = 2.7764451051977987


def _full_panel(values):
    if values.keys() != set(SEEDS) or any(
        type(value) not in (int, float) or not isfinite(value)
        for value in values.values()
    ):
        raise ValueError("A paired endpoint requires one finite value for each registered seed")
    return {seed: Decimal(str(values[seed])) for seed in SEEDS}


def panel_mean(values):
    return mean(_full_panel(values).values())


def compare(left, right):
    """Summarize left minus right for finite seed-to-value mappings."""
    left = _full_panel(left)
    right = _full_panel(right)
    deltas = {seed: left[seed] - right[seed] for seed in SEEDS}
    paired_mean = float(mean(deltas.values()))
    sample_sd = float(stdev(deltas.values()))
    half_width = _T_CRITICAL * sample_sd / sqrt(len(SEEDS))
    return {
        "left_mean": float(mean(left.values())),
        "right_mean": float(mean(right.values())),
        "left_by_seed": {seed: float(left[seed]) for seed in SEEDS},
        "right_by_seed": {seed: float(right[seed]) for seed in SEEDS},
        "deltas": {seed: float(deltas[seed]) for seed in SEEDS},
        "mean_delta": paired_mean,
        "sample_sd": sample_sd,
        "ci95_low": paired_mean - half_width,
        "ci95_high": paired_mean + half_width,
        "wins": sum(delta > 0 for delta in deltas.values()),
        "leave_one_out": {
            seed: float(mean(value for other, value in deltas.items() if other != seed))
            for seed in SEEDS
        },
    }
