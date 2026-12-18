"""Aggregate the same FP32 sigmoid predictions under the fixed EXP093 diagnostics."""
import math
import warnings

import numpy as np
import sklearn
from sklearn.metrics import log_loss, roc_auc_score


EPS64 = float(np.finfo(np.float64).eps)
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))


def mean_defined(values):
    values = list(values)
    return float(np.mean(values)) if values and None not in values else None


def probability_bce(y, p):
    # EXP088 uses a floor on the logarithms, including exact sigmoid endpoints.
    with np.errstate(divide="ignore"):
        return -(y * np.maximum(np.log(p), -100)
                 + (1 - y) * np.maximum(np.log1p(-p), -100))


def cell_stats(y, p, loss, *, require_two_classes=False):
    n = len(y)
    positive = int(y.sum())
    defined = 0 < positive < n
    return {
        "n": n, "positive": positive,
        "positive_rate": positive / n if n else None,
        "auc": float(roc_auc_score(y, p)) if defined else None,
        "logloss": float(loss.mean()) if n and (defined or not require_two_classes) else None,
    }


def subset_stats(y, p, loss, mask, native, *, require_two_classes=False):
    if mask.all():
        # Common D/T/E and fully seen supports can reuse the native AUC and loss.
        result = {k: native[k] for k in ("n", "positive", "positive_rate", "auc", "logloss")}
        if require_two_classes and result["auc"] is None:
            result["logloss"] = None
        return result
    return cell_stats(y[mask], p[mask], loss[mask], require_two_classes=require_two_classes)


def calibration(y, p, train_rate):
    # Bins are [0,.1), ...,[.9,1], including exact 1 in the final bin.
    n = len(y)
    if not n:
        return {"train_positive_rate": float(train_rate), "bins": []}
    bin_id = np.minimum((p * 10).astype(np.int64), 9)
    count = np.bincount(bin_id, minlength=10)
    probability = np.bincount(bin_id, weights=p, minlength=10)
    positives = np.bincount(bin_id, weights=y, minlength=10)
    bins = [
        {"bin": i, "n": int(c), "mean_prediction": float(q / c) if c else None,
         "positive_rate": float(k / c) if c else None, "positive": int(k)}
        for i, (c, q, k) in enumerate(zip(count, probability, positives))
    ]
    prevalence = float(y.mean(dtype=np.float64))
    prediction = float(p.mean())
    return {
        "train_positive_rate": float(train_rate),
        "mean_prediction": prediction,
        "prediction_minus_rate": prediction - prevalence,
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(np.abs(probability - positives).sum() / n),
        "below_0_01": int(np.count_nonzero(p < .01)),
        "above_0_99": int(np.count_nonzero(p > .99)),
        "train_rate_constant_logloss": float(probability_bce(prevalence, float(train_rate))),
        "bins": bins,
    }


def loss_2d(y, p, binary_logloss, binary_sklearn):
    """Use the official list path, alongside independent pinned/legacy formulas."""
    q = np.clip(p, EPS64, 1 - EPS64)
    row_sum = p.sum(axis=1)
    formula_161 = float(-(y * np.log(q)).sum(axis=1).mean())
    r = q / q.sum(axis=1, keepdims=True)
    formula_122 = float(-(y * np.log(r)).sum(axis=1).mean())
    official = None
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            official = float(log_loss(y.tolist(), p.tolist()))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    combination_counts = np.bincount(
        (2*y[:, 0] + y[:, 1]).astype(np.int64), minlength=4
    )
    paths = {
        "exp088_binary": binary_logloss,
        "sklearn_binary_1d": binary_sklearn,
        "sklearn_1_6_1_2d_list": official,
        "formula_1_6_1": formula_161,
        "formula_1_2_2": formula_122,
    }
    return {
        "n": len(y), **paths,
        "minus_exp088_binary": {k: v - binary_logloss if v is not None else None
                                 for k, v in paths.items() if k != "exp088_binary"},
        "actual_minus_formula_1_6_1": official - formula_161 if official is not None else None,
        "formula_1_2_2_minus_1_6_1": formula_122 - formula_161,
        "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught],
        "exception": error,
        "row_sum": {
            "min": float(row_sum.min()), "max": float(row_sum.max()),
            "mean": float(row_sum.mean()), "sd": float(row_sum.std()),
            "histogram_0_to_2_width_0_1": np.histogram(row_sum, bins=np.linspace(0, 2, 21))[0].tolist(),
            "not_close_to_one": int(np.count_nonzero(~np.isclose(row_sum, 1))),
        },
        "label_combinations": dict(zip(("00", "01", "10", "11"), combination_counts.tolist())),
    }


def diagnostics(y, p, metadata):
    """Consume domain-indexed arrays and pre-aligned masks, producing JSON aggregates."""
    if len(y) != 3 or len(p) != 3 or len(metadata) != 3:
        raise ValueError("Expected three physical domains")
    domains = []
    native = {}
    all_y, all_p = [], []
    method_keys = ("exp088_binary", "sklearn_binary_1d", "sklearn_1_6_1_2d_list",
                   "formula_1_6_1", "formula_1_2_2")
    for d, (labels, probabilities, meta) in enumerate(zip(y, p, metadata)):
        labels = np.asarray(labels)
        raw = np.asarray(probabilities)
        if (labels.shape != raw.shape or labels.ndim != 2 or labels.shape[1] != 2
                or not len(labels) or not np.all((labels == 0) | (labels == 1))
                or not np.all((raw >= 0) & (raw <= 1))):
            raise ValueError(f"Invalid prediction/label matrix in domain {d}")
        probabilities = np.asarray(raw, dtype=np.float64)
        loss = probability_bce(labels, probabilities)
        support = {}
        common = {}
        cells = []
        for t in range(2):
            yt, pt, lt = labels[:, t], probabilities[:, t], loss[:, t]
            cell = cell_stats(yt, pt, lt)
            cell["sklearn_binary_1d"] = float(log_loss(yt, pt, labels=[0, 1]))
            cell["sklearn_minus_exp088"] = cell["sklearn_binary_1d"] - cell["logloss"]
            cell["calibration"] = calibration(yt, pt, meta["train_positive_rate"][t])
            cells.append(cell)
            native[f"d{d}t{t}"] = cell
            for name, mask in meta["support"].items():
                support.setdefault(name, []).append(subset_stats(yt, pt, lt, mask, cell))
            for neighbor, masks in meta["common"].items():
                events = masks["events"]
                equal = events & masks["same_labels"][:, t]
                event_stats = subset_stats(yt, pt, lt, events, cell, require_two_classes=True)
                matching_stats = (event_stats if np.array_equal(events, equal)
                                  else subset_stats(yt, pt, lt, equal, cell, require_two_classes=True))
                common.setdefault(neighbor, []).append({
                    "events": event_stats, "same_labels": matching_stats,
                    "label_mismatch_count": event_stats["n"] - matching_stats["n"],
                })
        domains.append({
            "d": d, "probability_dtype": str(raw.dtype), "label_dtype": str(labels.dtype),
            "support": support, "common": common, "coverage": meta.get("coverage", {}),
            "scoring": loss_2d(labels, probabilities, float(loss.mean()),
                               mean_defined(c["sklearn_binary_1d"] for c in cells)),
        })
        all_y.append(labels)
        all_p.append(probabilities)
    total = sum(len(labels) for labels in all_y)
    weighted_exp088 = math.fsum(
        dom["scoring"]["exp088_binary"] * dom["scoring"]["n"] for dom in domains
    ) / total
    weighted_sklearn = math.fsum(
        dom["scoring"]["sklearn_binary_1d"] * dom["scoring"]["n"] for dom in domains
    ) / total
    pooled_y, pooled_p = np.concatenate(all_y), np.concatenate(all_p)
    pooled_task_losses = [float(log_loss(pooled_y[:, task], pooled_p[:, task], labels=[0, 1]))
                          for task in range(2)]
    pooled = loss_2d(pooled_y, pooled_p, weighted_exp088, mean_defined(pooled_task_losses))
    pooled["sklearn_binary_1d_tasks"] = pooled_task_losses
    pooled["sklearn_binary_1d_weighted_domain_mean"] = weighted_sklearn
    pooled["sklearn_binary_1d_minus_weighted_domain_mean"] = pooled["sklearn_binary_1d"] - weighted_sklearn
    domain_mean = {
        key: mean_defined(dom["scoring"][key] for dom in domains)
        for key in method_keys
    }
    domain_mean["minus_exp088_binary"] = {
        key: domain_mean[key] - domain_mean["exp088_binary"] if domain_mean[key] is not None else None
        for key in method_keys if key != "exp088_binary"
    }
    domain_mean["actual_minus_formula_1_6_1"] = (
        domain_mean["sklearn_1_6_1_2d_list"] - domain_mean["formula_1_6_1"]
        if domain_mean["sklearn_1_6_1_2d_list"] is not None else None
    )
    domain_mean["formula_1_2_2_minus_1_6_1"] = (
        domain_mean["formula_1_2_2"] - domain_mean["formula_1_6_1"]
    )
    return {
        "methods": {
            "sklearn_version": sklearn.__version__,
            "sklearn_probability_dtype": "float64", "sklearn_eps": EPS64,
            "exp088_probability_dtype": "float64", "exp088_log_floor": -100,
            "formula_1_6_1": "-mean_i sum_t y_it log(q_it); q=clip(p,eps64,1-eps64)",
            "formula_1_2_2": "-mean_i sum_t y_it log(q_it/sum_t q_it)",
            "probability_source": "same FP32 sigmoid output",
        },
        "native": native,
        "macro": {metric: mean_defined(c[metric] for c in native.values())
                  for metric in ("auc", "logloss")},
        "domains": domains, "scoring_domain_mean": domain_mean, "scoring_pooled": pooled,
    }
