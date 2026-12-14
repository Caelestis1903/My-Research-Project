"""Natural-support rank AUC and historical probability LogLoss."""

import numpy as np
from scipy.stats import rankdata


def _binary_metrics(labels, probabilities):
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("An eligible score group lacks one of the two classes")
    ranks = rankdata(probabilities, method="average")
    auc = (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    with np.errstate(divide="ignore"):
        positive_log = np.maximum(np.log(probabilities), -100)
        negative_log = np.maximum(np.log1p(-probabilities), -100)
    return float(auc), float(-np.where(labels == 1, positive_log, negative_log).mean())


def evaluate_cells(y, p, domain, valid_mask):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    domain = np.asarray(domain)
    mask = np.asarray(valid_mask, dtype=bool)
    if (y.ndim != 2 or y.shape[1] != 2 or p.shape != y.shape or mask.shape != y.shape
        or domain.shape != (len(y),) or not np.isin(domain, (0, 1, 2)).all()):
        raise ValueError("Invalid evaluation shape or domain IDs")
    if (not np.isin(y[mask], (0, 1)).all()
        or not np.all((p[mask] >= 0) & (p[mask] <= 1))):
        raise ValueError("Invalid eligible labels or sigmoid probabilities")

    metrics = {}
    cells = {}
    for d in range(3):
        for t in range(2):
            eligible = (domain == d) & mask[:, t]
            rows = int(eligible.sum())
            auc, logloss = _binary_metrics(y[eligible, t], p[eligible, t]) if rows else (None, None)
            metrics[f"d{d}t{t}_auc"] = auc
            metrics[f"d{d}t{t}_logloss"] = logloss
            if rows:
                cells[d, t] = (auc, logloss, rows)

    for name, groups in (
        ("macro", list(cells.values())),
        *((f"d{d}", [v for (cd, _), v in cells.items() if cd == d]) for d in range(3)),
        *((f"t{t}", [v for (_, ct), v in cells.items() if ct == t]) for t in range(2)),
    ):
        auc, logloss, _ = np.asarray(groups).mean(axis=0)
        metrics[f"{name}_auc"] = float(auc)
        metrics[f"{name}_logloss"] = float(logloss)
    aucs, losses, weights = np.asarray(list(cells.values())).T
    metrics["traffic_auc"] = float(np.average(aucs, weights=weights))
    metrics["traffic_logloss"] = float(np.average(losses, weights=weights))

    pooled_auc, pooled_loss = [], []
    for task in range(2):
        keep = mask[:, task]
        auc, logloss = _binary_metrics(y[keep, task], p[keep, task])
        metrics[f"task{task}_pooled_auc"] = auc
        metrics[f"task{task}_pooled_logloss"] = logloss
        pooled_auc.append(auc)
        pooled_loss.append(logloss)
    metrics["pooled_task_mean_auc"] = float(np.mean(pooled_auc))
    metrics["pooled_logloss"] = float(np.average(pooled_loss, weights=mask.sum(axis=0)))
    return metrics
