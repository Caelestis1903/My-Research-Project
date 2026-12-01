"""Natural six-cell evaluation and independent exact checkpoint selection."""

import time

import numpy as np
import torch

from experiments.conditional_information_momentum_20261102_v3 import protocol as v3


def metrics(y, predictions, domains, train_counts=None):
    y = np.asarray(y)
    predictions = np.asarray(predictions, dtype=np.float64)
    domains = np.asarray(domains)
    if (y.shape != predictions.shape or y.shape != (len(domains), 2)
            or not np.isin(y, (0, 1)).all() or not np.isin(domains, (0, 1, 2)).all()
            or not np.isfinite(predictions).all() or np.any(predictions < 0) or np.any(predictions > 1)):
        raise ValueError("Malformed six-cell labels, domains or probabilities")
    result = v3.metrics(y, predictions, domains)
    if result["macro_auc"] is None:
        raise ValueError("Six-cell Macro AUC requires both labels in every cell")
    for key in ("auc", "logloss"):
        result[f"traffic_{key}"] = result[f"sample_weighted_cell_{key}"]
        if train_counts is not None:
            weights = np.asarray(train_counts, dtype=np.float64)
            weights /= weights.sum()
            result[f"train_weighted_{key}"] = float(sum(
                weights[d] * result[f"d{d}t{t}_{key}"] / 2
                for d in range(3) for t in range(2)))
    result["traffic_weight_source"] = "split_population"
    return result


@torch.no_grad()
def evaluate(model, x, y, device, batch_size, *, external=False, train_counts=None):
    modes = [(part, part.training) for part in model.modules()]
    rng = v3.rng_state(device)
    started = time.perf_counter()
    model.eval()
    predictions = []
    try:
        for start in range(0, len(y), batch_size):
            # The audited dataset cache is read-only.
            batch = torch.tensor(np.asarray(x[start:start + batch_size]), device=device)
            result = torch.sigmoid(model(batch)) if external else model(batch.T)
            predictions.append(result.detach().cpu().numpy())
        inference_seconds = time.perf_counter() - started
        pred = np.concatenate(predictions)
        result = metrics(y, pred, x[:, -1], train_counts)
        return dict(result, model_hash=v3.state_digest(model.state_dict()),
                    prediction_hash=v3.state_digest(pred)), dict(
            seconds=time.perf_counter() - started, inference_seconds=inference_seconds,
            forwards=len(predictions), rows=len(y))
    finally:
        for part, mode in modes:
            part.training = mode
        v3.restore_rng(rng, device)


def update_selected(selected, readout, epoch, global_step, score):
    current = selected.get(readout)
    if current is None or score["macro_auc"] > current["macro_auc"]:
        selected[readout] = dict(score, selected_epoch=epoch, selected_global_step=global_step)
        return True
    return False


def select_curve(curve, readouts, epochs=50):
    if [row["epoch"] for row in curve] != list(range(1, epochs + 1)):
        raise ValueError("Selection needs every registered Validation epoch in order")
    selected = {}
    for row in curve:
        if set(row["validation"]) != set(readouts):
            raise ValueError("Curve lacks a registered readout")
        for readout in readouts:
            score = row["validation"][readout]
            if not np.isfinite(score["macro_auc"]) or not np.isfinite(score["macro_logloss"]):
                raise ValueError("A Validation readout contains nonfinite metrics")
            for d in range(3):
                for t in range(2):
                    key = f"d{d}t{t}"
                    if not 0 < score[f"{key}_positive"] < score[f"{key}_count"]:
                        raise ValueError("Validation readout lacks complete six-cell support")
            update_selected(selected, readout, row["epoch"], row["global_step"], score)
    return selected
