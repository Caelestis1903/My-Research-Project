"""Validation readouts and scalar routing summaries in frozen row order."""
import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from experiments.kuairand_diagnosis_20261205 import train as baseline

from .models import routed_forward


class RouteMoments:
    def __init__(self, y, domain, previous):
        self.y = y
        self.domain = domain
        self.previous = previous
        self.current = np.empty((len(y), 2, 6), dtype=np.float32) if previous is None else previous
        self.logits = np.empty((len(y), 2), dtype=np.float32)
        self.counts = np.zeros(3, dtype=np.int64)
        self.sums = np.zeros((3, 2, 6))
        self.squares = np.zeros_like(self.sums)
        self.entropies = np.zeros((3, 2))
        self.changes = np.zeros_like(self.sums)
        self.domain_correct = 0

    def add(self, offset, weights, domain_prediction, task_logits):
        end = offset + len(weights)
        domain = self.domain[offset:end]
        self.domain_correct += np.count_nonzero(domain_prediction == domain)
        self.logits[offset:end] = task_logits
        for d in range(3):
            mask = domain == d
            values = weights[mask].astype(np.float64)
            self.counts[d] += len(values)
            self.sums[d] += values.sum(axis=0)
            self.squares[d] += np.square(values).sum(axis=0)
            logs = np.log(np.maximum(values, np.finfo(np.float64).tiny))
            self.entropies[d] -= (values * logs).sum(axis=(0, 2))
            if self.previous is not None:
                self.changes[d] += np.abs(values - self.previous[offset:end][mask]).sum(axis=0)
        # Each successive batch compares the same row slots before replacing them.
        self.current[offset:end] = weights

    def finish(self):
        if np.any(self.counts <= 0) or self.counts.sum() != len(self.y):
            raise ValueError("Incomplete Validation routing coverage")
        counts = self.counts[:, None, None]
        mean = self.sums / counts
        sd = np.sqrt(np.maximum(self.squares / counts - np.square(mean), 0))
        entropy = self.entropies / self.counts[:, None]
        changes = self.changes / counts
        cells = {}
        for d in range(3):
            for t in range(2):
                probabilities = mean[d, t]
                cells[f"d{d}t{t}"] = dict(
                    rows=int(self.counts[d]), probability_mean=probabilities.tolist(),
                    probability_sd=sd[d, t].tolist(), entropy_mean=float(entropy[d, t]),
                    shared_mass=float(probabilities[:4].sum()), domain_residual_mass=float(probabilities[4]),
                    task_residual_mass=float(probabilities[5]),
                    adjacent_mean_absolute_change=(None if self.previous is None
                                                   else changes[d, t].tolist()),
                    adjacent_mean_absolute_change_over_gates=(None if self.previous is None
                                                              else float(changes[d, t].mean())),
                )
        population_change = None if self.previous is None else float(self.changes.sum() / (len(self.y) * 12))
        return dict(cells=cells, adjacent_mean_absolute_change=population_change,
                    auxiliary_domain_accuracy=self.domain_correct / len(self.y),
                    auxiliary_task_pooled_auc=[float(roc_auc_score(self.y[:, t], self.logits[:, t]))
                                               for t in range(2)])


@torch.inference_mode()
def evaluate(model, shadow_model, bundle, config, device, previous):
    if config["anchor_source"] is None:
        values = baseline.evaluate(model, bundle, baseline.A1, config, device)
        return values, None, None

    was_training = model.training
    model.eval()
    rows = len(bundle.val_y)
    predictions = np.empty((rows, 2), dtype=np.float32)
    moments = RouteMoments(bundle.val_y, bundle.val_x[:, -1], previous)
    try:
        for start in range(0, rows, config["eval_batch_size"]):
            end = min(start + config["eval_batch_size"], rows)
            x = torch.as_tensor(bundle.val_x[start:end].copy(), device=device)
            output, domain_logits, task_logits, weights = routed_forward(
                model, shadow_model, x.T, config["anchor_source"], diagnostics=True,
            )
            predictions[start:end] = output.cpu().numpy()
            moments.add(start, weights.cpu().numpy(), domain_logits.argmax(dim=1).cpu().numpy(),
                        task_logits.cpu().numpy())
    finally:
        model.train(was_training)

    values = baseline.metrics(bundle.val_y, predictions, bundle.val_x[:, -1])
    for d in range(3):
        for t in range(2):
            cell = f"d{d}t{t}"
            values[f"{cell}_n"] = values.pop(f"{cell}_count")
            values[f"{cell}_positives"] = values.pop(f"{cell}_positive")
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Validation metrics require all six finite cells")
    return values, moments.finish(), moments.current
