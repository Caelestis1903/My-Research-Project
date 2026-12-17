"""Group the selected MGOE model's label-free Validation predictions."""

import resource
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from experiments.published_models_20261215.runner import Clock, batches


def logloss(labels, probabilities):
    # Use the same probability BCE log floor as the formal EXP068 metrics.
    probabilities = np.asarray(probabilities, dtype=np.float64)
    with np.errstate(divide="ignore"):
        positive = labels * np.maximum(np.log(probabilities), -100)
        negative = (1 - labels) * np.maximum(np.log1p(-probabilities), -100)
    return float(-(positive + negative).mean())


def score(labels, probabilities):
    n = len(labels)
    positive = int(labels.sum())
    return dict(n=n, positive=positive, negative=n - positive,
                positive_rate=positive / n if n else None,
                mean_probability=float(probabilities.mean()) if n else None,
                auc=float(roc_auc_score(labels, probabilities)) if 0 < positive < n else None,
                logloss=logloss(labels, probabilities) if n else None)


@torch.no_grad()
def validation_diagnostics(members, weights, train, validation, *, batch_size, device):
    start = time.perf_counter()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    readout, boundaries = {}, {}
    member_costs = []
    time_column = validation.sparse_columns.index("__graph_time")
    for member, selected in zip(members, weights, strict=True):
        clock = Clock(device)
        member.model.load_state_dict(selected)
        member.model.eval()
        rows = member.positions(validation)
        chunks = []
        for batch in batches(member, validation, rows, batch_size, device, labels=False):
            logits, base, seen, count = member.model(batch, diagnostics=True)
            chunks.append((logits.float().sigmoid(), base.float().sigmoid(), seen, count > 0))
        p, q, seen, frequent = (torch.cat(values).cpu().numpy() for values in zip(*chunks))
        member_costs.append(dict(route=member.route, rows=len(rows), forwards=len(chunks), **clock.finish()))
        if len(p) != len(rows) or not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise RuntimeError("Invalid MGOE Validation diagnostic predictions")
        last_train_time = member.model.graph_receipt["versions"][-1]["last_event_time"]
        validation_times = validation.sparse[rows, time_column]
        before = int((validation_times < last_train_time).sum())
        tied = int((validation_times == last_train_time).sum())
        labels = validation.y[rows].numpy()
        train_rates = train.y[member.positions(train)].double().mean(dim=0).tolist()
        tasks = {}
        for task, rate in enumerate(train_rates):
            y, pred = labels[:, task], p[:, task]
            uncorrected = score(y, q[:, task])
            entry = dict(
                users={"seen": score(y[seen], pred[seen]), "cold": score(y[~seen], pred[~seen])},
                uncorrected={key: uncorrected[key] for key in ("auc", "logloss")},
                train_positive_rate=rate,
                train_rate_logloss=logloss(y, rate),
            )
            if task == 1:
                entry["frequency"] = dict(zero=score(y[~frequent], pred[~frequent]),
                                          positive=score(y[frequent], pred[frequent]))
            tasks[f"task{task}"] = entry
        domain = f"d{member.domain}"
        readout[domain] = tasks
        boundaries[domain] = dict(last_train_time=last_train_time, before=before, tied=tied,
                                  after=len(rows) - before - tied)
    return dict(domains=readout, time_boundary=boundaries, cost=dict(
        seconds=time.perf_counter() - start, members=member_costs,
        accelerator_seconds=sum(cost["accelerator_seconds"] for cost in member_costs),
        accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
        accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0,
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    ))
