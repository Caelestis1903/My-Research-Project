"""Replay the earliest full-precision online Macro AUC maximum."""

import math


def select_online(epoch_rows):
    best_auc = -math.inf
    selected = None
    for epoch, record in enumerate(epoch_rows, start=1):
        auc = record["online"]["macro_auc"]
        if record["epoch"] != epoch or not math.isfinite(auc) or not 0 <= auc <= 1:
            raise ValueError("Online selection requires finite, ordered epoch records")
        if auc > best_auc:
            selected, best_auc = epoch, auc
    if selected is None:
        raise ValueError("Online selection requires at least one epoch")
    return selected
