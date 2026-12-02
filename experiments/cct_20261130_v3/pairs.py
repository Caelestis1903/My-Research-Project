"""Matched current-batch pair draws and portable ordered row identities."""
import hashlib
from dataclasses import dataclass

import numpy as np
import torch

PAIR_VERSION = "cct-current-cell-iid-v1"


def keyed_rng(version, context, cell, stream):
    key = "|".join(map(str, (version, context["dataset"], context["seed"], context["epoch"],
                             context["global_step"], cell, stream)))
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(seed))


def ordered_ids_hash(ids):
    rows = np.ascontiguousarray(ids, dtype="<i8")
    return hashlib.sha256(f"<i8|{rows.shape}|".encode("ascii") + rows.tobytes()).hexdigest()


@dataclass(frozen=True)
class PairBatch:
    cell: int
    d: int
    t: int
    pos_idx: torch.Tensor
    neg_idx: torch.Tensor
    pos_row_ids: np.ndarray
    neg_row_ids: np.ndarray
    n_pos: int
    n_neg: int

    @property
    def n_cell(self):
        return self.n_pos + self.n_neg

    @property
    def M(self):
        return len(self.pos_row_ids)

    @property
    def row_pairs(self):
        return np.column_stack((self.pos_row_ids, self.neg_row_ids))

    @property
    def pair_hash(self):
        return ordered_ids_hash(self.row_pairs)

    def support(self):
        unique_pairs = len(np.unique(self.row_pairs, axis=0))
        unique_endpoints = len(np.unique(self.row_pairs))
        return dict(pair_hash=self.pair_hash, n_pos=self.n_pos, n_neg=self.n_neg, n_cell=self.n_cell,
                    pair_count=self.M, unique_pairs=unique_pairs, unique_endpoints=unique_endpoints,
                    pair_repeat_rate=1 - unique_pairs / self.M,
                    endpoint_repeat_rate=1 - unique_endpoints / (2 * self.M),
                    unique_positive=len(np.unique(self.pos_row_ids)),
                    unique_negative=len(np.unique(self.neg_row_ids)))


def sample_cell_pairs(x, y, row_ids, context, M):
    domains = x[-1].detach().cpu().numpy()
    labels = y.detach().cpu().numpy()
    rows = np.asarray(row_ids, dtype=np.int64)
    if rows.shape != (len(domains),) or labels.shape != (len(domains), 2):
        raise ValueError("Current pairs require one row identity and two labels per input")
    if not np.isin(domains, (0, 1, 2)).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Current pairs require frozen domains and binary labels")
    pairs = {}
    for d in range(3):
        domain = domains == d
        for t in range(2):
            cell = 2 * d + t
            positive = np.flatnonzero(domain & (labels[:, t] == 1))
            negative = np.flatnonzero(domain & (labels[:, t] == 0))
            if len(positive) and len(negative):
                pos = positive[keyed_rng(PAIR_VERSION, context, cell, "pair_pos").integers(len(positive), size=M)]
                neg = negative[keyed_rng(PAIR_VERSION, context, cell, "pair_neg").integers(len(negative), size=M)]
                pairs[cell] = PairBatch(cell, d, t, torch.as_tensor(pos, device=x.device),
                                        torch.as_tensor(neg, device=x.device), rows[pos], rows[neg],
                                        len(positive), len(negative))
    return pairs


def project_pair_contrasts(projector, x, pairs):
    if not pairs:
        return {}
    endpoints = torch.cat([torch.stack((pair.pos_idx, pair.neg_idx)) for pair in pairs.values()])
    rows, inverse = torch.unique(endpoints, return_inverse=True)
    projected = projector.project_rows(x[:, rows].T)
    return {cell: projected[pos] - projected[neg]
            for cell, (pos, neg) in zip(pairs, inverse.reshape(len(pairs), 2, -1))}
