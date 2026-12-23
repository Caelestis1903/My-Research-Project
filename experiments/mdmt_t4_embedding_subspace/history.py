"""Prior-only field summaries and sparse-table visit history for T4."""
from hashlib import sha256
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

BETA = 2 ** (-1 / 5)
SAMPLE_BATCHES = {"ML_A00": (1, 5, 9, 13, 17), "KR_R5": (1, 393, 785, 1177, 1569)}


class VisitInfo(NamedTuple):
    indices: torch.Tensor
    counts: torch.Tensor
    mapped: torch.Tensor
    frequency: torch.Tensor


def source_vjp(logits, y, embedding, masks, width):
    """Six ordered output-cell VJPs, summed over ALL input rows.

    This differentiates the existing supervised graph only to its embedding
    output. The original mean BCE passed to backward is left intact.
    """
    size = len(embedding)
    losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    support = masks.sum(dim=1).repeat_interleave(2)
    result = []
    for d in range(3):
        for t in range(2):
            cell = (losses[:, t] * masks[d]).sum() / (2 * size)
            (gradient,) = torch.autograd.grad(cell, embedding, retain_graph=True, create_graph=False)
            result.append((-2 * size * gradient[:, :width].sum(dim=0)).reshape(-1, 16).detach())
            del gradient
    return torch.stack(result), support.to(torch.float32)


class History:
    def __init__(self, config, device, bundle):
        self.device = torch.device(device)
        self.profile = config["profile"]
        self.fields = config["non_domain_width"] // 16
        features = bundle.features
        self.field_names = tuple(name for name in features.sparse_columns if name != features.domain_column)
        if len(self.field_names) != self.fields:
            raise ValueError("Unexpected non-domain field layout")
        columns = tuple(features.columns.index(name) for name in self.field_names)
        sizes = tuple(features.vocab_sizes[name] for name in self.field_names)
        self.column_ids = columns
        self.table_sizes = sizes
        offsets = np.cumsum((0, *sizes), dtype=np.int64)
        self.columns = torch.tensor(columns, device=device, dtype=torch.long)
        self.sizes = torch.tensor(sizes, device=device, dtype=torch.long)
        self.offsets = torch.as_tensor(offsets[:-1].copy(), device=device)
        self.field_ends = torch.as_tensor(offsets[1:].copy() - 1, device=device)
        self.oov = features.oov_index
        self.padding = torch.full_like(self.sizes, -1)
        self.mapping_verified = False
        self.nrows = int(offsets[-1])
        # A final sentinel represents excluded rows and never becomes eligible.
        self.visits = torch.zeros(self.nrows + 1, device=device, dtype=torch.uint8)
        frequency = np.zeros(self.nrows + 1, dtype=np.int64)
        for start, end, column, size in zip(offsets[:-1], offsets[1:], columns, sizes, strict=True):
            values = np.asarray(bundle.train_x[:, column], dtype=np.int64)
            valid = (values >= 0) & (values < size)
            frequency[start:end] = np.bincount(values[valid], minlength=size)
        self.frequency = torch.as_tensor(frequency, device=device)
        self.M = torch.zeros((6, self.fields, 16), device=device, dtype=torch.float32)
        self.A = torch.zeros((6, self.fields), device=device, dtype=torch.float32)
        self.N = torch.zeros(6, device=device, dtype=torch.float32)
        self.H = torch.zeros((self.fields, 16), device=device, dtype=torch.float32)
        self.J = torch.zeros(self.fields, device=device, dtype=torch.float32)
        self.A_global = torch.zeros_like(self.J)
        self.nonempty = torch.zeros(6, device=device, dtype=torch.long)
        self.last = torch.zeros_like(self.nonempty)
        self.clock = 0
        self.backup = config["t4_arm"].startswith("B") or (
            config["t4_arm"] == "L" and str(config.get("t4_source", "")).startswith("B"))

    def sampled(self, batch):
        return batch in SAMPLE_BATCHES[self.profile]

    def ready(self):
        return ((self.nonempty >= 4) & (self.N >= 8) & ((self.clock - self.last) <= 10)).all()

    def verify_mapping(self, model):
        if self.mapping_verified:
            return
        padding = []
        for field, (name, column, size) in enumerate(zip(self.field_names, self.column_ids,
                                                         self.table_sizes, strict=True)):
            table = model.embedding.embed_dict[str(column)]
            if model.field_slices[name] != (16 * field, 16 * (field + 1)) or tuple(table.weight.shape) != (size, 16):
                raise ValueError(f"Unexpected T4 table mapping for {name}")
            padding.append(-1 if table.padding_idx is None else table.padding_idx)
        self.padding.copy_(torch.tensor(padding, device=self.device, dtype=torch.long))
        self.mapping_verified = True

    @torch.no_grad()
    def lookup(self, x):
        raw = x.index_select(1, self.columns)
        ids = raw.long()
        mapped = (ids >= 0) & (ids < self.sizes) & (ids != self.oov) & (ids != self.padding) & (ids == raw)
        indices = torch.where(mapped, ids + self.offsets, self.nrows)
        return VisitInfo(indices, self.visits[indices], mapped, self.frequency[indices])

    @torch.no_grad()
    def commit(self, visits, X=None, support=None, displacement=None, *, step):
        """Called once following successful optimizer and shadow updates.

        Duplicate IDs have a single hit regardless of row multiplicity. The
        returned per-field threshold arrivals are for diagnostics only.
        """
        if X is not None:
            if self.backup and displacement is None:
                raise ValueError("Missing post-update displacement for B history")
            torch._assert_async(torch.isfinite(X).all(), "Non-finite T4 source proxy")
            torch._assert_async(torch.isfinite(support).all(), "Non-finite T4 support")
            if self.backup:
                torch._assert_async(torch.isfinite(displacement).all(), "Non-finite T4 displacement")
        hits = torch.zeros_like(self.visits)
        hits.index_fill_(0, visits.indices.reshape(-1), 1)
        hits[-1] = 0
        transitions = torch.stack((hits * (self.visits == 0), hits * (self.visits == 1)))
        cumulative = transitions.cumsum(dim=1)[:, self.field_ends]
        arrivals = torch.diff(cumulative, dim=1, prepend=torch.zeros_like(cumulative[:, :1]))
        self.visits.add_(hits).clamp_max_(2)
        if X is not None:
            self.clock += 1
            self.M.mul_(BETA).add_(X, alpha=1 - BETA)
            self.A.mul_(BETA).add_(X.norm(dim=-1), alpha=1 - BETA)
            self.N.mul_(BETA).add_(support, alpha=1 - BETA)
            nonempty = support > 0
            self.nonempty.add_(nonempty)
            self.last.copy_(torch.where(nonempty, self.clock, self.last))
            if self.backup:
                self.H.mul_(BETA).add_(displacement, alpha=1 - BETA)
                self.J.mul_(BETA).add_(displacement.norm(dim=-1), alpha=1 - BETA)
                self.A_global.mul_(BETA).add_(X.sum(dim=0).norm(dim=-1), alpha=1 - BETA)
            torch._assert_async(torch.isfinite(self.M).all() & torch.isfinite(self.A).all()
                                & torch.isfinite(self.N).all() & torch.isfinite(self.H).all()
                                & torch.isfinite(self.J).all() & torch.isfinite(self.A_global).all(),
                                "Non-finite T4 committed history")
        return arrivals

    def digest(self):
        """Deterministic CPU receipt for committed state, at epoch boundaries."""
        digest = sha256(f"T4|{self.profile}|{self.clock}|{self.field_names}|{self.backup}".encode())
        for name in ("M", "A", "N", "H", "J", "A_global", "nonempty", "last", "visits"):
            value = getattr(self, name).detach().cpu().contiguous()
            digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}".encode())
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()
