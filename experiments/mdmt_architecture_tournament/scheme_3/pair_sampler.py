"""Fit-relative pair pools and independent natural calibration sampling."""

from dataclasses import dataclass

import numpy as np
import torch

from common.model_api import Batch

PAIR_K = 16
CALIBRATION_BATCH = 128
CELLS = tuple((d, t) for t in range(2) for d in range(3))


def cell_name(domain, task):
    return f"d{domain}t{task}"


@dataclass
class TrainingState:
    pools: dict
    seen: dict


@dataclass
class CellStep:
    anchor_counts: tuple[int, int]
    pool_counts: tuple[int, int]
    anchor_rows: tuple[torch.Tensor, torch.Tensor]


@dataclass
class Step:
    cells: tuple[CellStep, ...]
    added: Batch
    trunk_rows: torch.Tensor
    output_rows: torch.Tensor
    calibration_rows: torch.Tensor
    calibration_groups: tuple[torch.Tensor, ...]
    calibration_labels: torch.Tensor
    calibration_cell_ids: torch.Tensor
    scores: tuple[torch.Tensor, ...] = ()


def prepare_training(fit, dataset_spec, valid_cells):
    domain_column = dataset_spec["columns"].index(dataset_spec["domain_column"])
    domains = fit.x[fit.indices, domain_column].astype(np.int64)
    labels = fit.y[fit.indices]
    pools = {}
    counts = {}
    for d, t in CELLS:
        if valid_cells[d, t]:
            key = cell_name(d, t)
            domain_rows = np.flatnonzero(domains == d)
            target = labels[domain_rows, t]
            pools[key] = tuple(domain_rows[target == y] for y in (0, 1))
            counts[key] = [len(pool) for pool in pools[key]]
            if not all(counts[key]):
                raise ValueError(f"Fitting cell {key} requires both label classes")
    masses = (np.bincount(domains, minlength=3) / len(domains)).tolist()
    seen = {key: tuple(np.zeros(len(pool), dtype=bool) for pool in pair)
            for key, pair in pools.items()}
    return TrainingState(pools, seen), {"domain_mass": masses, "class_counts": counts}


def _rng(seed, namespace, *position):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, namespace, *position])))


def prepare_step(state, batch, step_context, fetch_fit_batch):
    seed = step_context["seed"]
    epoch = step_context["epoch"]
    update = step_context["optimizer_step"]
    domains = np.asarray(step_context["domain_cpu"])
    labels = np.asarray(step_context["y_cpu"])
    valid = np.asarray(step_context["valid_mask_cpu"])
    size = len(domains)
    calibration = (np.arange(size, dtype=np.int64) if size <= CALIBRATION_BATCH else
                   np.sort(_rng(seed, 3, epoch, update).choice(size, CALIBRATION_BATCH, replace=False)))
    cal_domains, cal_valid, cal_y = domains[calibration], valid[calibration], labels[calibration]

    added, trunk_rows, output_rows, anchor_rows, cal_groups, cal_labels, cal_ids = (
        [] for _ in range(7)
    )
    counts = []
    next_added = size
    for d, t in CELLS:
        key = cell_name(d, t)
        if key not in state.pools:
            continue
        rows = np.flatnonzero((domains == d) & valid[:, t])
        target = labels[rows, t]
        anchors = tuple(np.flatnonzero(target == y) for y in (0, 1))
        anchor_rows.extend(anchors)
        used = (not len(rows) or bool(len(anchors[1])), not len(rows) or bool(len(anchors[0])))
        pool_counts = tuple(PAIR_K if use else 0 for use in used)
        rng = _rng(seed, 2, 3 * t + d, epoch, update)
        for pool, seen, use in zip(state.pools[key], state.seen[key], used, strict=True):
            draw = rng.choice(len(pool), PAIR_K, replace=len(pool) < PAIR_K)
            if use:
                seen[draw] = True
                added.append(pool[draw])
        extra = sum(pool_counts)
        trunk_rows.append(np.concatenate((rows, np.arange(next_added, next_added + extra))))
        output_rows.append(2 * rows + t)
        next_added += extra
        cal_group = np.flatnonzero((cal_domains == d) & cal_valid[:, t])
        cal_groups.append(cal_group)
        cal_labels.append(cal_y[cal_group, t])
        cal_ids.append(np.full(len(cal_group), len(counts), dtype=np.int64))
        counts.append((tuple(len(group) for group in anchors), pool_counts))

    def transfer(array):
        return torch.from_numpy(array).to(batch.x.device, non_blocking=True)

    index_groups = [*anchor_rows, *cal_groups, np.concatenate(trunk_rows), np.concatenate(output_rows),
                    calibration, np.concatenate(cal_ids)]
    packed = transfer(np.concatenate(index_groups)).split([len(rows) for rows in index_groups])
    count = len(counts)
    cells = tuple(
        CellStep(anchors, pools, packed[2 * i:2 * i + 2])
        for i, (anchors, pools) in enumerate(counts)
    )
    ranking_rows, output, cal_rows, cal_cell_ids = packed[-4:]
    step_context["scheme_3"] = Step(
        cells, fetch_fit_batch(np.concatenate(added)), ranking_rows, output, cal_rows,
        packed[2 * count:3 * count], transfer(np.concatenate(cal_labels)), cal_cell_ids,
    )
