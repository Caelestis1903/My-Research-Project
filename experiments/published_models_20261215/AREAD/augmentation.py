"""Train item alignment and AREAD popularity-based counterfactual draws."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import Batch
from ..MGOE._cache import array_hash, file_hash
from ..MGOE.graph_keys import KR_FILES, KR_ROOT, kuairand_keys, read_positions
from .model import DOMAINS

EXPECTED_DONOR_ROWS = {"movielens": (201, 70), "kuairand": (157, 3466)}
RULES = {
    "movielens": (12 / 25, 1.5, "exposure_count <= 4"),
    "kuairand": (23 / 30, 1.0, "smoothed_popularity < 0.05"),
}


@dataclass(frozen=True)
class TrainItems:
    values: np.ndarray
    identity: dict

    def verify(self, rows):
        if (rows.dtype != np.int64 or rows.shape != self.values.shape
                or array_hash(rows) != self.identity["ordered_rows_sha256"]
                or array_hash(self.values) != self.identity["ordered_items_sha256"]):
            raise ValueError("AREAD actual item keys differ from the ordered Train rows")


def source_stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def verify_movielens_items(items, encoded, vocab_size):
    if (np.any(encoded <= 0) or np.any(encoded >= vocab_size)
            or np.any(encoded != np.floor(encoded))):
        raise ValueError("AREAD MovieLens Train item coding is outside the frozen vocabulary")
    ids, inverse = np.unique(items, return_inverse=True)
    mapped = np.empty(len(ids), dtype=np.int64)
    mapped[inverse] = encoded
    if (len(ids) != vocab_size - 1 or len(np.unique(mapped)) != len(ids)
            or not np.array_equal(mapped[inverse], encoded)):
        raise ValueError("AREAD MovieLens raw and encoded Train items are not in bijection")


def resolve_train_items(population, data_path, graph_source=None):
    """Recover actual items on the audited ordered Train positions."""
    dataset = population.manifest["dataset"]
    encoded, _, rows = population._arrays("train")
    if (rows.dtype != np.int64 or rows.ndim != 1 or not len(rows)
            or rows[0] < 0 or np.any(rows[1:] <= rows[:-1])):
        raise ValueError("AREAD requires increasing int64 Train positions")

    paths = [Path(data_path)]
    if dataset == "kuairand":
        root = KR_ROOT if graph_source is None else Path(graph_source)
        paths.extend(root / file for file in KR_FILES)
    elif dataset != "movielens":
        raise ValueError(f"Unsupported AREAD item source {dataset!r}")
    before = {path: source_stamp(path) for path in paths}
    hashes = {str(path): file_hash(path) for path in paths}
    if hashes[str(paths[0])] != population.identity["raw_sha256"]:
        raise ValueError("AREAD item identity source differs from the frozen processed CSV")

    if dataset == "movielens":
        table = read_positions(paths[0], rows, usecols=["movie_id"], dtype=np.int64)
        items = table["movie_id"].to_numpy(dtype=np.int64, copy=True)
        if items.shape != rows.shape:
            raise ValueError("AREAD MovieLens Train item positions are incomplete")
        schema = population.features
        verify_movielens_items(items, encoded[:, schema["columns"].index("movie_id")],
                               schema["vocab_sizes"]["movie_id"])
        projection = {"kind": "MovieLens CSV movie_id at Train positions",
                      "verified_raw_encoded_bijection": True}
    else:
        keys, receipts, total = kuairand_keys(paths[0], paths[1:], {"train": rows})
        items = keys["train___graph_item"].copy()
        projection = {"kind": "KuaiRand ordered P3 Train projection",
                      "raw_join_rows": total, **receipts["train"]}
    if before != {path: source_stamp(path) for path in paths}:
        raise RuntimeError("AREAD source files changed during Train item projection")
    if items.dtype != np.int64 or items.shape != rows.shape or (items < 0).any():
        raise ValueError("AREAD recovered invalid actual item IDs")

    items.setflags(write=False)
    return TrainItems(items, {
        "version": 1,
        "dataset": dataset,
        "role": "train",
        "rows": len(rows),
        "ordered_rows_sha256": array_hash(rows),
        "ordered_items_sha256": array_hash(items),
        "frozen_split_row_fingerprint": population.identity["split_row_fingerprints"]["train"],
        "source_sha256": hashes,
        "projection": projection,
    })


def substream(route_seed, stream_id, domain=None):
    entropy = [route_seed, stream_id] if domain is None else [route_seed, stream_id, domain]
    return np.random.default_rng(np.random.SeedSequence(entropy))


@dataclass(frozen=True)
class Counterfactual:
    source: np.ndarray
    recipient: np.ndarray
    receipt: dict

    def for_domain(self, domain):
        return self.source[self.recipient == domain]


def counterfactual_draws(dataset, rows, domains, labels, items, route_seed, stream_id,
                         *, fraction, expected_support=None):
    items.verify(rows)
    if domains.shape != rows.shape or labels.shape != rows.shape:
        raise ValueError("AREAD requires a single aligned Train task label and domain per item")
    if not np.isin(domains, range(DOMAINS)).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("AREAD augmentation requires three domain IDs and binary labels")

    minor_fraction, margin, predicate = RULES[dataset]
    counts = np.bincount(domains, minlength=DOMAINS)
    order = np.lexsort((np.arange(DOMAINS), counts))
    recipients = order[:int(np.floor(DOMAINS * minor_fraction + 0.5))]
    threshold = counts[recipients[-1]]
    donors = order[len(recipients):]
    donors = donors[counts[donors] > margin * threshold]
    if not len(donors) or (counts == 0).any():
        raise ValueError(f"AREAD missing donor or recipient Train domains on {dataset}")

    _, inverse = np.unique(items.values, return_inverse=True)
    exposures = np.bincount(inverse)
    positives = np.bincount(inverse, weights=labels)
    popularity = (positives + 1) / (exposures + 2)
    cold = exposures <= 4 if dataset == "movielens" else popularity < 0.05
    support = np.flatnonzero((labels == 1) & cold[inverse] & np.isin(domains, donors))
    if not len(support) or (expected_support is not None and len(support) != expected_support):
        raise ValueError(f"AREAD {dataset} has {len(support)} eligible donor rows, "
                         f"expected {expected_support if expected_support is not None else 'nonzero'}")
    draw_count = int(np.floor(fraction * len(rows)))
    weights = 1 / popularity[inverse[support]]
    weights /= weights.sum(dtype=np.float64)
    recipient_weights = np.maximum(100, (counts[recipients].sum() + draw_count)
                                   / len(recipients) - counts[recipients])
    logits = recipient_weights / np.quantile(recipient_weights, 0.3)
    recipient_probabilities = np.exp(logits - logits.max())
    recipient_probabilities /= recipient_probabilities.sum(dtype=np.float64)
    rng = substream(route_seed, stream_id)
    source = rng.choice(support, size=draw_count, replace=True, p=weights)
    recipient = rng.choice(recipients, size=draw_count, replace=True, p=recipient_probabilities)

    sampled_rows, multiplicities = np.unique(rows[source], return_counts=True)
    quantiles = (0, 0.25, 0.5, 0.75, 0.95, 1)
    support_by_domain = {}
    for domain in donors:
        domain_support = support[domains[support] == domain]
        support_by_domain[str(domain)] = {
            "rows": len(domain_support),
            "unique_items": len(np.unique(items.values[domain_support])),
        }
    receipt = {
        "stream_entropy": [route_seed, stream_id],
        "item_identity_sha256": items.identity["ordered_items_sha256"],
        "item_eligibility": predicate,
        "minor_fraction": minor_fraction,
        "minor_threshold": int(threshold),
        "donor_strict_margin": margin,
        "natural_domain_counts": counts.tolist(),
        "donor_domains": donors.tolist(),
        "recipient_domains": recipients.tolist(),
        "recipient_probabilities": {str(d): float(p)
                                    for d, p in zip(recipients, recipient_probabilities, strict=True)},
        "eligible_donor_rows": len(support),
        "eligible_donor_unique_items": len(np.unique(items.values[support])),
        "eligible_donors_by_domain": support_by_domain,
        "generated_draws": draw_count,
        "realized_recipient_counts": np.bincount(recipient, minlength=DOMAINS).tolist(),
        "unique_sampled_original_rows": len(sampled_rows),
        "unique_sampled_actual_items": len(np.unique(items.values[source])),
        "multiplicity_max": int(multiplicities.max()) if draw_count else 0,
        "multiplicity_mean": float(multiplicities.mean()) if draw_count else 0.0,
        "multiplicity_quantiles": {str(q): float(value) for q, value in
                                   zip(quantiles, np.quantile(multiplicities, quantiles), strict=True)}
        if draw_count else {},
        "ordered_source_recipient_sha256": array_hash(np.column_stack((rows[source], recipient))),
    }
    source.setflags(write=False)
    recipient.setflags(write=False)
    return Counterfactual(source, recipient, receipt)


def augmented_batch(train, task, domain_column, domain, positions, device):
    source = train.batch(torch.from_numpy(positions), device, task)
    routed = torch.full_like(source.domain, domain)
    return Batch({**source.x, domain_column: routed}, source.y, routed, source.rows)
