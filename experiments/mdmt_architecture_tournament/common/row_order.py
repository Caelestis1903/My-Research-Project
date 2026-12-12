"""Exact epoch permutations and compatibility row-order hashes."""

import hashlib

import numpy as np


def epoch_permutation(length, seed, epoch):
    if epoch < 1:
        raise ValueError("Epoch numbering starts at one")
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, 1, 1, epoch])))
    return generator.permutation(length)


def epoch_row_order_hash(ordered_ids):
    return hashlib.sha256(np.ascontiguousarray(ordered_ids, dtype="<i8")).hexdigest()
