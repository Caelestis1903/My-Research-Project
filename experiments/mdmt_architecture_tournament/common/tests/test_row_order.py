import hashlib

import numpy as np
import pytest

from common.row_order import epoch_permutation, epoch_row_order_hash
from common.seed_streams import derive_seed


@pytest.mark.parametrize("count,updates,tail", [(1905825, 1862, 161), (2006132, 1960, 116), (800167, 782, 423)])
def test_epoch_order_and_natural_tail(count, updates, tail):
    before = np.random.get_state()
    actual = epoch_permutation(count, 2026, 50)
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026, 1, 1, 1, 50]))).permutation(count)
    assert np.array_equal(actual, expected)
    assert (len(actual) + 1023) // 1024 == updates
    assert len(actual) % 1024 == tail
    assert epoch_row_order_hash(actual) == hashlib.sha256(expected.astype("<i8").tobytes()).hexdigest()
    assert np.array_equal(before[1], np.random.get_state()[1])
    assert before[2:] == np.random.get_state()[2:]


def test_seed_namespace():
    seed = derive_seed("kuairand", "scheme_1", 2022, "init")
    digest = hashlib.sha256(b"mdmt_architecture_tournament|v1|kuairand|scheme_1|2022|init").digest()
    assert seed == int.from_bytes(digest[:8], "little") % (2**63)
    assert seed != derive_seed("kuairand", "scheme_1", 2022, "dropout")
    assert seed != derive_seed("kuairand", "m3_wd", 2022, "init")
