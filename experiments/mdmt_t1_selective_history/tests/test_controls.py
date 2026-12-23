import gzip
import json

import numpy as np
import pytest

from experiments.mdmt_t1_selective_history.controls import (
    ActionReader, ActionWriter, EMPTY_PREFIX, allocate, canonical, row_digest, sha256,
)


U = np.asarray([[1, 1], [1, 1], [1, 0]], dtype=bool)
A = np.asarray([[1, 0], [1, 1], [0, 0]], dtype=bool)
DOMAINS = np.repeat(np.arange(3), 13)


def cfg(arm="G", source_hash="source"):
    return dict(profile="ML_A00", seed=2022, arm=arm, h=.25, signal="bce", steps_per_epoch=2,
                epochs=4, source_config_hash=source_hash, config_hash="control")


@pytest.mark.parametrize("arm", ["G", "D", "GB", "L", "T"])
def test_allocation_invariants_and_private_randomness(arm):
    np.random.seed(812)
    before = np.random.get_state()
    allocated, audit = allocate(U, A, DOMAINS, cfg(arm), 4, 7)
    replay, replay_audit = allocate(U, A, DOMAINS, cfg(arm), 4, 7)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert np.array_equal(allocated, replay)
    assert np.array_equal(audit["changed"], replay_audit["changed"])
    assert not np.any(allocated & ~U[DOMAINS])
    assert allocated.sum() == A[DOMAINS].sum()
    for m in range(3):
        mask = U[DOMAINS].sum(axis=1) == m
        assert np.array_equal(np.bincount(allocated[mask].sum(axis=1), minlength=3),
                              np.bincount(A[DOMAINS][mask].sum(axis=1), minlength=3))
    if arm == "D":
        assert np.array_equal(allocated.sum(axis=1), A[DOMAINS].sum(axis=1))
    if arm in ("L", "T"):
        assert np.array_equal(allocated, A[DOMAINS]) and not audit["changed"].any()
    if arm in ("G", "GB"):
        assert audit["changed"].any()


def test_ineligible_action_is_rejected():
    bad = A.copy()
    bad[2, 1] = True
    with pytest.raises(ValueError, match="eligibility"):
        allocate(U, bad, DOMAINS, cfg(), 4, 7)


def record(step):
    B = 3
    return dict(arm="P", profile="ML_A00", seed=2022, h=.25, signal="bce", config_hash="source",
                source_config_hash="source", epoch=4, step=step, B=B, order_hash="order",
                batch_row_id_digest=row_digest(np.arange(B, dtype=np.int64)), n_d=[1, 1, 1],
                u=U.flatten().astype(int).tolist(), a=A.flatten().astype(int).tolist(),
                row_modes=[1, 0, 1, 1], action_slots=3)


def write_tape(path, records):
    writer = ActionWriter(path, cfg("P"))
    for item in records:
        writer.append(item)
    prefix = writer.prefix
    writer.close()
    return prefix


def take(reader, step=7, order="order", rows=None):
    if rows is None:
        rows = np.arange(3, dtype=np.int64)
    return reader.take(4, step, 3, order, row_digest(rows), [1, 1, 1])


def test_action_tape_prefix_and_no_ahead_reading(tmp_path):
    path = tmp_path / "actions.gz"
    prefix = write_tape(path, [record(7), record(8)])
    reader = ActionReader(path, cfg())
    assert reader.prefix == EMPTY_PREFIX
    u, a = take(reader)
    assert np.array_equal(u, U) and np.array_equal(a, A)
    assert reader.prefix != prefix
    take(reader, 8)
    assert reader.prefix == prefix
    reader.require_end()
    reader.close()
    with pytest.raises(FileExistsError):
        ActionWriter(path, cfg("P"))


@pytest.mark.parametrize("failure", ["wrong_source", "wrong_rows", "wrong_order", "future_step", "truncated", "extra", "corrupt_future"])
def test_tape_rejects_wrong_identity_order_and_corruption(tmp_path, failure):
    path = tmp_path / "actions.gz"
    prefix = write_tape(path, [record(7), record(8)] if failure != "truncated" else [record(7)])
    with gzip.open(path, "rt") as stream:
        records = [json.loads(line) for line in stream]
    first_prefix = records[0]["prefix_digest"]
    if failure in ("extra", "corrupt_future"):
        if failure == "extra":
            records.append(records[-1])
        else:
            records[-1]["prefix_digest"] = "0" * 64
        with gzip.open(path, "wb") as stream:
            for item in records:
                stream.write(canonical(item) + b"\n")
    reader = ActionReader(path, cfg(source_hash="other" if failure == "wrong_source" else "source"))
    assert reader.prefix == EMPTY_PREFIX
    if failure in ("truncated", "extra", "corrupt_future"):
        # The first record must be accepted even when a later record is invalid.
        u, a = take(reader)
        assert np.array_equal(u, U) and np.array_equal(a, A)
        assert reader.prefix == first_prefix and reader.last_step == 7
        if failure == "extra":
            u, a = take(reader, 8)
            assert np.array_equal(u, U) and np.array_equal(a, A)
            assert reader.prefix == prefix and reader.last_step == 8
            with pytest.raises(ValueError, match="extra or repeated records"):
                reader.require_end()
        else:
            message = "Missing source action at step 8" if failure == "truncated" else "digest mismatch at step 8"
            with pytest.raises(ValueError, match=message):
                take(reader, 8)
            assert reader.prefix == first_prefix and reader.last_step == 7
    else:
        with pytest.raises(ValueError):
            if failure == "wrong_order":
                take(reader, order="other")
            elif failure == "wrong_rows":
                take(reader, rows=np.arange(1, 4, dtype=np.int64))
            elif failure == "future_step":
                take(reader, 8)
            else:
                take(reader)
        assert reader.prefix == EMPTY_PREFIX and reader.last_step == 6
    reader.close()
