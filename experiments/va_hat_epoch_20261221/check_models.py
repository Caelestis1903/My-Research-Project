"""Metadata and tiny CPU fixtures for the approved baseline worker implementation."""
import hashlib
import json
import math
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

try:
    from . import baseline_worker as b
    from . import data_adapter as data
except ImportError:
    import baseline_worker as b
    import data_adapter as data

from experiments.published_models_20261215.AREAD import training as aread_training
from experiments.published_models_20261215.AREAD.augmentation import TrainItems, array_hash
from experiments.published_models_20261215.AREAD.model import MASK_SHAPES, canonical_mask
from experiments.published_models_20261215.data import Packed, audited_data, exp068

CPU = torch.device("cpu")


def check_archive():
    entries = [
        *[("MPT-Rec", "kuairand", seed, .001, "primary", 10) for seed in (2022, 2023, 2025, 2026)],
        *[("MPT-Rec", "movielens", seed, .001, "primary", 10) for seed in range(2022, 2027)],
        *[("SDSP", "kuairand", seed, .001, "primary", 20) for seed in (2022, 2024, 2025)],
        ("AREAD", "kuairand", 2026, .0005, "primary", 20),
        ("HiNet", "kuairand", 2022, .0001, "screen", 20),
        *[("MPT-Rec", ds, 2022, .0001, "screen", 10) for ds in ("movielens", "kuairand")],
    ]
    for model, ds, seed, lr, role, cap in entries:
        job = dict(model=model, dataset=ds, seed=seed, lr=lr, role=role, original_cap=cap)
        original = b.archive(job)
        cache = data.find_cache(ds, original["data_identity"], original["population"]["features"])
        assert all((cache / f"{prefix}_{field}.npy").is_file()
                   for prefix in ("train", "val") for field in ("x", "y", "row_ids"))
        # A synthetic copy of the archival validation events must compare
        # exactly through all available prefix fields and its selected hash.
        curve = exp068.cpu_copy(original["curve"])
        for event in curve:
            event["state_sha256"] = ["synthetic"]
        if original["state_sha256"] is not None:
            curve[original["fit"]["best_epoch"] - 1]["state_sha256"] = original["state_sha256"]
        parity = b.prefix_parity(original, curve, original["native_events"], original["builds"]["members"])
        assert parity["exact"]
        curve[0]["metrics"]["macro_auc"] += 1e-6
        parity = b.prefix_parity(original, curve, original["native_events"], original["builds"]["members"])
        assert not parity["exact"] and parity["earliest_epoch_difference"] == 1
    return len(entries)


def tiny_data():
    columns = list(audited_data.MOVIELENS_COLUMNS)
    sparse = list(audited_data.MOVIELENS_SPARSE_COLUMNS)
    features = dict(dataset="movielens", columns=columns, sparse_columns=sparse, dense_columns=["age"],
                    domain_column="domain_indicator",
                    vocab_sizes={name: 3 if name == "domain_indicator" else 8 for name in sparse})
    counts = [8, 8, 16]
    domains = np.repeat(np.arange(3), counts)
    ids = np.arange(len(domains), dtype=np.int64)
    x = np.column_stack([domains if name == "domain_indicator" else ids / len(ids)
                         if name == "age" else ids % 7 + 1 for name in columns]).astype(np.float32)
    y = np.column_stack([ids % 2, (ids // 2) % 2]).astype(np.float32)
    pop = SimpleNamespace(features=features, manifest={"dataset": "movielens"},
                          identity={"train_domain_counts": counts})
    return pop, Packed(features, (x, y, ids)), (x, y, ids)


def check_fit_role_guard(pop, arrays):
    identity = dict(array_hashes={"train_x": audited_data.array_hash(arrays[0]),
                                  "train_y": audited_data.array_hash(arrays[1])},
                    split_rows={"train": len(arrays[0])},
                    split_row_id_hashes={"train": audited_data.row_ids_hash(arrays[2])},
                    split_row_fingerprints={"train": audited_data.split_row_fingerprint(*arrays)})
    data.verify_arrays("train", arrays, identity, pop.features)
    corrupted = (arrays[0].copy(), arrays[1], arrays[2])
    corrupted[0][0, 0] += 1
    try:
        data.verify_arrays("train", corrupted, identity, pop.features)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Changed array accepted")
    empty = data.FitPopulation.__new__(data.FitPopulation)
    empty._fit = {"train": arrays}
    try:
        empty._arrays("test")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Fit adapter allowed held-out role")


def check_restore(name, members, pop, train, config, masks=None):
    hashes = b.model_hashes(members)
    routes = [dict(route=m.route, domain=m.domain, task=m.task, route_seed=m.seed) for m in members]
    snapshot = tuple(m.snapshot() for m in members)
    buffers = tuple(b.nonpersistent(m) for m in members)
    payload = dict(key="synthetic", cap=60, epoch=1, model=name, dataset="movielens",
                   seed=2022, lr=.001, config=config, source_sha256="fixture",
                   data_identity=pop.identity, features=pop.features, routes=routes,
                   validation={"macro_auc": .5}, state_sha256=hashes,
                   selected_masks=masks, selected_states=snapshot, nonpersistent=buffers)
    receipt = {k: v for k, v in payload.items()
               if k not in ("epoch", "selected_states", "nonpersistent", "features")}
    receipt.update(role="primary", selected_epoch=1, payload_sha256=b.payload_digest(payload),
                   selected_steps=[s["steps"] for s in snapshot],
                   nonpersistent_sha256=[b.payload_digest(buf) for buf in buffers])
    restored = pickle.loads(pickle.dumps(payload))
    assert b.verify_payload(receipt, restored)
    scoring = b.restore_scoring_members(receipt, restored, pop, train, CPU)
    assert b.model_hashes(scoring) == hashes
    if name == "AREAD":
        assert all(all(plan is not None for plan in m.model._dispatch) for m in scoring)
    first_weight = next(v for v in restored["selected_states"][0]["model"].values()
                        if v.is_floating_point())
    first_weight.reshape(-1)[0] = first_weight.reshape(-1)[0] + 1
    try:
        b.verify_payload(receipt, restored)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Altered state accepted")


def check_mpt(pop, train):
    name = "MPT-Rec"
    model = b.module_for(name)
    config = dict(b.base_config(name, "movielens", model), batch_size=4)
    assert config["max_epochs"] == 10
    members = b.r.build_members(model, config, pop, train, 2022, .001, CPU, Path("."))
    for member in members:
        rows = member.positions(train)
        first_state = member.generator.get_state().clone()
        digest = b.order_evidence(member, train, rows, dict(config, shuffle=True))
        assert torch.equal(first_state, member.generator.get_state())
        actual = hashlib.sha256()
        for batch in b.r.batches(member, train, rows, 4, CPU, shuffle=True):
            actual.update(batch.rows.numpy().tobytes())
        assert actual.hexdigest() == digest
        for epoch in (1, 10, 11):
            batch = train.batch(rows[:4], CPU)
            loss = member.model.training_loss(batch, member.model(batch), epoch=epoch, batch_index=2)
            expected = 2 / (1 + math.exp(-10 * (2 + (epoch - 1) * 4) / (10 * 4))) - 1
            assert math.isclose(float(loss["grl_coefficient"]), expected, abs_tol=1e-7)
        record = b.r.train_epoch(member, train, rows, config, CPU, 1)
        assert record["rows"] == len(rows)
    check_restore(name, members, pop, train, config)


def check_hinet(pop, train):
    name = "HiNet"
    module = b.module_for(name)
    config = dict(b.base_config(name, "movielens", module), batch_size=8)
    members = b.r.build_members(module, config, pop, train, 2022, .001, CPU, Path("."))
    record = b.r.train_epoch(members[0], train, slice(None), config, CPU, 1)
    assert record["labels"] == train.y.numel()
    check_restore(name, members, pop, train, config)


def check_sdsp(pop, train):
    name = "SDSP"
    module = b.module_for(name)
    config = dict(b.base_config(name, "movielens", module), batch_size=8, warmup_epochs=1)
    members = b.sdsp.build_members(config, pop, train, 2022, .001, CPU, Path("."))
    scores = {f"d{d}t{t}_auc": .5 for d in range(3) for t in range(2)}
    scores["macro_auc"] = .5
    for member in members:
        member.model.set_mask([[0, 2], [1], [1, 2]])
        record = b.sdsp.train_epoch(member, train, config, CPU, 1)
        assert record["rows"] == len(train.y)
        scoring = member.model.mask_sets()
        b.sdsp.after_validation(member, scores, CPU)
        assert member.model.mask_sets() == scoring
    tracker = b.r.Selection()
    tracker.update(1, scores, members)
    tracker.update(2, scores, members)
    assert tracker.best["epoch"] == 1 and tracker.bad == 1
    check_restore(name, members, pop, train, config, [m.model.mask_sets() for m in members])


def check_aread(pop, train, arrays):
    name = "AREAD"
    module = b.module_for(name)
    config = dict(b.base_config(name, "movielens", module), batch_size=4)
    members = b.r.build_members(module, config, pop, train, 2022, .001, CPU, Path("."))
    rows = arrays[2]
    items = TrainItems(rows.copy(), dict(ordered_rows_sha256=array_hash(rows),
                                        ordered_items_sha256=array_hash(rows)))
    session = b.aread.Dispatch()
    with b.aread.installed(session):
        for member in members:
            member.model.native, _ = aread_training.create_native(member, train, config, "movielens",
                                                                  items, check_support=False)
            mask = tuple(np.zeros(shape, dtype=bool) for shape in MASK_SHAPES)
            mask[1][0, 0] = True
            mask[2][0, 0] = True
            member.model.install_masks([canonical_mask(mask)] * 3)
            state = member.snapshot()
            assert "aread_native" in state
            member.restore(state)
            assert b.payload_digest(state["aread_native"]) == b.payload_digest(member.model.native.snapshot())
        check_restore(name, members, pop, train, config)


def check_wrapper(pop, train):
    """Exercise the real budget loop on tiny tensors and a constant Val score."""
    model = b.module_for("HiNet")
    config = dict(b.base_config("HiNet", "movielens", model),
                  batch_size=8, max_epochs=1, min_epochs=1, patience=1)
    population = SimpleNamespace(**vars(pop), cost={}, packed=lambda: (train, train))

    def evaluate(members, packed, batch_size, device, *, coverage=False):
        return {"macro_auc": .5}, {"members": [{"seconds": 0., "accelerator_seconds": 0.}
                                               for _ in members], "metrics_seconds": 0.}

    def emit(path, record):
        with path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    with tempfile.TemporaryDirectory() as directory, patch.object(b.r, "evaluate", evaluate), \
            patch.object(b.r, "emit", emit):
        directory = Path(directory)
        log = directory / "reference.jsonl"
        chosen, members, summary = b.r.fit(model, config, population, train, train, 2022,
                                           .001, CPU, directory, log)
        records = [json.loads(line) for line in log.open()]
        old = dict(model="HiNet", dataset="movielens", seed=2022, lr=.001, config=config,
                   population={}, data_identity=pop.identity, backend={}, source={"sha256": "synthetic"},
                   fit=summary, builds=next(e for e in records if e["event"] == "model_setup"),
                   curve=[e for e in records if e["event"] == "validation"],
                   state_sha256=[exp068.state_digest(state["model"]) for state in chosen["state"]],
                   native_events=[], candidate_order=[.001], candidate_index=0,
                   selection_sha256="synthetic", freeze_sha256="synthetic", events_sha256="synthetic",
                   receipt_sha256="synthetic", selection_path="synthetic")
        del chosen, members
        job = dict(key="synthetic", kind="baseline", role="primary", reuse=False)
        with patch.object(b, "archive", return_value=old), \
                patch.object(b, "FitPopulation", return_value=population), \
                patch.object(b, "verify_backend", return_value={}), \
                patch.object(b, "historical_reuse", return_value=None), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=0), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=0):
            receipt, payload = b.run(job, 51, directory / "attempt", CPU)
        assert receipt["prefix_verified"]
        assert receipt["cap"] == 51 and receipt["schedule_horizon"] == 1
        assert receipt["selected_epoch"] == 1 and receipt["last_epoch"] == 2
        assert receipt["stop_reason"] == "patience"
        assert b.verify_payload(receipt, payload)


def main():
    torch.set_num_threads(1)
    count = check_archive()
    pop, packed, arrays = tiny_data()
    check_fit_role_guard(pop, arrays)
    check_mpt(pop, packed)
    check_hinet(pop, packed)
    check_sdsp(pop, packed)
    check_aread(pop, packed, arrays)
    check_wrapper(pop, packed)
    print(f"PASS: {count} canonical archive identities, fit role guard, prefix comparison, CPU model state round trips")


if __name__ == "__main__":
    main()
