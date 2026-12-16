"""Focused engineering fixtures for the approved AREAD implementation."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from .. import runner
from ..data import Packed, audited_data, exp068, read_json
from ..MGOE._cache import array_hash, file_hash
from . import CONFIG, CONFIG_PATH, ROUTING, build_model, run, training
from .augmentation import (TrainItems, augmented_batch, counterfactual_draws, resolve_train_items,
                           verify_movielens_items)
from .model import MASK_SHAPES, canonical_mask, mask_receipt, objective


def settings(**overrides):
    return {**deepcopy(CONFIG), **overrides}


def fixture_schema(dataset, *, full_columns=False):
    common = ["user_id", "item_context", "domain_indicator"]
    if dataset == "movielens":
        columns = ["user_id", "movie_id", "age", *common[1:]]
        dense = ["age"]
    else:
        columns = common
        dense = []
    if full_columns:
        columns = list(audited_data.MOVIELENS_COLUMNS if dataset == "movielens"
                       else audited_data.KUAIRAND_FEATURE_COLUMNS)
    vocab = {name: 5 for name in columns if name not in dense}
    vocab["domain_indicator"] = 3
    return dict(dataset=dataset, columns=columns, dense_columns=dense,
                vocab_sizes=vocab, domain_column="domain_indicator")


def fixture_split(schema, counts=(5, 9, 12), row_offset=0):
    domains = np.repeat(np.arange(3), counts)
    indices = np.arange(len(domains))
    x = np.column_stack([
        domains if name == "domain_indicator" else
        indices / len(domains) if name == "age" else
        (indices % 4) + int(name == "movie_id")
        for name in schema["columns"]
    ]).astype(np.float32)
    labels = np.column_stack((indices % 2, (indices // 2) % 2)).astype(np.float32)
    return x, labels, indices.astype(np.int64) + row_offset


def item_fixture(rows, values):
    items = np.asarray(values, dtype=np.int64)
    return TrainItems(items, {"ordered_rows_sha256": array_hash(rows),
                              "ordered_items_sha256": array_hash(items)})


def model_for(schema, config):
    return build_model(schema, num_domains=3, num_tasks=1, config=config, train_data=None)


def raveled_paths(paths):
    raw = tuple(np.zeros(shape, dtype=bool) for shape in MASK_SHAPES)
    for i, j, k in paths:
        raw[1][i, j] = raw[2][j, k] = True
    return canonical_mask(raw)


def reference(model, batch, schema, mask=None):
    """Reference recurrence using individual expert gates and affine transforms."""
    table = model.embedding.weight
    fields = []
    offset = 0
    for name in model.columns:
        if name == "age":
            fields.append(F.linear(batch.x[name][:, None], model.age.weight))
        else:
            fields.append(table[batch.x[name] + offset])
            offset += schema["vocab_sizes"][name]
    u = torch.cat(fields, dim=1)
    domain_vector = fields[model.domain_index]

    def expert(network, value):
        for i in range(0, len(network), 4):
            affine, norm = network[i], network[i + 1]
            value = F.linear(value, affine.weight, affine.bias)
            value = F.batch_norm(value, norm.running_mean, norm.running_var,
                                 norm.weight, norm.bias, False, eps=norm.eps).relu()
        return value

    ids = [list(range(n)) for n in (3, 6, 12)] if mask is None else mask_receipt(mask)["active_expert_ids"]
    group = (torch.zeros_like(domain_vector) if mask is None
             else model.group_embedding.weight[ids[0]].mean(dim=0).expand_as(domain_vector))
    gate_input = torch.cat((domain_vector, group), dim=1)
    base = [expert(expert_net, u) for expert_net in model.mmoe_experts]
    outputs = {}
    for i in ids[0]:
        gates = model.mmoe_gates[i](u).softmax(1)
        outputs[i] = expert(model.towers[0][i], sum(gates[:, j:j + 1] * value
                                                   for j, value in enumerate(base)))
    expected_raw = []
    for level in (1, 2):
        previous = outputs
        outputs = {}
        raw_record = u.new_zeros(MASK_SHAPES[level])
        for i in ids[level]:
            raw = model.tower_gates[level - 1][i](gate_input).softmax(1)
            if mask is not None:
                raw = raw * torch.tensor(mask[level][:, i])
            raw_record[:, i] = raw.mean(0)
            coefficients = raw if mask is None else raw / (raw.sum(1, keepdim=True) + 1e-8)
            mixture = sum(coefficients[:, index:index + 1] * value for index, value in previous.items())
            outputs[i] = expert(model.towers[level][i], mixture)
        expected_raw.append(raw_record)
    cross = u
    for weight, bias in zip(model.cross.weights, model.cross.biases, strict=True):
        cross = cross + (cross @ weight.weight.T) * u + bias
    branches = torch.stack([
        (torch.cat((cross, value), dim=1) @ model.heads[i].weight.T
         + u @ model.linear.weight.T + model.linear.bias).sigmoid()
        for i, value in outputs.items()
    ])
    return branches, expected_raw


@pytest.mark.parametrize("dataset", ["movielens", "kuairand"])
def test_predictor_objective_and_label_free_scatter(dataset):
    torch.manual_seed(5)
    schema = fixture_schema(dataset, full_columns=True)
    model = model_for(schema, settings(dropout=0)).eval()
    packed = Packed(schema, fixture_split(schema))
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm1d):
            layer.running_mean.normal_(std=0.2)
            layer.running_var.uniform_(0.7, 2)
    positions = torch.tensor([13, 0, 4, 10, 9, 25, 5])
    mixed = packed.batch(positions, "cpu", labels=False)
    mask = raveled_paths([(0, 1, 2), (2, 4, 7), (2, 4, 11), (0, 4, 7), (2, 1, 11)])
    masks = [mask, raveled_paths([(1, 3, 9)]), raveled_paths([(0, 0, 1), (2, 5, 8)])]
    model.install_masks(masks)
    h = packed.batch(torch.tensor([0, 1, 2]), "cpu", 0)
    for warmup in (True, False):
        branch, gates = model.branches(h, 0, warmup=warmup, collect_gates=True)
        expected, expected_gates = reference(model, h, schema, None if warmup else mask)
        torch.testing.assert_close(branch, expected)
        for value, ref in zip(gates, expected_gates, strict=True):
            torch.testing.assert_close(value, ref)
        params = [model.embedding.weight, model.linear.weight,
                  *(layer.weight for layer in model.cross.weights)]
        if model.age is not None:
            params.append(model.age.weight)
        for family in (model.mmoe_experts, model.towers):
            params.extend(layer.weight for layer in family.modules()
                          if isinstance(layer, (torch.nn.Linear, torch.nn.BatchNorm1d)))
        explicit_l2 = CONFIG["l2"] * sum(p.square().sum() for p in params)
        expected_bce = (F.binary_cross_entropy(expected.mean(0), h.y) if warmup else
                        torch.stack([F.binary_cross_entropy(item, h.y) for item in expected]).mean())
        loss, bce, l2 = objective(model, branch, h.y, bagging=not warmup)
        torch.testing.assert_close(l2, explicit_l2)
        torch.testing.assert_close(bce, expected_bce)
        torch.testing.assert_close(loss, explicit_l2 + expected_bce)

    pred = model(mixed).float().sigmoid()
    assert pred.shape == (len(positions), 1)
    for domain in (0, 1, 2):
        selected = torch.where(mixed.domain == domain)[0]
        alone = packed.batch(positions[selected], "cpu", labels=False)
        direct, _ = model.branches(alone, domain)
        torch.testing.assert_close(pred[selected], direct.mean(0), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(model(alone).sigmoid(), direct.mean(0))
    only = packed.batch(torch.tensor([0]), "cpu", labels=False)
    torch.testing.assert_close(model(only), model(mixed)[1:2])

    model.train()
    singleton = packed.batch(torch.tensor([0]), "cpu", 0)
    count = model.towers[0][0][1].num_batches_tracked.clone()
    model.branches(singleton, 0)
    assert torch.equal(count, model.towers[0][0][1].num_batches_tracked)
    optimizer = training.inner_adam(model, CONFIG)
    initial = model.group_embedding.weight.detach().clone()
    losses, _ = training.update(model, optimizer, h, 0, bagging=True)
    assert losses[0].isfinite()
    assert model.group_embedding.weight.grad.abs().sum() > 0
    assert model.mmoe_gates[0].weight.grad.abs().sum() > 0
    assert model.heads[7].weight.grad.abs().sum() > 0
    assert model.heads[0].weight.grad is None
    assert not torch.equal(model.group_embedding.weight, initial)
    with torch.no_grad():
        model.eval()
        model.linear.weight.zero_()
        for head in model.heads:
            head.weight.zero_()
        for endpoint, bias in ((0.0, -1000), (1.0, 1000)):
            model.linear.bias.fill_(bias)
            assert torch.all(model(mixed).float().sigmoid() == endpoint)


def test_mask_closure_ties_unit_gate_pruning_and_schedule():
    edges = tuple(np.zeros(shape, dtype=bool) for shape in MASK_SHAPES)
    edges[0][0, 1] = edges[1][0, 0] = edges[1][2, 3] = True
    edges[2][0, 2] = edges[2][4, 11] = edges[3][8, 0] = True
    mask = canonical_mask(edges)
    assert mask_receipt(mask)["active_expert_ids"] == [[0], [0], [2]]
    assert edges[0][0, 1]
    with pytest.raises(ValueError, match="bounds"):
        canonical_mask(edges[:2])
    with pytest.raises(TypeError):
        canonical_mask(tuple(x.astype(float) for x in edges))

    scores = [layer.astype(np.float32) for layer in mask[1:3]]
    pruned, receipt = training.prune(mask, scores, CONFIG)
    assert receipt["threshold"] == 1
    assert not receipt["empty_path_retained"]
    assert mask_receipt(mask) == mask_receipt(pruned)
    disconnected = raveled_paths([(0, 0, 1), (1, 1, 7)])
    scores = [np.zeros(shape, dtype=np.float32) for shape in MASK_SHAPES[1:3]]
    scores[0][0, 0], scores[0][1, 1] = 0.1, 0.9
    scores[1][0, 1], scores[1][1, 7] = 0.9, 0.1
    kept, receipt = training.prune(disconnected, scores, CONFIG)
    assert receipt["empty_path_retained"] and kept is disconnected
    assert training.first_minimum([3, 2, 2]) == 1

    rng = np.random.default_rng(55)
    proposal, threshold, fallback = training.gate_proposal(None, 0.665, rng, CONFIG)
    assert threshold is None and fallback and proposal[-1].any()
    tied = [np.ones(shape, dtype=np.float32) for shape in MASK_SHAPES[1:3]]
    proposal, threshold, fallback = training.gate_proposal(tied, 0.665, rng, CONFIG)
    assert threshold == 1 and not fallback and all(layer.all() for layer in proposal[1:3])
    changed, receipt = training.perturb(proposal, None, 0.665, 0.198, rng, CONFIG, "fixture")
    assert receipt["operation"] == "xor"
    assert changed[-1].any() and mask_receipt(changed) != mask_receipt(canonical_mask(proposal))

    sigma, fraction, candidates = training.anneal(CONFIG, 1)
    assert (sigma, fraction, candidates) == pytest.approx((0.198, 0.665, 9))
    assert training.anneal(CONFIG, 2000)[1:] == (0.1, 1)
    assert [n for n in range(1, 4001) if training.is_refresh(n, CONFIG)] == [1, 2000, 4000]
    assert [n for n in range(1, 4000) if training.is_window(n, CONFIG)] == [
        *range(1900, 2000), *range(3900, 4000)]


def test_popularity_identity_and_copied_age(tmp_path):
    schema = fixture_schema("movielens")
    arrays = fixture_split(schema)
    n = len(arrays[2])
    raw_ids = np.tile([75, 21, 98, 36], n // 4 + 1)[:n]
    raw = tmp_path / "ratings.csv"
    raw.write_text("movie_id\n" + "".join(f"{item}\n" for item in raw_ids))
    accesses = []
    population = SimpleNamespace(
        manifest={"dataset": "movielens"}, features=schema,
        identity={"raw_sha256": file_hash(raw), "split_row_fingerprints": {"train": "fixture"}},
        _arrays=lambda role: (accesses.append(role), arrays)[1],
    )
    items = resolve_train_items(population, raw)
    assert accesses == ["train"]
    np.testing.assert_array_equal(items.values, raw_ids)
    with pytest.raises(ValueError, match="ordered Train"):
        items.verify(arrays[2][::-1])
    with pytest.raises(ValueError, match="bijection"):
        verify_movielens_items(raw_ids, np.tile([1, 1, 2, 3], n // 4 + 1)[:n], 5)

    # One eligible positive donor row forces repeated draws across the recipient pool.
    domains = np.repeat(np.arange(3), [5, 9, 12])
    labels = np.zeros(n, dtype=np.float32)
    labels[5] = 1
    actual = item_fixture(arrays[2], np.where(arrays[2] == 5, 9, 27))
    args = ("movielens", arrays[2], domains, labels, actual, 2022, 1)
    first = counterfactual_draws(*args, fraction=0.1, expected_support=1)
    second = counterfactual_draws(*args, fraction=0.1)
    assert first.receipt == second.receipt
    assert first.receipt["eligible_donors_by_domain"] == {
        "1": {"rows": 1, "unique_items": 1}, "2": {"rows": 0, "unique_items": 0}}
    assert first.receipt["recipient_probabilities"] == {"0": 1.0}
    assert first.receipt["generated_draws"] == first.receipt["multiplicity_max"] == 2
    assert first.source.tolist() == [5, 5]
    with pytest.raises(ValueError, match="eligible donor"):
        counterfactual_draws(*args, fraction=0.1, expected_support=2)

    x, y, rows = arrays
    y[:, 0] = labels
    train = Packed(schema, (x, y, rows))
    copied = augmented_batch(train, 0, schema["domain_column"], 0, first.source.copy(), "cpu")
    base = train.batch(torch.tensor([5, 5]), "cpu", 0)
    assert copied.domain.tolist() == copied.x[schema["domain_column"]].tolist() == [0, 0]
    for name in set(schema["columns"]) - {schema["domain_column"]}:
        torch.testing.assert_close(copied.x[name], base.x[name])
    torch.testing.assert_close(copied.y, base.y)
    torch.testing.assert_close(copied.rows, base.rows)

    # KuaiRand uses cross-domain smoothed popularity and only the large donor.
    domains = np.repeat([0, 1, 2], [10, 60, 5])
    rows = np.arange(len(domains), dtype=np.int64)
    values = np.where((rows >= 60) & (rows < 64), 99, 4)
    labels = np.isin(rows, [12, 61]).astype(np.float32)
    kuai = counterfactual_draws("kuairand", rows, domains, labels, item_fixture(rows, values),
                                102022, 1, fraction=0.1, expected_support=1)
    assert kuai.receipt["recipient_domains"] == [2, 0]
    assert kuai.receipt["donor_domains"] == [1]
    assert kuai.source.tolist() == [12] * 7
    assert sum(kuai.receipt["recipient_probabilities"].values()) == pytest.approx(1)


def fixtures(counts=(5, 9, 12)):
    schema = fixture_schema("movielens")
    arrays = fixture_split(schema, counts)
    packed = Packed(schema, arrays)
    items = item_fixture(arrays[2], arrays[2] // 2)
    population = SimpleNamespace(features=schema, manifest={"dataset": "movielens"}, identity={})
    return packed, items, population


def members(config, packed, population):
    module = SimpleNamespace(ROUTING=ROUTING, build_model=build_model)
    return runner.build_members(module, config, population, packed, 2022, 0.001,
                                torch.device("cpu"), None)


def native_epoch(member, config, packed, items, epoch, journal):
    return training.train_epoch(member, packed, slice(None), config, torch.device("cpu"), epoch,
                                dataset="movielens", items=items, journal=journal, check_support=False)


def test_real_warmup_and_first_search_rewind(monkeypatch):
    config = settings(batch_size=4, dropout=0.0)
    packed, items, population = fixtures()
    member = members(config, packed, population)[0]
    warm_domains, covered_rows, events = [], [], []
    outer_anchor = weights_anchor = grads_changed = None
    original_update, original_adapt, original_score = training.update, training.adapt, training.score

    def observe_update(model, optimizer, batch, domain, **options):
        assert set(batch.domain.tolist()) == {domain}
        if not options["bagging"]:
            warm_domains.append(domain)
        elif options.get("candidate") is None:
            if not covered_rows:
                assert exp068.equal(model.state_dict(), {
                    **weights_anchor, **{name: buf for name, buf in model.state_dict().items()
                                        if name.startswith("committed_mask_")}})
                assert exp068.equal(optimizer.state_dict(), outer_anchor)
            covered_rows.extend(batch.rows.tolist())
        return original_update(model, optimizer, batch, domain, **options)

    def observe_adapt(model, native, device, domain, mask):
        nonlocal outer_anchor, weights_anchor, grads_changed
        assert len(warm_domains) == 100
        assert model.committed_mask(domain)[-1].sum() == 0
        if weights_anchor is None:
            weights_anchor = exp068.cpu_copy(model.state_dict())
            outer_anchor = exp068.cpu_copy(member.optimizer.state_dict())
        assert exp068.equal(model.state_dict(), weights_anchor)
        changed_mask, record = original_adapt(model, native, device, domain, mask)
        grads_changed = not torch.equal(model.mmoe_experts[0][0].weight,
                                        weights_anchor["mmoe_experts.0.0.weight"])
        assert grads_changed
        assert len(record["pruning"]) == record["optimizer_calls"] == 5
        return changed_mask, record

    def observe_score(model, native, device, domain, mask):
        assert model.training
        cost = original_score(model, native, device, domain, mask)
        assert cost["forwards"] == 5 and cost["counterfactual_rows"] == 0
        return cost

    monkeypatch.setattr(training, "update", observe_update)
    monkeypatch.setattr(training, "adapt", observe_adapt)
    monkeypatch.setattr(training, "score", observe_score)
    record = native_epoch(member, config, packed, items, 1,
                          lambda event, **event_record: events.append((event, event_record)))
    assert warm_domains == [2, 1, 0] * 33 + [2]
    assert int(outer_anchor["state"][0]["step"]) == 100
    assert [record[key] for key in ("rows", "labels", "optimizer_calls")] == [26, 26, 8]
    assert record["natural_domain_tail_rows"] == [1, 1, 0]
    assert sorted(covered_rows) == packed.rows.tolist()
    stages = {item["stage"]: item for item in record["native_stages"]}
    assert stages["warmup"]["optimizer_calls"] == 100
    assert stages["candidate_adaptation"]["optimizer_calls"] == 3 * 9 * 5
    assert stages["candidate_adaptation"]["counterfactual_rows"] > 0
    assert stages["candidate_scoring"]["forwards"] == 3 * 9 * 5
    assert len([1 for event, _ in events if event == "aread_candidate"]) == 27
    assert all(member.model.committed_mask(d)[-1].any() for d in range(3))
    assert record["refresh_cost"] == training.add_times(record["native_stages"])


def test_member_snapshot_resume_and_cross_epoch_refresh():
    config = settings(batch_size=4, warmup_batches=3, gate_window_batches=3,
                      refresh_interval=10, candidate_count=2, candidate_update_steps=2,
                      candidate_score_steps=2)
    packed, items, population = fixtures()
    first, other = members(config, packed, population)
    assert first.seed + 100_000 == other.seed
    assert not torch.equal(first.model.embedding.weight, other.model.embedding.weight)
    no_op = lambda event, **record: None
    with run.installed(run.Dispatch()):
        record_first = native_epoch(first, config, packed, items, 1, no_op)
        native_epoch(other, config, packed, items, 1, no_op)
        assert record_first["optimizer_calls"] == 8
        snapshot = first.snapshot()
        assert snapshot["steps"] == 8 and snapshot["aread_native"]["refresh_count"] == 1
        assert [item[0] for item in snapshot["aread_native"]["gate_entries"]] == [7, 8]
        selector = runner.Selection()
        selector.update(1, {"macro_auc": 0.75}, [first, other])
        earlier = [exp068.state_digest(state["model"]) for state in selector.best["state"]]

        traces = []
        native_epoch(first, config, packed, items, 2,
                     lambda event, **record: traces.append((event, record)))
        second_snapshot = first.snapshot()
        initial_second_mask = [mask_receipt(first.model.committed_mask(d)) for d in range(3)]
        selector.update(2, {"macro_auc": 0.75}, [first, other])
        assert selector.best["epoch"] == 1
        assert earlier == [exp068.state_digest(state["model"]) for state in selector.best["state"]]
        refresh = next(record for event, record in traces if event == "aread_refresh")
        assert refresh["next_global_masked_batch"] == 10
        windows = [domain["gate_window"] for domain in refresh["domains"]]
        assert sum(window["batches"] for window in windows) == 3
        assert min(window["first_batch"] for window in windows if window["batches"]) == 7
        assert max(window["last_batch"] for window in windows if window["batches"]) == 9
        assert refresh["held_outer_domain"] == int(first.model.native.schedule[1])
        assert initial_second_mask == [domain["final_mask"] for domain in refresh["domains"]]
        assert exp068.state_digest(snapshot["model"]) == earlier[0]

        first.restore(snapshot)
        first.restore(snapshot)
        assert exp068.equal(first.snapshot(), snapshot)
        native_epoch(first, config, packed, items, 2, no_op)
        assert exp068.equal(first.snapshot(), second_snapshot)
        fresh = members(config, packed, population)[0]
        fresh.restore(snapshot)
        assert exp068.equal(fresh.snapshot(), snapshot)
        native_epoch(fresh, config, packed, items, 2, no_op)
        assert exp068.equal(fresh.snapshot(), second_snapshot)


def test_candidate_and_committed_masks_are_immutable():
    model = model_for(fixture_schema("kuairand"), settings()).eval()
    original = [raveled_paths([(i, i, 2 * i)]) for i in range(3)]
    model.install_masks(original)
    before = exp068.state_digest(model.state_dict())
    exposed = model.committed_mask(0)
    exposed[1][:] = False
    assert before == exp068.state_digest(model.state_dict())
    with pytest.raises(ValueError, match="read-only"):
        original[0][1][:] = False
    state = exp068.cpu_copy(model.state_dict())
    model.install_masks([raveled_paths([(0, 5, 11)]) for _ in range(3)])
    assert before != exp068.state_digest(model.state_dict())
    model.load_state_dict(state)
    assert before == exp068.state_digest(model.state_dict())


def load_table_reader():
    repository = Path(__file__).resolve().parents[3]
    path = repository / "research_report/published_models_20261215/tables.py"
    spec = importlib.util.spec_from_file_location("frozen_aread_table_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_raw_round_trip_with_synthetic_endpoint(tmp_path, monkeypatch):
    script = Path(run.__file__).resolve()
    printed = subprocess.run([sys.executable, "-B", str(script), "--print-config"],
                             check=True, text=True, capture_output=True,
                             cwd=runner.HERE / "examples")
    assert json.loads(printed.stdout) == CONFIG == read_json(CONFIG_PATH)

    schema = fixture_schema("movielens")
    natural = fixture_split(schema)
    x, labels, rows = natural
    raw_items = rows.astype(np.int64) // 2 + 50
    x[:, schema["columns"].index("movie_id")] = raw_items - 49
    schema["vocab_sizes"]["movie_id"] = 1 + len(np.unique(raw_items))
    raw = tmp_path / "ratings.csv"
    raw.write_text("movie_id\n" + "".join(f"{item}\n" for item in raw_items))
    raw_dir = tmp_path / "raw"
    domains = x[:, -1].astype(np.int64)
    donor_support = tuple(int(labels[domains > 0, task].sum()) for task in range(2))
    monkeypatch.setitem(training.EXPECTED_DONOR_ROWS, "movielens", donor_support)
    splits = {
        "train": natural,
        "validation": fixture_split(schema, (4, 4, 4), 100),
        "test": fixture_split(schema, (4, 4, 4), 200),
    }
    calls = []

    class FixturePopulation:
        def __init__(self, dataset, data, cache_dir):
            self.features = schema
            self.identity = dict(
                raw_sha256=file_hash(data), array_hashes={"fixture": "only"},
                split_row_fingerprints={key: array_hash(value[0]) for key, value in splits.items()},
                split_row_id_hashes={key: array_hash(value[2]) for key, value in splits.items()},
                encoder_hash="fixture", scaler_hash="fixture",
                train_domain_counts=[5, 9, 12], split_rows={key: len(value[2]) for key, value in splits.items()},
            )
            self.manifest = dict(dataset=dataset, **self.identity)
            self.cost = dict(cache_hit=False, seconds=0, cache_bytes=0)

        def _arrays(self, role):
            calls.append(role)
            if role == "test":
                attempt = next(raw_dir.glob("AREAD/movielens/seed_2022_attempts/run_*"))
                assert (attempt / "TEST_AUTHORIZED.json").is_file()
            return splits[role]

        def fit_arrays(self):
            return {role: self._arrays(role) for role in ("train", "validation")}

    original_resolve = runner.resolved_config
    original_epoch = runner.train_epoch
    original_snapshot = runner.Member.snapshot
    original_endpoint = runner.final_evaluate
    fixture_config = settings(batch_size=8, max_epochs=2, min_epochs=2, patience=1,
                              warmup_batches=3, gate_window_batches=3, refresh_interval=100,
                              candidate_count=2, candidate_update_steps=1, candidate_score_steps=1)

    def resolve(module, path):
        assert original_resolve(module, path) == CONFIG
        return fixture_config.copy()

    def endpoint(module, args, population, cache_dir, members, weights, seal, run_dir, matrix_path, log):
        altered = exp068.cpu_copy(weights)
        altered[0]["committed_mask_0"][0, 0, 0].logical_not_()
        with pytest.raises(RuntimeError, match="rejected"):
            original_endpoint(module, args, population, cache_dir, members, altered, seal, run_dir,
                              matrix_path, log)
        assert "test" not in calls
        return original_endpoint(module, args, population, cache_dir, members, weights, seal,
                                 run_dir, matrix_path, log)

    monkeypatch.setattr(runner, "Population", FixturePopulation)
    monkeypatch.setattr(runner, "resolved_config", resolve)
    monkeypatch.setattr(runner, "final_evaluate", endpoint)
    result = run.main(["--dataset", "movielens", "--data", str(raw), "--seed", "2022",
                       "--device", "cpu", "--threads", "1", "--config", str(CONFIG_PATH),
                       "--cache-dir", str(tmp_path / "cache"), "--output", str(raw_dir)])
    assert runner.resolved_config is resolve
    assert runner.train_epoch is original_epoch and runner.Member.snapshot is original_snapshot
    assert calls == ["train", "validation", "train", "test"]

    directory = raw_dir / "AREAD/movielens"
    seed_path = directory / "seed_2022.json"
    attempt = Path(result["attempt"])
    sources = read_json(attempt / "SOURCE.json")
    assert sources["sha256"] == exp068.digest(sources["files"])
    assert set(sources["additional_files"]) == {
        f"experiments/published_models_20261215/{name}" for name in run.HELPER_DIGESTS}
    for name, digest in sources["files"].items():
        assert file_hash(Path(__file__).resolve().parents[3] / name) == digest
    assert result == read_json(seed_path)

    table = load_table_reader()
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    population = FixturePopulation("movielens", raw, tmp_path)
    matrix, digest = table.read_matrix(matrix_path, "AREAD", "movielens", population.identity)
    assert run.IDENTITY_KEY in matrix["config"]
    assert matrix["graph_source_receipt"] == {}
    assert matrix["matrix"][0]["config"][run.IDENTITY_KEY]["ordered_items_sha256"] == array_hash(raw_items)
    scores, costs, graphs = table.read_seed(seed_path, "AREAD", "movielens", 2022, matrix,
                                            digest, {}, raw_dir)
    validated_endpoint, _, _ = table.read_seed(seed_path, "AREAD", "movielens", 2022, matrix,
                                               digest, {}, raw_dir, test_only=True)
    assert len(scores) == 2 and len(validated_endpoint) == 1 and not graphs
    assert costs["n_routes"] == 2 and ROUTING == "mdr"
    stages = result["native_cost"]["all_fits"]["native_stages"]
    assert stages["train_item_identity"]["seconds"] > 0
    assert stages["augmentation_construction"]["seconds"] > 0
    assert stages["warmup"]["optimizer_calls"] == 12
    assert stages["candidate_adaptation"]["optimizer_calls"] == 12
    assert stages["candidate_scoring"]["forwards"] == 12
    assert result["native_cost"]["all_fits"]["natural_optimizer_calls"] == 4 * 2 * 5

    attempts = read_json(attempt / "LR_SEARCH.json")["candidates"]
    events = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
    augmentations = [event for event in events if event.get("stage") == "augmentation_construction"]
    assert len(augmentations) == 4
    assert all(
        len({event["ordered_source_recipient_sha256"] for event in augmentations if event["route"] == route}) == 1
        for route in range(2)
    )
    assert all("native_stages" in candidate["cost"] for candidate in attempts)
