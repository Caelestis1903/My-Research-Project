"""CPU checks for Scheme 2's forward, optimization and diagnostic contracts."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

SUITE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SUITE_ROOT))

import scheme_2
from common.config import DATA_MANIFEST, HOLDOUT, OFFICIAL
from common.data_whitelist import load_dataset
from common.ema import FastEMA
from common.model_api import Batch
from common.seed_streams import derive_seed
from scheme_2 import model as model_module
from scheme_2.losses import PART_KEYS, joint_objectives
from scheme_2.member_schedule import assign_members, is_joint
from scheme_2.model import NO_ROUTER, PRIMARY, WIDE
from scheme_2.optimizer import input_adapters


@pytest.fixture(scope="module", autouse=True)
def deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


def schema(dataset):
    ml = dataset == "movielens"
    fields = [f"field{i}" for i in range(6 if ml else 33)] + ["domain"]
    columns = fields.copy()
    if ml:
        columns.insert(2, "age")
    return {
        "dataset": dataset, "columns": columns, "sparse_columns": fields,
        "vocab_sizes": {**{field: 4 + i % 3 for i, field in enumerate(fields[:-1])}, "domain": 3},
        "dense_columns": ["age"] if ml else [], "domain_column": "domain", "oov_index": 0,
        "age_mean": 0.4, "age_std": 0.25,
    }


def config(dataset, arm=PRIMARY):
    return {
        "arm": arm, "seed": 2022, "dataset": dataset, "lr": 1e-3,
        "betas": (0.9, 0.999), "eps": 1e-8,
        "weight_decay": 1e-5 if dataset == "kuairand" else 1e-4,
        "dropout_seed": derive_seed(dataset, "scheme_2", 2022, "dropout"),
    }


def make_model(spec, arm=PRIMARY):
    dataset = spec["dataset"]
    return scheme_2.build_model(spec, config(dataset, arm), derive_seed(dataset, "scheme_2", 2022, "init"), "cpu")


def make_batch(spec, step=4, row_ids=None, domain=None, epoch=1):
    if domain is None:
        domain = torch.tensor([2, 0, 1] * 6)
    n = len(domain)
    rows = torch.arange(n)
    if row_ids is None:
        row_ids = rows - 3
    x = torch.stack([
        domain if name == "domain" else torch.linspace(0, 1, n) if name == "age"
        else (rows + i) % spec["vocab_sizes"][name]
        for i, name in enumerate(spec["columns"])
    ], dim=1).float()
    y = torch.stack(((rows // 3) % 2, 1 - (rows // 3) % 2), dim=1).float()
    valid = torch.ones_like(y, dtype=torch.bool)
    if spec["dataset"] == "movielens":
        valid[:, 1] = domain != 0
    groups = tuple(torch.where(domain == d)[0] for d in range(3))
    context = dict(epoch=epoch, batch_ordinal=1, optimizer_step=step,
                   row_id_cpu=row_ids.numpy(), domain_cpu=domain.numpy())
    return Batch(x, y, domain, row_ids, valid, groups, context)


def step(model, batch, optimizer):
    optimizer.zero_grad(set_to_none=True)
    output = scheme_2.forward_batch(model, batch, training=True)
    loss, parts = scheme_2.compute_loss(output, batch, model, {}, batch.step_context)
    loss.backward()
    optimizer.step()
    scheme_2.post_optimizer_step(model, optimizer, batch.step_context)
    return output, loss, parts


@pytest.mark.parametrize(("dataset", "expected", "wide_expected", "router_count"), [
    ("kuairand", 550069, 556742, 19555),
    ("movielens", 297205, 300854, 6243),
])
def test_capacity_and_dimensions(dataset, expected, wide_expected, router_count):
    spec = schema(dataset)
    primary, wide, uniform = [make_model(spec, arm) for arm in (PRIMARY, WIDE, NO_ROUTER)]
    vocabulary = 32 * sum(spec["vocab_sizes"].values())
    assert scheme_2.parameter_counts(primary) == {"dense": expected, "vocabulary": vocabulary}
    assert scheme_2.parameter_counts(wide) == {"dense": wide_expected, "vocabulary": vocabulary}
    assert scheme_2.parameter_counts(uniform) == {"dense": expected - router_count, "vocabulary": vocabulary}
    assert 0.98 <= wide_expected / expected <= 1.08
    assert len(primary.predictors) == len(uniform.predictors) == 3
    assert len(wide.predictors) == 1
    for model in (primary, wide, uniform):
        assert all(len(predictor.towers) == 6 for predictor in model.predictors)
    batch = make_batch(spec)
    wide_output = scheme_2.forward_batch(wide, batch, training=False)
    assert wide_output.logits.shape == (len(batch.y), 2)
    assert wide_output.aux == {}


@pytest.mark.parametrize(("dataset", "expected_towers"), [
    ("kuairand", [0, 1, 2, 3, 4, 5]),
    ("movielens", [0, 1, 2, 4, 5]),
])
def test_forward_mask_and_task_major_dispatch(dataset, expected_towers):
    spec = schema(dataset)
    model = make_model(spec)
    observed = []
    for k, predictor in enumerate(model.predictors):
        for j, tower in enumerate(predictor.towers):
            tower.register_forward_hook(lambda module, inputs, out, k=k, j=j: observed.append((k, j, len(out))))
    batch = make_batch(spec)
    output = scheme_2.forward_batch(model, batch, training=False)
    assert observed == [(k, j, 6) for k in range(3) for j in expected_towers]
    assert output.logits.shape == batch.y.shape and output.logits.dtype == torch.float32
    members = output.aux["member_logits"]
    weights = output.aux["router_weights"]
    assert members.shape == weights.shape == (*batch.y.shape, 3)
    torch.testing.assert_close(output.logits, (weights * members).sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(weights[batch.valid_mask].sum(-1), torch.ones_like(batch.y[batch.valid_mask]))
    assert torch.count_nonzero(output.logits[~batch.valid_mask]) == 0
    assert torch.count_nonzero(members[~batch.valid_mask]) == 0
    assert torch.count_nonzero(weights[~batch.valid_mask]) == 0

    observed.clear()
    single_domain = make_batch(spec, domain=torch.full((9,), 2))
    scheme_2.forward_batch(model, single_domain, training=False)
    assert observed == [(k, j, 9) for k in range(3) for j in (2, 5)]


@pytest.mark.parametrize("arm", [PRIMARY, NO_ROUTER])
def test_joint_mask_and_finite_gradients(arm):
    spec = schema("movielens")
    model = make_model(spec, arm)
    batch = make_batch(spec)
    batch.y[~batch.valid_mask] = float("nan")
    output = scheme_2.forward_batch(model, batch, training=True)
    loss, parts = scheme_2.compute_loss(output, batch, model, {}, batch.step_context)
    assert tuple(parts) == PART_KEYS
    assert all(value.dtype == torch.float32 and not value.requires_grad for value in parts.values())
    assert parts["ordinary_bce"] == 0

    members, weights = [output.aux[key][batch.valid_mask] for key in scheme_2.VALIDATION_AUX_KEYS]
    y = batch.y[batch.valid_mask]
    element = F.binary_cross_entropy_with_logits(members, y[:, None].expand_as(members), reduction="none")
    rep = (weights * members).sum(-1) if arm == PRIMARY else members.mean(-1)
    expected = element.mean(), F.binary_cross_entropy_with_logits(rep, y)
    if arm == PRIMARY:
        utility = (-element / 0.5).softmax(-1)
        expected += (F.binary_cross_entropy_with_logits(rep, y), -(utility * (weights + 1e-8).log()).sum(-1).mean())
    else:
        expected += (torch.tensor(0.0), torch.tensor(0.0))
    torch.testing.assert_close(torch.stack(tuple(parts.values())[1:]), torch.stack(expected))
    torch.testing.assert_close(loss, 0.5 * sum(expected))

    loss.backward()
    for predictor in model.predictors:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for j, tower in enumerate(predictor.towers)
                   if j != 3 for p in tower.parameters())
        assert all(p.grad is None for p in predictor.towers[3].parameters())
        assert predictor.adapter.table.weight.grad.norm() > 0
        assert predictor.first.weight.grad.norm() > 0


def test_joint_gradient_paths():
    spec = schema("movielens")
    model = make_model(spec)
    batch = make_batch(spec)
    data = model.prepare_input(batch.x)
    shared = model.shared(*data)
    private = [predictor.adapter(*data) for predictor in model.predictors]
    inputs = [torch.cat((shared, tokens), dim=-1).flatten(1) for tokens in private]
    condition = model.router(inputs, batch.domain)[..., 0].sum()
    tables = [adapter.table.weight for adapter in input_adapters(model)]
    assert torch.autograd.grad(condition, tables, allow_unused=True) == (None,) * 4

    output = scheme_2.forward_batch(model, batch, training=False)
    members, weights = (output.aux[key] for key in scheme_2.VALIDATION_AUX_KEYS)
    y = batch.y.requires_grad_()
    _, rep, router, semantic = joint_objectives(members, weights, y, batch.valid_mask, learned_router=True)
    router_weight = model.router.output.weight
    rep_z, rep_router = torch.autograd.grad(rep, (members, router_weight), allow_unused=True, retain_graph=True)
    assert rep_z.norm() > 0 and rep_router is None
    router_z, router_weight_grad = torch.autograd.grad(
        router, (members, router_weight), allow_unused=True, retain_graph=True,
    )
    assert router_z is None and router_weight_grad.norm() > 0
    semantic_z, semantic_y, semantic_router = torch.autograd.grad(
        semantic, (members, y, router_weight), allow_unused=True,
    )
    assert semantic_z is None and semantic_y is None and semantic_router.norm() > 0


def test_ordinary_subset_matches_full_forward(monkeypatch):
    monkeypatch.setattr(model_module, "dropout", lambda values, generator: values)
    spec = schema("movielens")
    model = make_model(spec)
    batch = make_batch(spec, step=5, epoch=2)
    assigned = assign_members(2022, 2, batch.row_id.numpy())
    full = scheme_2.forward_batch(model, batch, training=False)
    ordinary = scheme_2.forward_batch(model, batch, training=True)
    expected = full.aux["member_logits"][torch.arange(len(assigned)), :, assigned]
    torch.testing.assert_close(ordinary.logits, expected, rtol=0, atol=1e-6)
    assert ordinary.aux == {}
    diagnostics = scheme_2.collect_diagnostics(model, ordinary, batch, {}, 2)
    assert diagnostics == {"ordinary_steps": 1, "joint_steps": 0, "ordinary_rows": len(assigned),
                           **{f"assigned_rows_{k}": int((assigned == k).sum()) for k in range(3)}}


def test_ordinary_primed_adam_preserves_inactive_branches():
    spec = schema("movielens")
    model = make_model(spec)
    optimizer = scheme_2.build_optimizer(model, config(spec["dataset"]))
    step(model, make_batch(spec), optimizer)
    for predictor in model.predictors:
        assert optimizer.state[predictor.first.weight]["step"] == 1
    for parameter in model.router.parameters():
        assert optimizer.state[parameter]["step"] == 1

    before = {name: value.clone() for name, value in model.named_parameters()}
    candidate_ids = np.arange(120, dtype=np.int64)
    ids = torch.from_numpy(candidate_ids[assign_members(2022, 1, candidate_ids) == 1][:18])
    output, loss, parts = step(model, make_batch(spec, step=5, row_ids=ids), optimizer)
    assert output.diagnostics["assigned_rows_1"] == 18
    assert parts["ordinary_bce"] == loss
    assert all(parts[key] == 0 for key in PART_KEYS[1:])
    for name, parameter in model.named_parameters():
        if not name.startswith(("predictors.1.", "shared.")):
            assert parameter.grad is None
            assert torch.equal(parameter, before[name])
            if parameter in optimizer.state:
                assert optimizer.state[parameter]["step"] == 1
    for name in ("shared.table.weight", "shared.age.weight", "predictors.1.adapter.table.weight",
                 "predictors.1.first.weight"):
        assert not torch.equal(dict(model.named_parameters())[name], before[name])
    assert optimizer.state[model.predictors[1].first.weight]["step"] == 2


def test_hash_schedule_and_coverage():
    assert [step for step in range(1, 13) if is_joint(step)] == [4, 8, 12]
    candidates = np.arange(-16000, 20000, dtype=np.int64)
    assigned = assign_members(2022, 2, candidates)
    np.testing.assert_array_equal(assigned, assign_members(2022, 2, candidates))
    assert np.max(np.abs(np.bincount(assigned) / len(assigned) - 1 / 3)) < 0.03

    ids = [-(2**63), -1, 0, 2**63 - 1]
    expected = []
    for row_id in ids:
        payload = b"member_assign\x00" + (2022).to_bytes(8, "little") + (2).to_bytes(8, "little")
        payload += row_id.to_bytes(8, "little", signed=True)
        expected.append(int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % 3)
    for hash_seed in ("12", "71"):
        result = subprocess.check_output(
            [sys.executable, "-B", "-c",
             f"from scheme_2.member_schedule import assign_members; print(assign_members(2022,2,{ids}).tolist())"],
            cwd=SUITE_ROOT, env={**os.environ, "PYTHONHASHSEED": hash_seed}, text=True,
        )
        assert result.strip() == str(expected)


def test_uniform_and_dropout_streams_match_primary_members():
    spec = schema("kuairand")
    primary, twin, uniform = [make_model(spec, arm) for arm in (PRIMARY, PRIMARY, NO_ROUTER)]
    for name, value in uniform.state_dict().items():
        assert torch.equal(value, primary.state_dict()[name])
    batch = make_batch(spec)
    first = scheme_2.forward_batch(primary, batch, training=False)
    second = scheme_2.forward_batch(twin, batch, training=False)
    assert torch.equal(first.logits, second.logits)

    for phase in (1, 4):
        batch = make_batch(spec, step=phase)
        primary_out, uniform_out = [scheme_2.forward_batch(model, batch, training=True) for model in (primary, uniform)]
        assert torch.equal(primary.dropout_generator.get_state(), uniform.dropout_generator.get_state())
        if phase == 1:
            assert torch.equal(primary_out.logits, uniform_out.logits)
        else:
            members, weights = (uniform_out.aux[key] for key in scheme_2.VALIDATION_AUX_KEYS)
            assert torch.equal(primary_out.aux["member_logits"], members)
            assert torch.equal(uniform_out.logits, members.mean(-1))
            assert torch.equal(weights[batch.valid_mask], torch.full_like(weights[batch.valid_mask], 1 / 3))


@pytest.mark.parametrize(("dataset", "arm"), [("kuairand", PRIMARY), ("movielens", PRIMARY), ("movielens", WIDE)])
def test_coupled_decay_zero_decay_and_oov(dataset, arm):
    spec = schema(dataset)
    model = make_model(spec, arm)
    settings = config(dataset, arm)
    optimizer = scheme_2.build_optimizer(model, settings)
    assert type(optimizer) is torch.optim.Adam
    named = dict(model.named_parameters())
    no_decay = {id(value) for name, value in named.items()
                if name.endswith("bias") or ".norm" in name or "_norm." in name or "_code." in name}
    initial = {name: value.detach().clone() for name, value in named.items()}
    for value in named.values():
        value.grad = torch.zeros_like(value)
    optimizer.step()
    for name, value in named.items():
        before = initial[name]
        if id(value) in no_decay:
            assert torch.equal(value, before)
        else:
            scaled = settings["weight_decay"] * before
            expected = before - settings["lr"] * scaled / (scaled.abs() + settings["eps"])
            torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-8)
    optimizer.zero_grad(set_to_none=True)
    batch = make_batch(spec)
    output = scheme_2.forward_batch(model, batch, training=True)
    loss, _ = scheme_2.compute_loss(output, batch, model, settings, batch.step_context)
    loss.backward()
    oov_rows = model.offsets[model.has_oov]
    domain_zero = model.offsets[-1]
    for adapter in input_adapters(model):
        weight = adapter.table.weight
        assert torch.count_nonzero(weight[oov_rows]) == 0
        assert torch.count_nonzero(weight.grad[oov_rows]) == 0
        assert weight[domain_zero].norm() > 0
        assert weight.grad[domain_zero].norm() > 0
    optimizer.step()
    assert all(torch.count_nonzero(adapter.table.weight[oov_rows]) == 0 for adapter in input_adapters(model))


def test_private_clipping_norms_exclude_shared_and_router():
    spec = schema("movielens")
    model = make_model(spec)
    private = model.predictors[1]
    norms = {
        id(model.shared.table.weight): torch.tensor(10.0),
        id(model.router.hidden.weight): torch.tensor(11.0),
        id(private.adapter.age.bias): torch.tensor(3.0),
        id(private.towers[5].norm.weight): torch.tensor(4.0),
    }
    torch.testing.assert_close(scheme_2.member_grad_norms(model, norms), torch.tensor([0., 5., 0.]))
    wide = make_model(spec, WIDE)
    predictor = wide.predictors[0]
    wide_norms = {id(predictor.adapter.table.weight): torch.tensor(3.0), id(predictor.first.weight): torch.tensor(4.0)}
    torch.testing.assert_close(scheme_2.member_grad_norms(wide, wide_norms), torch.tensor([5.]))


def test_ema_reads_updated_online_and_evaluation_preserves_rng():
    spec = schema("movielens")
    model = make_model(spec)
    optimizer = scheme_2.build_optimizer(model, config(spec["dataset"]))
    ema = FastEMA(model)
    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    step(model, make_batch(spec), optimizer)
    online = {name: p.detach().clone() for name, p in model.named_parameters()}
    ema.update()
    for name, p in ema.model.named_parameters():
        torch.testing.assert_close(p, 0.999 * start[name] + 0.001 * online[name], rtol=1e-6, atol=1e-8)
    assert ema.updates == 1 and all(torch.equal(p, online[name]) for name, p in model.named_parameters())
    assert ema.model.dropout_generator is None
    before = model.dropout_generator.get_state().clone()
    global_before = torch.get_rng_state().clone()
    for network in (model, ema.model):
        with torch.inference_mode():
            scheme_2.forward_batch(network, make_batch(spec), training=False)
    assert torch.equal(before, model.dropout_generator.get_state())
    assert torch.equal(global_before, torch.get_rng_state())
    assert ema.model.dropout_generator is None


def test_existing_forward_validation_diagnostics():
    spec = schema("movielens")
    batch = make_batch(spec)
    values = 2 * batch.y - 1
    members = torch.stack((values, 2 * values, -values), dim=-1)
    members[batch.domain == 1, 1, 2] = 0
    weights = torch.full_like(members, 1 / 3).masked_fill(~batch.valid_mask[..., None], 0)
    result = scheme_2.validation_diagnostics(
        {"member_logits": members, "router_weights": weights},
        batch.y.numpy(), batch.domain.numpy(), batch.valid_mask.numpy(),
    )
    assert result["member_0_macro_auc"] == result["member_1_macro_auc"] == 1
    assert result["member_2_macro_auc"] == pytest.approx(0.1)
    assert result["d2t0_member_cosine"] == pytest.approx(-1 / 3)
    assert result["d0t1_member_cosine"] is None
    assert result["member_0_d0t1_auc"] is None
    assert result["d1t1_member_cosine"] is None
    assert result["d1t1_member_cosine_reason"] == "zero_centered_logit_norm"
    assert result["router_entropy"] == pytest.approx(1)
    assert all(result[f"router_weight_{k}"] == pytest.approx(1 / 3) for k in range(3))
    assert scheme_2.validation_diagnostics({}, batch.y.numpy(), batch.domain.numpy(), batch.valid_mask.numpy()) == {}
    primary = make_model(spec)
    ratios = scheme_2.epoch_diagnostics(primary)
    for k, predictor in enumerate(primary.predictors):
        expected = predictor.adapter.table.weight.norm() / (primary.shared.table.weight.norm() + 1e-12)
        assert ratios[f"private_shared_norm_ratio_{k}"] == pytest.approx(expected.item())
    assert scheme_2.epoch_diagnostics(make_model(spec, WIDE)) == {}


@pytest.mark.parametrize(("dataset", "split_protocol"), [("kuairand", HOLDOUT), ("movielens", OFFICIAL)])
def test_real_first_batch_ordinary_and_joint(dataset, split_protocol):
    from common.worker import make_batch as worker_batch

    bundle = load_dataset(DATA_MANIFEST, dataset, split_protocol)
    model = make_model(bundle.dataset_spec)
    for step_number in (1, 4):
        context = dict(epoch=1, batch_ordinal=step_number, optimizer_step=step_number)
        batch = worker_batch(bundle, bundle.fit, slice(0, 1024), torch.device("cpu"), step_context=context)
        assert batch.step_context is context
        model.zero_grad(set_to_none=True)
        output = scheme_2.forward_batch(model, batch, training=True)
        loss, _ = scheme_2.compute_loss(output, batch, model, {}, context)
        loss.backward()
        assert output.logits.shape == (1024, 2)
        assert torch.isfinite(output.logits).all() and torch.isfinite(loss)
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
