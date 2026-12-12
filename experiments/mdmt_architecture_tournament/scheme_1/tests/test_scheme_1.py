"""Pre-launch checks for the field-interaction backend."""

from dataclasses import replace
import math
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scheme_1
from common.config import CONTROL, DATA_MANIFEST, HOLDOUT, NO_CONDITION, OFFICIAL, PRIMARY
from common.model_api import Batch, ModelOutput
from common.row_order import epoch_permutation
from common.seed_streams import derive_seed
from scheme_1.model import pair_values


@pytest.fixture(scope="module", autouse=True)
def deterministic_runtime():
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


@pytest.fixture(scope="module")
def schema():
    return {
        "dataset": "movielens",
        "columns": ["category", "age", "domain_indicator"],
        "sparse_columns": ["category", "domain_indicator"],
        "dense_columns": ["age"],
        "vocab_sizes": {"category": 5, "domain_indicator": 3},
        "domain_column": "domain_indicator",
        "oov_index": 0,
        "age_mean": 0.4,
        "age_std": 0.25,
    }


@pytest.fixture(scope="module")
def batch():
    domain = torch.tensor([0, 1, 2, 0, 1, 2, 1])
    x = torch.stack((torch.arange(7) % 5, torch.linspace(0, 1, 7), domain), dim=1).float()
    y = torch.tensor([[0, 0], [1, 1], [0, 1], [1, 1], [0, 0], [1, 0], [1, 0]]).float()
    valid = torch.stack((torch.ones_like(domain, dtype=torch.bool), domain != 0), dim=1)
    rows = tuple(torch.where(domain == d)[0] for d in range(3))
    return Batch(x, y, domain, torch.arange(7), valid, rows)


@pytest.fixture(scope="module")
def real_bundle():
    from common.data_whitelist import load_dataset

    return {
        "kuairand": load_dataset(DATA_MANIFEST, "kuairand", HOLDOUT),
        "movielens": load_dataset(DATA_MANIFEST, "movielens", OFFICIAL),
    }


def config_for(dataset, arm=PRIMARY):
    return {
        "dataset": dataset, "arm": arm, "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
        "weight_decay": 1e-5 if dataset == "kuairand" else 1e-4,
        "dropout_seed": derive_seed(dataset, "scheme_1", 2022, "dropout"),
    }


def make_model(schema, arm=PRIMARY, device="cpu"):
    dataset = schema["dataset"]
    seed = derive_seed(dataset, "scheme_1", 2022, "init")
    return scheme_1.build_model(schema, config_for(dataset, arm), seed, device)


@pytest.mark.parametrize("dataset", ["kuairand", "movielens"])
def test_real_first_batch(dataset, real_bundle):
    from common.worker import make_batch

    bundle = real_bundle[dataset]
    rows = epoch_permutation(len(bundle.fit.indices), 2022, 1)[:1024]
    batch = make_batch(bundle, bundle.fit, rows, "cpu")
    model = make_model(bundle.dataset_spec)
    counts = {"kuairand": 462_204, "movielens": 499_036}
    assert sum(p.numel() for p in model.parameters()) == counts[dataset]

    output = scheme_1.forward_batch(model, batch, training=True)
    aux_logits = output.aux["logits"]
    assert output.logits.shape == aux_logits.shape == (1024, 2)
    assert output.logits.dtype == aux_logits.dtype == torch.float32
    assert torch.isfinite(output.logits).all() and torch.isfinite(aux_logits).all()

    expected = torch.ones_like(batch.valid_mask)
    if dataset == "movielens":
        assert (batch.domain == 0).any()
        expected[:, 1] = batch.domain != 0
    assert torch.equal(batch.valid_mask, expected)
    assert (output.logits[~expected] == 0).all()
    assert (aux_logits[~expected] == 0).all()

    loss, parts = scheme_1.compute_loss(output, batch, model, config_for(dataset), {})
    expected_loss = F.binary_cross_entropy_with_logits(output.logits[expected], batch.y[expected])
    expected_loss += F.binary_cross_entropy_with_logits(aux_logits[expected], batch.y[expected])
    torch.testing.assert_close(loss, expected_loss)
    output.logits.retain_grad()
    aux_logits.retain_grad()
    loss.backward()
    assert (output.logits.grad[~expected] == 0).all()
    assert (aux_logits.grad[~expected] == 0).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert bundle.test_access_count == 0
    diagnostics = scheme_1.collect_diagnostics(model, output, batch, parts, 1)
    assert diagnostics["gate_entropy_count"] == expected.sum()


@pytest.mark.parametrize("dataset, fields, pairs", [("kuairand", 34, 561), ("movielens", 8, 28)])
def test_pair_count_and_order(real_bundle, dataset, fields, pairs):
    model = make_model(real_bundle[dataset].dataset_spec)
    assert model.pair_coefficients.shape == (2, 8, pairs)
    assert model.pair_indices.T.tolist() == [[i, j] for i in range(fields) for j in range(i + 1, fields)]


def test_pair_formula_matches_two_field_hand_calculation():
    fields = torch.tensor([[[2.0, 3.0], [5.0, -4.0]]])
    indices = torch.tensor([[0], [1]])
    multiply = pair_values(fields, indices, additive=False)
    additive = pair_values(fields, indices, additive=True)
    torch.testing.assert_close(multiply, torch.tensor([[[10.0, -12.0]]]))
    torch.testing.assert_close(additive, torch.tensor([[[7.0, -1.0]]]) / math.sqrt(2))
    coefficients = torch.tensor([[2.0], [-3.0]])
    cross = torch.einsum("bjd,kj->bkd", multiply, coefficients)
    torch.testing.assert_close(cross, torch.tensor([[[20.0, -24.0], [-30.0, 36.0]]]))


def test_conditioner_detaches_content_and_context_but_transforms_live_tokens(schema, batch):
    model = make_model(schema)
    with torch.no_grad():
        model.conditioner[-1].weight.fill_(0.025)
    tokens = model.embed_fields(batch.x).detach().requires_grad_()
    code = model.domain_code(batch.domain)
    transformed, gamma, beta = model.condition_fields(tokens, code)
    detached_content_grad, domain_grad, field_grad = torch.autograd.grad(
        gamma.sum() + beta.sum(), (tokens, code, model.field_code.weight), allow_unused=True,
        retain_graph=True,
    )
    assert detached_content_grad is None
    assert domain_grad.count_nonzero() and field_grad.count_nonzero()
    (live_content_grad,) = torch.autograd.grad(transformed.sum(), tokens)
    torch.testing.assert_close(live_content_grad, gamma)


def test_auxiliary_gradient_is_limited_to_gate_task_code_and_valid_aux_heads(schema, batch):
    model = make_model(schema)
    output = scheme_1.forward_batch(model, batch, training=False)
    loss = F.binary_cross_entropy_with_logits(
        output.aux["logits"][batch.valid_mask], batch.y[batch.valid_mask],
    )
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith(("gate.", "task_code.", "aux_heads.")) and not name.startswith("aux_heads.1."):
            assert param.grad is not None and param.grad.count_nonzero(), name
        else:
            assert param.grad is None or not param.grad.count_nonzero(), name


def test_gate_detach_and_main_paths_update_both_streams(schema, batch):
    model = make_model(schema)
    features = torch.randn(7, 128, requires_grad=True)
    conditional = features.detach().clone().requires_grad_()
    code = model.domain_code(batch.domain)
    gate_only = model.fuse(features, conditional, code).sum()
    direct = torch.autograd.grad(gate_only, (features, conditional, code), allow_unused=True)
    assert direct == (None, None, None)

    with torch.no_grad():
        model.conditioner[-1].weight.fill_(0.025)
    output = scheme_1.forward_batch(model, batch, training=False)
    main = F.binary_cross_entropy_with_logits(output.logits[batch.valid_mask], batch.y[batch.valid_mask])
    main.backward()
    for param in (
        model.shared_stream.projection.weight,
        model.conditional_stream.projection.weight,
        model.domain_code.weight,
        model.task_code.weight,
        model.gate[-1].weight,
        model.embeddings[0].weight,
    ):
        assert param.grad.count_nonzero()


def test_identity_initialization_and_age_token(schema, batch):
    model = make_model(schema)
    tokens = model.embed_fields(batch.x)
    code = model.domain_code(batch.domain)
    conditioned, gamma, beta = model.condition_fields(tokens, code)
    torch.testing.assert_close(gamma, torch.ones_like(gamma), atol=1e-7, rtol=0)
    assert torch.equal(beta, torch.zeros_like(beta))
    assert torch.equal(tokens, conditioned)
    expected_age = ((batch.x[:, schema["columns"].index("age"), None] - schema["age_mean"])
                    / (schema["age_std"] + 1e-8)) * model.age_weight + model.age_bias
    assert torch.equal(tokens[:, model.age_index], expected_age)
    assert torch.equal(model.embeddings[0].weight[0], torch.zeros(16))
    assert model.embeddings[-1].weight[0].count_nonzero()


@pytest.mark.parametrize("dataset", ["kuairand", "movielens"])
def test_adam_groups_partition_and_coupled_wd_response(dataset, schema):
    model = make_model(dict(schema, dataset=dataset))
    config = config_for(dataset)
    optimizer = scheme_1.build_optimizer(model, config)
    grouped = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(grouped) == len({id(p) for p in grouped}) == len(list(model.parameters()))
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters()}
    names_by_id = {id(p): name for name, p in model.named_parameters()}
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = names_by_id[id(param)]
            if name.startswith("embeddings.") or name == "age_weight":
                expected = "embedding_full"
            elif name == "pair_coefficients":
                expected = "pair_coefficients"
            elif name.startswith("conditioner.3."):
                expected = "condition_final"
            elif param.ndim == 2 and not name.endswith("_code.weight"):
                expected = "dense_weights"
            else:
                expected = "no_decay"
            assert group["name"] == expected, name
        wd = config["weight_decay"] if group["name"] in (
            "embedding_full", "pair_coefficients", "dense_weights"
        ) else 0
        assert group["weight_decay"] == wd

    rng = torch.Generator().manual_seed(257)
    with torch.no_grad():
        for param in grouped:
            param.copy_(0.25 + torch.rand(param.shape, generator=rng))
            param.grad = torch.zeros_like(param)
        model.embeddings[0].weight[0].zero_()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.step()
    scheme_1.post_optimizer_step(model, optimizer, {})
    for group in optimizer.param_groups:
        for param in group["params"]:
            initial = before[names_by_id[id(param)]]
            if group["weight_decay"] == 0:
                assert torch.equal(param, initial)
            else:
                grad = group["weight_decay"] * initial
                expected = initial - config["lr"] * grad / (grad.abs() + config["eps"])
                torch.testing.assert_close(param, expected, rtol=1e-6, atol=1e-7)
    assert not model.embeddings[0].weight[0].count_nonzero()


def test_paired_arms_share_exact_initialization_and_dropout_schedule(schema, batch):
    from common.worker import _state_hash

    model = make_model(schema)
    primary = scheme_1.forward_batch(model, batch, training=True)
    for arm in (CONTROL, NO_CONDITION):
        matched = make_model(schema, arm)
        matched_state = matched.state_dict()
        for name, value in model.state_dict().items():
            assert torch.equal(value, matched_state[name]), name
        assert _state_hash(model) == _state_hash(matched)
        output = scheme_1.forward_batch(matched, batch, training=True)
        assert primary.logits.shape == output.logits.shape == batch.valid_mask.shape
        assert not torch.equal(primary.logits, output.logits)
        assert torch.equal(model.dropout_generator.get_state(), matched.dropout_generator.get_state())


def test_no_condition_towers_receive_exact_zero_and_keep_aux_gate_active(schema, batch):
    model = make_model(schema, NO_CONDITION)
    actual_inputs = []
    shared = []
    handles = [tower.register_forward_pre_hook(lambda _, args: actual_inputs.append(args[0]))
               for tower in model.towers]
    handles.append(model.shared_stream.register_forward_hook(lambda _, args, out: shared.append(out[0])))
    try:
        output = scheme_1.forward_batch(model, batch, training=True)
    finally:
        for handle in handles:
            handle.remove()
    assert len(actual_inputs) == 6
    for cell, inputs in enumerate(actual_inputs):
        assert not inputs[:, 128:].count_nonzero()
        rows = batch.domain_indices[cell // 2]
        assert torch.equal(inputs[:, :128], shared[0][rows])

    main = output.logits[batch.valid_mask].sum()
    isolated = torch.autograd.grad(
        main, (model.gate[-1].weight, model.conditional_stream.projection.weight),
        allow_unused=True, retain_graph=True,
    )
    assert isolated == (None, None)
    loss, _ = scheme_1.compute_loss(output, batch, model, config_for(schema["dataset"]), {})
    loss.backward()
    assert model.gate[-1].weight.grad.count_nonzero()
    assert model.pair_coefficients.grad[0].count_nonzero()
    assert not model.pair_coefficients.grad[1].count_nonzero()
    assert all(p.grad is None for p in model.conditioner.parameters())
    assert all(p.grad is None for p in model.conditional_stream.parameters())


def test_gate_diagnostics_mask_excluded_and_singleton_groups(schema, batch):
    model = make_model(schema)
    rho = torch.empty(3, 2, 128)
    rho[:, 0, :] = torch.tensor([0.2, 0.4, 0.6])[:, None]
    rho[:, 1, :] = torch.tensor([0.9, 0.1, 0.5])[:, None]
    valid = torch.tensor([[True, False], [True, False], [True, True]])
    output = ModelOutput(logits=torch.zeros(3, 2), aux={}, diagnostics={"rho": rho})
    diag_batch = Batch(batch.x[:3], batch.y[:3], batch.domain[:3], batch.row_id[:3], valid)
    reduced = scheme_1.collect_diagnostics(model, output, diag_batch, {}, 1)
    assert reduced["gate_sd_weight"] == 3 * 128
    torch.testing.assert_close(reduced["gate_sd_weighted_sum"] / reduced["gate_sd_weight"], torch.tensor(0.2))
    assert reduced["gate_entropy_count"] == 4
    torch.testing.assert_close(reduced["gate_entropy_sum"], torch.tensor(4.0))


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(
        os.environ.get("SCHEME1_CUDA_SMOKE") != "1", reason="Runner-controlled CUDA smoke",
    )),
])
def test_seed_reproducibility_and_eval_rng_isolation(schema, batch, device, monkeypatch):
    if device.startswith("cuda"):
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        monkeypatch.setattr(torch.backends, "fp32_precision", "ieee")
        batch = Batch(
            batch.x.to(device), batch.y.to(device), batch.domain.to(device),
            batch.row_id.to(device), batch.valid_mask.to(device),
            tuple(rows.to(device) for rows in batch.domain_indices),
        )
    global_rng = torch.random.get_rng_state()
    first, second = (make_model(schema, device=device) for _ in range(2))
    assert torch.equal(global_rng, torch.random.get_rng_state())
    outputs = [scheme_1.forward_batch(model, batch, training=True) for model in (first, second)]
    assert torch.equal(outputs[0].logits, outputs[1].logits)
    state = first.dropout_generator.get_state()
    with torch.inference_mode():
        eval_first, eval_second = (scheme_1.forward_batch(model, batch, training=False).logits
                                   for model in (first, second))
        fallback = scheme_1.forward_batch(first, replace(batch, domain_indices=None), training=False)
    assert torch.equal(eval_first, eval_second)
    torch.testing.assert_close(eval_first, fallback.logits)
    assert torch.equal(state, first.dropout_generator.get_state())
    loss, _ = scheme_1.compute_loss(outputs[0], batch, first, {}, {})
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in first.parameters())


def test_fast_ema_first_update_uses_updated_online_weights(schema, batch):
    from common.ema import FastEMA

    model = make_model(schema)
    config = config_for(schema["dataset"])
    optimizer = scheme_1.build_optimizer(model, config)
    ema = FastEMA(model, rho=0.999)
    initial = {name: param.detach().clone() for name, param in model.named_parameters()}
    for name, param in ema.model.named_parameters():
        assert torch.equal(param, initial[name])
        assert not param.requires_grad
    output = scheme_1.forward_batch(model, batch, training=True)
    loss, _ = scheme_1.compute_loss(output, batch, model, config, {})
    loss.backward()
    optimizer.step()
    scheme_1.post_optimizer_step(model, optimizer, {})
    ema.update()

    assert ema.updates == 1
    assert not ema.model.training
    assert ema.model.dropout_generator is None
    assert torch.equal(ema.model.pair_indices, model.pair_indices)
    for (name, averaged), online in zip(ema.model.named_parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(averaged, 0.999 * initial[name] + 0.001 * online.detach())
    assert not torch.equal(model.gate[-1].weight, initial["gate.3.weight"])


@pytest.mark.parametrize("column, value, message", [
    (1, np.nan, "Nonfinite features"),
    (2, 3.0, "Invalid domain IDs|Invalid categorical IDs"),
    (0, 5.0, "Invalid categorical IDs"),
])
def test_input_boundary_rejects_nonfinite_and_invalid_ids(schema, column, value, message):
    from common.data_whitelist import _verify_arrays, array_hash

    x = np.array([[1.0, 0.5, 0.0]], dtype=np.float32)
    x[0, column] = value
    y = np.array([[1.0, 1.0]], dtype=np.float32)
    ids = np.array([7], dtype=np.int64)
    manifest = {
        "features": schema,
        "split_rows": {"train": 1},
        "array_hashes": {"train_x": array_hash(x), "train_y": array_hash(y)},
        "split_row_id_hashes": {"train": array_hash(ids)},
        "split_row_fingerprints": {"train": array_hash(x, y, ids)},
    }
    with pytest.raises(ValueError, match=message):
        _verify_arrays(x, y, ids, manifest, "train")
