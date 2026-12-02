"""Synthetic checks for the registered CCT external model adapters."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cct_20261130_v3.baselines import baseline_config, make_baseline
from experiments.cct_20261130_v3.baselines.common import DOMAIN, TASKS, cpu_tensor_state
from experiments.cct_20261130_v3.baselines.sources import _verify, source_lock


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def example(dataset="movielens"):
    schema = {
        "dataset": dataset, "columns": ["user_id", "age", DOMAIN],
        "dense_columns": ["age"], "sparse_columns": ["user_id", DOMAIN],
        "vocab_sizes": {"user_id": 4, DOMAIN: 3},
    }
    x = torch.tensor([[1, .2, 0], [1, .8, 0], [0, .2, 1], [1, .8, 1],
                      [1, .2, 2], [2, .8, 2]])
    y = torch.tensor([[0., 1.], [1., 0.]] * 3)
    if dataset == "kuairand":
        schema.update(columns=["user_id", DOMAIN], dense_columns=[])
        x = x[:, [0, 2]]
    return schema, x, y


@pytest.mark.parametrize("name", ["HyperGate", "AutoIFS", "MMoE"])
def test_current_schema_raw_logits_routes_and_numeric_age(name):
    schema, x, y = example()
    config = baseline_config(name, schema["dataset"])
    model = make_baseline(name, schema, config).eval()
    assert model.fields.offsets == {"user_id": 0, DOMAIN: 4}
    assert model.fields.coordinate_count == 8
    assert model.fields.domain(x).tolist() == [0, 0, 1, 1, 2, 2]
    logits, auxiliary = model.forward_with_logits(x, y)
    assert logits.shape == y.shape and torch.isfinite(logits).all()
    torch.testing.assert_close(logits, model(x), rtol=0, atol=0)
    torch.testing.assert_close(logits, model.forward_with_logits(x, 1 - y)[0], rtol=0, atol=0)
    routed = torch.stack([logits[model.fields.domain(x) == d, t]
                          for d in range(3) for t in range(2)])
    assert routed.shape == (6, 2)
    values = torch.cat([x[:1].clone()] * 3)
    values[:, 1] = torch.tensor([.2, .5, .8])
    if name == "AutoIFS":
        embedding = model.network.embedding(values)[:, 1, :]
        assert model.network.field_num == 3
        assert model.network.feature_num == 8
        assert model.network.gate_embedding.embedding.data_ptr() != model.network.embedding.embedding.data_ptr()
    else:
        native = model.recstudio_fields.batch(values)
        assert native[DOMAIN].tolist() == [1, 1, 1]
        assert model.recstudio_fields.num_values(DOMAIN) == 4
        embedding = model.network.embedding(native)[:, 1, :]
    assert not torch.equal(embedding[0], embedding[1])
    torch.testing.assert_close(embedding[1], (embedding[0] + embedding[2]) / 2)
    losses = model.native_loss(logits, y, auxiliary)
    assert losses["loss"].ndim == 0
    invalid = x.clone()
    invalid[0, 0] = 4
    with pytest.raises(ValueError, match="outside"):
        model(invalid)
    with pytest.raises(ValueError, match="complete frozen"):
        make_baseline(name, schema, {**config, "surprise": 1})


def test_hypergate_auxiliary_and_same_forward_native_dropout():
    schema, x, y = example()
    model = make_baseline("B01", schema, baseline_config("B01", "movielens"))
    network = model.network
    assert network.enable_domain_gate and network.enable_biasing_gate and network.enable_fusion_gate
    assert network.domain_anchor_embedding.num_embeddings == 4
    assert network.domain_anchor_embedding.padding_idx == 0
    assert network.task_anchor_embedding.num_embeddings == 2
    assert set(network.towers) == set(TASKS)

    captured = {}

    def hook(name):
        def save(_module, _args, output):
            captured.setdefault(name, []).append(output)
        return save

    handles = [
        network.domain_aug_module.register_forward_hook(hook("domain")),
        network.task_aug_module.register_forward_hook(hook("task")),
        *[network.towers[name].register_forward_hook(hook(name)) for name in TASKS],
    ]
    try:
        logits, auxiliary = model.forward_with_logits(x, y)
    finally:
        for handle in handles:
            handle.remove()
    assert all(len(outputs) == 1 for outputs in captured.values())
    scores = torch.cat([captured[name][0] for name in TASKS], dim=1)
    torch.testing.assert_close(logits, scores, atol=0, rtol=0)

    domain_aux = F.cross_entropy(
        captured["domain"][0] @ network.domain_anchor_embedding.weight[1:].T,
        model.fields.domain(x),
    )
    task_scores = captured["task"][0] @ network.task_anchor_embedding.weight.T
    task_aux = sum(F.binary_cross_entropy_with_logits(task_scores[:, t], y[:, t]) for t in range(2))
    expected_predictive = sum(F.binary_cross_entropy_with_logits(logits[:, t], y[:, t]) for t in range(2))
    cfg = model.config["model"]
    expected_aux = cfg["lambda_d"] * domain_aux + cfg["lambda_t"] * task_aux
    torch.testing.assert_close(auxiliary["auxiliary"], expected_aux, rtol=0, atol=0)
    loss = model.native_loss(logits, y, auxiliary)["loss"]
    torch.testing.assert_close(loss, expected_predictive + expected_aux, rtol=0, atol=0)
    loss.backward()
    assert network.domain_anchor_embedding.weight.grad is not None
    assert network.task_anchor_embedding.weight.grad is not None
    assert not torch.equal(model(x), model(x))
    model.eval()
    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["HyperGate", "MMoE"])
def test_gaussian_d0_live_graph_and_isolated_dropout(name):
    schema, x, y = example()
    model = make_baseline(name, schema, baseline_config(name, "movielens")).train()
    assert not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules())
    if name == "MMoE":
        assert len(model.network.experts) == 4
        assert set(model.network.gates) == set(model.network.towers) == set(TASKS)
    args = dict(dataset="movielens", seed=2022, global_step=8, kappa=.05)
    torch.manual_seed(2022)
    clean, auxiliary = model.forward_with_logits(x, y)
    state = torch.random.get_rng_state().clone()
    aug, rows = model.gaussian_logits(x, **args)
    assert torch.equal(state, torch.random.get_rng_state())
    assert rows.tolist() == [True, True, False, False, False, False]
    assert aug.shape == (2, 2)
    torch.rand(3)
    state_after_other_stream = torch.random.get_rng_state().clone()
    duplicate, duplicate_rows = model.gaussian_logits(x, **args)
    assert torch.equal(state_after_other_stream, torch.random.get_rng_state())
    torch.testing.assert_close(aug, duplicate, rtol=0, atol=0)
    assert torch.equal(rows, duplicate_rows)
    assert model.gaussian_logits(x, **{**args, "kappa": 0})[0] is None
    assert model.gaussian_logits(x[~rows], **args)[0] is None

    torch.random.set_rng_state(state)
    expected_next = model(x)
    torch.random.set_rng_state(state)
    model.gaussian_logits(x, **args)
    torch.testing.assert_close(model(x), expected_next, atol=0, rtol=0)

    objective = model.native_loss(clean, y, auxiliary, aug, rows)
    real = F.binary_cross_entropy_with_logits(clean, y, reduction="none")
    augmented_loss = F.binary_cross_entropy_with_logits(aug, y[rows], reduction="none")
    oracle = (real[~rows].sum() + .5 * real[rows].sum() + .5 * augmented_loss.sum()) / len(x)
    torch.testing.assert_close(objective["predictive"], oracle)
    assert objective.keys() == {"loss", "predictive", *auxiliary}
    objective["loss"].backward()
    embedding = model.network.embedding.embeddings["user_id"].weight
    assert embedding.grad is not None and embedding.grad[1].abs().sum() > 0


def take_step(model, driver, x, y):
    driver.zero_grad(set_to_none=True)
    logits, auxiliary = model.forward_with_logits(x, y)
    model.native_loss(logits, y, auxiliary)["loss"].backward()
    return driver.step()


@pytest.mark.parametrize("dataset,rank", [("movielens", 2), ("kuairand", 16)])
def test_autoifs_four_bias_shapes_and_native_optimizer_ownership(dataset, rank):
    schema, x, y = example(dataset)
    model = make_baseline("B02", schema, baseline_config("B02", dataset))
    network = model.network
    driver = model.make_optimizer_driver()
    assert network.lora_r == rank
    ids = [{id(p) for group in optimizer.param_groups for p in group["params"]}
           for optimizer in driver.optimizers.values()]
    assert ids[0].isdisjoint(ids[1])
    assert set.union(*ids) == {id(p) for p in model.parameters() if p.requires_grad}
    assert driver.optimizers["base"].param_groups[0]["lr"] == .0003
    assert driver.optimizers["base"].param_groups[0]["weight_decay"] == .00003
    assert driver.optimizers["gate"].param_groups[0]["lr"] == .0003 * .01
    assert driver.optimizers["gate"].param_groups[0]["weight_decay"] == 0

    driver.begin_epoch()
    assert driver.phase == "search" and model.network.temp == 1
    assert take_step(model, driver, x, y) == 2
    for key, axes, shape in [
        ("D_bias", network.D_kernels, ()),
        ("T_bias", network.T_kernels, ()),
        ("D_lora_bias", network.D_kernels, (3,)),
        ("T_lora_bias", network.T_kernels, (2,)),
    ]:
        for bias, kernel in zip(getattr(network, key), axes, strict=True):
            assert bias.shape == (*shape, kernel.shape[1])
            assert bias.grad is not None and torch.isfinite(bias.grad).all()


def test_autoifs_rewind_selector_hard_ticket_and_phase_resume():
    schema, x, y = example()
    config = baseline_config("AutoIFS", schema["dataset"])
    model = make_baseline("AutoIFS", schema, config).to(dtype=torch.float32)
    driver = model.make_optimizer_driver()
    net = model.network

    for j in range(9):
        driver.begin_epoch()
        assert net.temp == 100 ** (j / 9)
        driver.finish_epoch()
    assert driver.epoch == 10 and driver.rewind is None
    before_final = cpu_tensor_state(model)
    driver.begin_epoch()
    assert net.temp == 100 and not net.ticket
    torch.testing.assert_close(driver.rewind["network.embedding.embedding"],
                               before_final["network.embedding.embedding"], rtol=0, atol=0)

    assert take_step(model, driver, x, y) == 2
    final = cpu_tensor_state(model)
    assert not torch.equal(before_final["network.embedding.embedding"],
                           final["network.embedding.embedding"])
    saved_search_model, saved_search_driver = final, deepcopy(driver.state_dict())
    restored_search = make_baseline("AutoIFS", schema, config)
    restored_search.load_state_dict(saved_search_model)
    restored_driver = restored_search.make_optimizer_driver()
    restored_driver.load_state_dict(saved_search_driver)
    assert restored_driver.phase == "search" and restored_driver.epoch == 10
    assert len(restored_driver.optimizers["base"].state) == len(driver.optimizers["base"].state)

    driver.finish_epoch()
    restored_driver.finish_epoch()
    assert driver.phase == "reuse" and driver.epoch == 1 and net.ticket
    assert set(driver.optimizers) == {"base"}
    assert driver.optimizers["base"].param_groups[0]["lr"] == .0001
    assert driver.optimizers["base"].param_groups[0]["weight_decay"] == .0003
    assert not driver.optimizers["base"].state
    assert all(not p.requires_grad for name, p in net.named_parameters() if "gate" in name)
    selected = cpu_tensor_state(model)
    for key in selected:
        torch.testing.assert_close(selected[key], restored_search.state_dict()[key], rtol=0, atol=0)
        if key.startswith(("network.gate_head", "network.gate_hypernet")):
            torch.testing.assert_close(selected[key], final[key], rtol=0, atol=0)
        if key.startswith("network.gate_embedding"):
            torch.testing.assert_close(selected[key], final[key.replace("gate_embedding", "embedding")],
                                       rtol=0, atol=0)
    torch.testing.assert_close(selected["network.embedding.embedding"],
                               before_final["network.embedding.embedding"], rtol=0, atol=0)

    # Scaling logits with unchanged sign leaves the hard-ticket prediction invariant.
    expected = model.eval()(x)
    with torch.no_grad():
        for gate in (net.gate_head0, net.gate_head1):
            gate.weight.mul_(2)
            gate.bias.mul_(2)
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)

    restored_reuse = make_baseline("AutoIFS", schema, config)
    restored_reuse.load_state_dict(selected)
    reuse_driver = restored_reuse.make_optimizer_driver()
    reuse_driver.load_state_dict(deepcopy(driver.state_dict()))
    assert reuse_driver.phase == "reuse" and reuse_driver.epoch == 1
    torch.testing.assert_close(restored_reuse.eval()(x), expected, rtol=0, atol=0)
    assert take_step(restored_reuse, reuse_driver, x, y) == 1


def test_pinned_source_hash_rejects_mutation():
    entry = next(item for item in source_lock()["upstream"]["recstudio"]["files"]
                 if item["path"] == "LICENSE")
    with pytest.raises(ValueError, match="Upstream baseline source mismatch"):
        _verify(b"changed", entry)
