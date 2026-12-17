import math

import pytest
import torch
from torch.nn import functional as F

from experiments.published_models_20261215.data import Batch
from experiments.published_models_20261217 import MMoE, PLE
from experiments.published_models_20261217.layers import mix_experts


SCHEMA = {
    "columns": ["item", "domain_indicator"], "dense_columns": [],
    "domain_column": "domain_indicator", "vocab_sizes": {"item": 4, "domain_indicator": 3},
}


def build(package, schema=SCHEMA, **overrides):
    return package.build_model(
        schema, num_domains=1, num_tasks=2, train_data=None,
        config={**package.CONFIG["base"], **package.CONFIG["candidates"][0], **overrides},
    )


def batch(count=2):
    domains = torch.ones(count, dtype=torch.long)
    return Batch({"item": torch.arange(count), "domain_indicator": domains},
                 torch.zeros(count, 2), domains, torch.arange(count))


def hand_mix(values, logits):
    unnormalized = [math.exp(logit) for logit in logits]
    weights = [value / sum(unnormalized) for value in unnormalized]
    return sum(value * weight for value, weight in zip(values, weights))


def task_towers(model):
    with torch.no_grad():
        model.towers[0][0].weight.fill_(0.7)
        model.towers[0][0].bias.fill_(0.1)
        model.towers[0][-1].weight.fill_(0.8)
        model.towers[0][-1].bias.fill_(0.2)
        model.towers[1][0].weight.fill_(0.5)
        model.towers[1][0].bias.fill_(0.3)
        model.towers[1][-1].weight.fill_(-0.6)
        model.towers[1][-1].bias.fill_(0.1)
        model.encoder.fields[0].weight.copy_(torch.arange(1, 5).reshape(-1, 1))
        model.encoder.fields[1].weight.fill_(0.5)


def hand_towers(values):
    return [[0.8 * max(0.7 * task0 + 0.1, 0) + 0.2,
             -0.6 * max(0.5 * task1 + 0.3, 0) + 0.1] for task0, task1 in values]


def assert_gradient(module, active):
    parameters = tuple(module.parameters())
    assert parameters
    assert all(bool(p.grad is not None and p.grad.count_nonzero()) == active for p in parameters)


def test_expert_axis_probabilities():
    logits = [[-0.3, 0.8, 0.2], [0.4, -0.1, 0.2]]
    expected = [[math.exp(value) / sum(map(math.exp, row)) for value in row] for row in logits]
    basis_experts = torch.eye(3).expand(2, -1, -1)
    probabilities = mix_experts(basis_experts, torch.tensor(logits))
    torch.testing.assert_close(probabilities, torch.tensor(expected))
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))


@pytest.mark.parametrize("package", [MMoE, PLE])
def test_mtl_input_order_dense_oov_and_route_contract(package):
    schema = {**SCHEMA, "columns": ["item", "age", "domain_indicator"], "dense_columns": ["age"]}
    model = build(package, schema, embedding_dim=2)
    src = batch()
    with torch.no_grad():
        model.encoder.fields[0].weight[0] = torch.tensor([2.0, 3.0])
        model.encoder.fields[1].weight.copy_(torch.tensor([[2.0], [4.0]]))
        model.encoder.fields[1].bias.copy_(torch.tensor([1.0, -1.0]))
        model.encoder.fields[2].weight[1] = torch.tensor([4.0, 5.0])
    values = model.encoder({**src.x, "age": torch.tensor([0.25, 0.0])})
    torch.testing.assert_close(values[0], torch.tensor([2.0, 3.0, 1.5, 0.0, 4.0, 5.0]))
    values.sum().backward()
    torch.testing.assert_close(model.encoder.fields[0].weight.grad[0], torch.ones(2))
    assert package.ROUTING == "mtl"
    for shape in [(3, 2), (1, 1)]:
        with pytest.raises(ValueError):
            package.build_model(schema, num_domains=shape[0], num_tasks=shape[1],
                                config={}, train_data=None)


def test_mmoe_hand_mixture_singleton_and_gradients():
    model = build(MMoE, embedding_dim=1, expert_hidden=1, tower_hidden=[1], num_experts=2)
    task_towers(model)
    gate_weights = [[[0.25, 0.4], [-0.15, 0.1]], [[-0.2, 0.75], [0.35, 0.05]]]
    with torch.no_grad():
        model.experts[0][0].weight.copy_(torch.tensor([[0.3, 0.2]]))
        model.experts[0][0].bias.fill_(0.4)
        model.experts[1][0].weight.copy_(torch.tensor([[0.7, 0.1]]))
        model.experts[1][0].bias.fill_(0.55)
        for gate, weights in zip(model.gates, gate_weights):
            gate.weight.copy_(torch.tensor(weights))
            assert gate.bias is None

    expected_mixes = []
    for item in (1.0, 2.0):
        experts = [max(0.3 * item + 0.2 * 0.5 + 0.4, 0),
                   max(0.7 * item + 0.1 * 0.5 + 0.55, 0)]
        expected_mixes.append([
            hand_mix(experts, [a * item + b * 0.5 for a, b in weights]) for weights in gate_weights
        ])
    mixtures = []
    hooks = [tower.register_forward_pre_hook(lambda _, args: mixtures.append(args[0]))
             for tower in model.towers]
    output = model(batch())
    for hook in hooks:
        hook.remove()
    torch.testing.assert_close(torch.cat(mixtures, dim=1), torch.tensor(expected_mixes))
    torch.testing.assert_close(output, torch.tensor(hand_towers(expected_mixes)))

    for task in (0, 1):
        model.zero_grad(set_to_none=True)
        single = batch(1)
        logits = model(single)
        assert logits.shape == (1, 2) and logits.dtype == torch.float32
        torch.testing.assert_close(logits, output[:1])
        F.binary_cross_entropy_with_logits(logits[:, task], single.y[:, task]).backward()
        assert_gradient(model.experts, True)
        for target in (0, 1):
            assert_gradient(model.gates[target], target == task)
            assert_gradient(model.towers[target], target == task)


def ple_gate_rows(target, count, width):
    return [[(0.15 + target * 0.05) * (index - 1), *([0.08 * index] if width == 2 else [])]
            for index in range(count)]


def hand_ple_layer(streams, propagate_shared):
    groups = []
    for group, (value, *extra) in enumerate(streams):
        groups.append([
            max((0.2 + 0.1 * index) * value + 0.3 + 0.07 * index + 0.1 * sum(extra), 0)
            for index in range(2 * group, 2 * group + 2)
        ])
    candidates = [groups[0] + groups[2], groups[1] + groups[2]]
    if propagate_shared:
        candidates.append(groups[0] + groups[1] + groups[2])
    return [hand_mix(experts, [sum(a * b for a, b in zip(row, streams[target]))
                              for row in ple_gate_rows(target, len(experts), len(streams[target]))])
            for target, experts in enumerate(candidates)]


def test_ple_hand_extraction_singleton_registration_and_gradients():
    model = build(PLE, embedding_dim=1, expert_hidden=[1, 1], tower_hidden=[1], experts_per_group=2)
    task_towers(model)
    for layer, width in [(model.first_layer, 2), (model.final_layer, 1)]:
        with torch.no_grad():
            for group, experts in enumerate(layer.experts):
                for offset, expert in enumerate(experts):
                    i = 2 * group + offset
                    expert[0].weight.copy_(torch.tensor([[0.2 + 0.1 * i] + [0.1] * (width - 1)]))
                    expert[0].bias.fill_(0.3 + 0.07 * i)
            gates = list(layer.task_gates)
            if layer.shared_gate is not None:
                gates.append(layer.shared_gate)
            for target, gate in enumerate(gates):
                assert gate.bias is None
                gate.weight.copy_(torch.tensor(ple_gate_rows(target, gate.out_features, width)))

    expected_first = [hand_ple_layer([(value, 0.5)] * 3, True) for value in (1.0, 2.0)]
    expected_final = [hand_ple_layer([(value,) for value in streams], False)
                      for streams in expected_first]
    streams = []
    hooks = [layer.register_forward_hook(lambda _, args, result: streams.append(result))
             for layer in (model.first_layer, model.final_layer)]
    logits = model(batch())
    for hook in hooks:
        hook.remove()
    torch.testing.assert_close(torch.cat(streams[0], dim=1), torch.tensor(expected_first))
    torch.testing.assert_close(torch.cat(streams[1], dim=1), torch.tensor(expected_final))
    torch.testing.assert_close(logits, torch.tensor(hand_towers(expected_final)))
    params = dict(model.named_parameters())
    assert "first_layer.shared_gate.weight" in params
    assert model.final_layer.shared_gate is None
    assert all("final_layer.shared_gate" not in name for name in params)
    for layer in ("first_layer", "final_layer"):
        for group in range(3):
            for expert in range(2):
                assert f"{layer}.experts.{group}.{expert}.0.weight" in params
        for task in range(2):
            assert f"{layer}.task_gates.{task}.weight" in params

    single = batch(1)
    for task in (0, 1):
        model.zero_grad(set_to_none=True)
        output = model(single)
        assert output.shape == (1, 2) and output.dtype == torch.float32
        torch.testing.assert_close(output, logits[:1])
        F.binary_cross_entropy_with_logits(output[:, task], single.y[:, task]).backward()
        assert_gradient(model.first_layer.experts, True)
        assert_gradient(model.first_layer.shared_gate, True)
        assert_gradient(model.final_layer.experts[2], True)
        for target in (0, 1):
            assert_gradient(model.first_layer.task_gates[target], target == task)
            assert_gradient(model.final_layer.experts[target], target == task)
            assert_gradient(model.final_layer.task_gates[target], target == task)
            assert_gradient(model.towers[target], target == task)


def test_ple_equation_10_task_losses_and_epoch_weights():
    output = torch.tensor([[0.0, math.log(2)]], requires_grad=True)
    for decay, third_epoch in [([1.0, 1.0], [0.5, 0.5]), ([0.8, 1.1], [0.32, 0.605])]:
        model = build(PLE, task_loss_decay=decay, embedding_dim=1, expert_hidden=[1, 1],
                      tower_hidden=[1], experts_per_group=2)
        for epoch, weights in [(1, [0.5, 0.5]), (3, third_epoch)]:
            for batch_index in (0, 2):
                loss = model.training_loss(batch(1), output, epoch=epoch, batch_index=batch_index)
                assert loss["task0_bce"].item() == pytest.approx(math.log(2))
                assert loss["task1_bce"].item() == pytest.approx(math.log(3))
                assert loss["task0_weight"].item() == pytest.approx(weights[0])
                assert loss["task1_weight"].item() == pytest.approx(weights[1])
                assert loss["loss"].item() == pytest.approx(weights[0] * math.log(2)
                                                             + weights[1] * math.log(3))
                assert loss["loss"].requires_grad
