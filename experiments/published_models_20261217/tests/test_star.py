from copy import deepcopy
import math

import pytest
import torch
from torch.nn import functional as F

from experiments.published_models_20261215.data import Batch
from experiments.published_models_20261217 import STAR


SCHEMA = {
    "columns": ["item", "domain_indicator", "age"], "dense_columns": ["age"],
    "domain_column": "domain_indicator", "vocab_sizes": {"item": 7, "domain_indicator": 3},
}
ITEMS = [1.0, 0.5, 2.0, 1.5, 4.0, 3.0, 2.5]
DOMAIN_EMBEDDINGS = [0.4, 0.8, 1.2]
GAMMA = [1.2, 0.8]
BETA = [0.35, 0.25]
DOMAIN_GAMMA = [[1.5, 0.6], [1.1, 0.9], [0.4, 1.8]]
DOMAIN_BETA = [[2.1, 2.3], [2.2, 2.4], [2.5, 2.7]]
MAIN = [
    ([0.7, 0.2], 0.5, [[0.8, 0.5], [0.4, 1.4], [1.7, 0.9]], [0.1, 0.2, 0.3]),
    ([0.6], 0.4, [[0.6], [0.8], [1.2]], [0.2, 0.3, 0.4]),
    ([-0.6], -0.4, [[0.7], [1.3], [1.4]], [-0.2, -0.3, -0.4]),
]


def build():
    cfg = {**STAR.CONFIG["base"], **STAR.CONFIG["candidates"][0],
           "embedding_dim": 1, "main_hidden": [1, 1], "auxiliary_hidden": [1]}
    return STAR.build_model(SCHEMA, num_domains=3, num_tasks=1, config=cfg, train_data=None)


def set_parameters(model):
    with torch.no_grad():
        model.encoder.fields[0].weight.copy_(torch.tensor(ITEMS).reshape(-1, 1))
        model.pn.gamma.copy_(torch.tensor(GAMMA))
        model.pn.beta.copy_(torch.tensor(BETA))
        for domain in range(3):
            model.domain_embedding[domain].fill_(DOMAIN_EMBEDDINGS[domain])
            model.pn.domain_gamma[domain].copy_(torch.tensor(DOMAIN_GAMMA[domain]))
            model.pn.domain_beta[domain].copy_(torch.tensor(DOMAIN_BETA[domain]))
        for layer, (weight, bias, private_weights, private_biases) in zip(model.main, MAIN):
            layer.weight.copy_(torch.tensor(weight).reshape(-1, 1))
            layer.bias.fill_(bias)
            for domain in range(3):
                layer.domain_weight[domain].copy_(torch.tensor(private_weights[domain]).reshape(-1, 1))
                layer.domain_bias[domain].fill_(private_biases[domain])
        model.auxiliary[0].weight.copy_(torch.tensor([[0.5, 0.3, 0.7]]))
        model.auxiliary[0].bias.fill_(0.2)
        model.auxiliary[-1].weight.fill_(0.6)
        model.auxiliary[-1].bias.fill_(0.1)


def make_batch(rows, *, labels=False):
    item, age, domain = zip(*rows)
    domains = torch.tensor(domain)
    return Batch({"item": torch.tensor(item), "age": torch.tensor(age), "domain_indicator": domains},
                 torch.zeros(len(rows), 1) if labels else None, domains, torch.arange(len(rows)))


def manual_moments(rows, previous=None):
    moments = {} if previous is None else deepcopy(previous)
    for domain in range(3):
        group = [(ITEMS[item], age) for item, age, routed in rows if routed == domain]
        if group:
            columns = list(zip(*group))
            means = [sum(column) / len(group) for column in columns]
            variances = [sum((value - mean) ** 2 for value in column) / len(group)
                         for mean, column in zip(means, columns)]
            if previous is None:
                moments[domain] = (means, variances)
            else:
                moments[domain] = tuple(
                    [0.99 * old + 0.01 * stat for old, stat in zip(old_row, stat_row)]
                    for old_row, stat_row in zip(previous[domain], (means, variances))
                )
    return moments


def hand_logits(rows, moments):
    main, auxiliary = [], []
    for item, age, domain in rows:
        z = [ITEMS[item], age]
        center, variance = moments[domain]
        hidden = [(value - center[i]) / math.sqrt(variance[i] + 1e-6)
                  * GAMMA[i] * DOMAIN_GAMMA[domain][i] + BETA[i] + DOMAIN_BETA[domain][i]
                  for i, value in enumerate(z)]
        for index, (weights, bias, private_weights, private_biases) in enumerate(MAIN):
            value = (sum(value * shared * private
                         for value, shared, private in zip(hidden, weights, private_weights[domain]))
                     + bias + private_biases[domain])
            hidden = [max(value, 0.0) if index < 2 else value]
        main.append(hidden)
        auxiliary.append([0.6 * max(0.5 * z[0] + 0.3 * z[1] + 0.7 * DOMAIN_EMBEDDINGS[domain]
                                    + 0.2, 0.0) + 0.1])
    return torch.tensor(main), torch.tensor(auxiliary)


def assert_moments(model, expected):
    for domain, (means, variances) in expected.items():
        torch.testing.assert_close(model.pn.running_mean[domain], torch.tensor(means))
        torch.testing.assert_close(model.pn.running_var[domain], torch.tensor(variances))
    assert model.pn.running_mean.dtype == model.pn.running_var.dtype == torch.float32


def test_star_hand_train_pn_factorized_fc_and_auxiliary():
    model = build()
    initial = {domain: ([0.0, 0.0], [1.0, 1.0]) for domain in range(3)}
    assert_moments(model, initial)
    torch.testing.assert_close(model.pn.gamma, torch.ones(2))
    torch.testing.assert_close(model.pn.beta, torch.zeros(2))
    set_parameters(model)
    twin = build()
    twin.load_state_dict(model.state_dict())

    rows = [(0, 0.2, 1), (1, 0.4, 0), (4, 0.8, 1)]
    parts = []
    hook = model.auxiliary.register_forward_hook(lambda _, args, result: parts.append(result))
    expected_main, expected_auxiliary = hand_logits(rows, manual_moments(rows))
    logits = model(make_batch(rows))
    assert logits.shape == (3, 1) and logits.dtype == torch.float32
    assert torch.all(expected_main < 0)
    torch.testing.assert_close(parts[0], expected_auxiliary)
    torch.testing.assert_close(logits - parts[0], expected_main)
    torch.testing.assert_close(logits.sigmoid(), (expected_main + expected_auxiliary).sigmoid())
    hook.remove()
    running_moments = manual_moments(rows, initial)
    assert_moments(model, running_moments)
    shifted = twin(make_batch([rows[0], (6, 0.9, 0), rows[2]]))
    torch.testing.assert_close(shifted[[0, 2]], logits[[0, 2]])
    torch.testing.assert_close(twin.pn.running_mean[1], model.pn.running_mean[1], rtol=0, atol=0)
    torch.testing.assert_close(twin.pn.running_var[1], model.pn.running_var[1], rtol=0, atol=0)

    second = [(5, 0.1, 0), (3, 0.7, 2), (2, 0.6, 2)]
    expected_main, expected_auxiliary = hand_logits(second, manual_moments(second))
    torch.testing.assert_close(model(make_batch(second)), expected_main + expected_auxiliary)
    assert_moments(model, manual_moments(second, running_moments))


def test_star_pn_batch_statistics_keep_gradients():
    model = build()
    set_parameters(model)
    values = torch.tensor([[1.0, 2.0], [2.0, 4.0], [6.0, 3.0]], requires_grad=True)
    weights = [0.4, -0.3, 1.2]
    (model.pn(values, 1)[:, 0] * torch.tensor(weights)).sum().backward()
    centered = [-2.0, -1.0, 3.0]
    variance = sum(value ** 2 for value in centered) / 3
    correlation = sum(a * b for a, b in zip(weights, centered)) / 3
    std = math.sqrt(variance + 1e-6)
    expected = [GAMMA[0] * DOMAIN_GAMMA[1][0] / std
                * (weight - sum(weights) / 3 - value * correlation / (std ** 2))
                for weight, value in zip(weights, centered)]
    torch.testing.assert_close(values.grad[:, 0], torch.tensor(expected))
    torch.testing.assert_close(values.grad[:, 1], torch.zeros(3))
    assert not model.pn.running_mean.requires_grad and not model.pn.running_var.requires_grad


def test_star_eval_frozen_statistics_batch_invariance_and_restore():
    model = build().eval()
    set_parameters(model)
    moments = {0: ([0.2, 0.8], [1.2, 2.2]), 1: ([1.1, 0.4], [0.6, 1.3]),
               2: ([0.5, 0.2], [2.2, 0.7])}
    for domain, (mean, variance) in moments.items():
        model.pn.running_mean[domain].copy_(torch.tensor(mean))
        model.pn.running_var[domain].copy_(torch.tensor(variance))
    frozen = deepcopy(model.state_dict())
    rows = [(1, 0.4, 0), (0, 0.2, 1), (4, 0.8, 1), (2, 0.6, 2)]
    reordered = [3, 1, 0, 2]
    restored = build().eval()
    restored.load_state_dict(frozen, strict=True)
    with torch.no_grad():
        main, auxiliary = hand_logits(rows, moments)
        joint = model(make_batch(rows))
        torch.testing.assert_close(joint, main + auxiliary)
        for companions in [[], [rows[0]], [rows[2]], [rows[0], rows[2]]]:
            alone = model(make_batch([rows[1], *companions]))
            torch.testing.assert_close(alone[0], joint[1])
        torch.testing.assert_close(model(make_batch([rows[i] for i in reordered])), joint[reordered])
        torch.testing.assert_close(restored(make_batch(rows)), joint, rtol=0, atol=0)
    torch.testing.assert_close(model.pn.running_mean, frozen["pn.running_mean"], rtol=0, atol=0)
    torch.testing.assert_close(model.pn.running_var, frozen["pn.running_var"], rtol=0, atol=0)
    assert all(p.data_ptr() != q.data_ptr() for p, q in zip(model.parameters(), restored.parameters()))
    assert all(p.data_ptr() != q.data_ptr() for p, q in zip(model.buffers(), restored.buffers()))


def private_parameters(model, domain):
    return [model.domain_embedding[domain], model.pn.domain_gamma[domain], model.pn.domain_beta[domain],
            *(p for layer in model.main for p in (layer.domain_weight[domain], layer.domain_bias[domain]))]


def test_star_absent_domain_preserves_parameters_buffers_and_warm_adam_state():
    model = build()
    set_parameters(model)
    cfg = STAR.CONFIG["base"]
    optimizer = torch.optim.Adam(model.parameters(), lr=STAR.CONFIG["candidates"][0]["lr"],
                                 betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"],
                                 weight_decay=cfg["adam_weight_decay"])
    nearby = make_batch([(0, 0.2, 0), (4, 0.8, 0), (2, 0.6, 0)], labels=True)
    optimizer.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(model(nearby), nearby.y).backward()
    for parameter in [model.pn.gamma, model.pn.beta, *(layer.weight for layer in model.main),
                      *model.auxiliary.parameters(), *private_parameters(model, 0)]:
        assert parameter.grad is not None and parameter.grad.count_nonzero()
    assert all(parameter.grad is None for parameter in private_parameters(model, 1))
    optimizer.step()

    tracked = [(p, p.detach().clone(), deepcopy(optimizer.state[p]))
               for p in private_parameters(model, 0)]
    assert all(state["exp_avg"].count_nonzero() and state["exp_avg_sq"].count_nonzero()
               for _, _, state in tracked)
    assert all(state["step"].item() == 1 for _, _, state in tracked)
    stats = (model.pn.running_mean.detach().clone(), model.pn.running_var.detach().clone())
    other = make_batch([(3, 0.7, 1)], labels=True)
    optimizer.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(model(other), other.y).backward()
    assert all(parameter.grad is None for parameter, _, _ in tracked)
    optimizer.step()

    for parameter, value, state in tracked:
        torch.testing.assert_close(parameter, value, rtol=0, atol=0)
        for key, original in state.items():
            torch.testing.assert_close(optimizer.state[parameter][key], original, rtol=0, atol=0)
    torch.testing.assert_close(model.pn.running_mean[[0, 2]], stats[0][[0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(model.pn.running_var[[0, 2]], stats[1][[0, 2]], rtol=0, atol=0)
    assert model.pn.running_var[1, 0].item() == pytest.approx(0.99)
    assert optimizer.state[model.domain_embedding[1]]["step"].item() == 1
    assert all(parameter not in optimizer.state for parameter in private_parameters(model, 2))


def test_star_train_positions_keep_each_domain_tail_and_route_rng():
    domains = torch.tensor([2, 1, 0, 1, 0, 2, 1, 0, 0, 2, 0])
    generator = torch.Generator().manual_seed(2022)
    comparison = torch.Generator().manual_seed(2022)
    sequences = []
    for _ in range(2):
        actual = list(STAR.iter_train_positions(domains, 2, generator))
        expected = []
        for domain in range(3):
            indices = [i for i, observed in enumerate(domains.tolist()) if observed == domain]
            ordered = [indices[i] for i in torch.randperm(len(indices), generator=comparison).tolist()]
            expected.extend(ordered[i:i + 2] for i in range(0, len(ordered), 2))
        expected = [expected[i] for i in torch.randperm(len(expected), generator=comparison).tolist()]
        sequence = [positions.tolist() for positions in actual]
        assert sequence == expected
        assert all(positions.dtype == torch.long and positions.ndim == 1 and positions.device.type == "cpu"
                   for positions in actual)
        assert all(domains[positions].unique().numel() == 1 for positions in actual)
        assert sorted(domains[positions[0]].item() for positions in actual if len(positions) == 1) == [0, 1, 2]
        assert sorted(torch.cat(actual).tolist()) == list(range(len(domains)))
        sequences.append(sequence)
    assert sequences[0] != sequences[1]
    assert STAR.ROUTING == "mdr"
    for shape in [(1, 1), (3, 2)]:
        with pytest.raises(ValueError):
            STAR.build_model(SCHEMA, num_domains=shape[0], num_tasks=shape[1], config={}, train_data=None)
