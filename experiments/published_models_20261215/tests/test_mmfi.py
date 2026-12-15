from copy import deepcopy
from importlib import import_module
from io import BytesIO
from itertools import combinations
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


package = import_module("experiments.published_models_20261215.MMFI")


def fixture(*, movielens=True, hard_sparse=True, dtype=torch.float32):
    names = [f"field{index}" for index in range(6 if movielens else 33)]
    schema = {
        "sparse_columns": [*names, "domain_indicator"],
        "dense_columns": ["age"] if movielens else [],
        "domain_column": "domain_indicator",
        "vocab_sizes": {name: 3 for name in [*names, "domain_indicator"]},
    }
    batch = SimpleNamespace(
        x={name: torch.tensor([0, 1, 2, 1]) for name in names},
        domain=torch.tensor([1, 0, 1, 2]),
        y=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=dtype),
    )
    if movielens:
        batch.x["age"] = torch.tensor([0.0, 0.2, 0.5, 0.9], dtype=dtype)
    model = package.build_model(schema, num_domains=3, num_tasks=2, train_data=None,
                                config={**package.CONFIG, "hard_sparse": hard_sparse}).to(dtype=dtype)
    return model, batch


def _upstream_recurrence(model, batch):
    categorical = torch.stack([batch.x[name] for name in model.categorical_fields], dim=1)
    dense = torch.stack([batch.x[name] for name in model.dense_fields], dim=1)
    pair_fields = model.pairs.embed(categorical, dense)
    field_tokens = model.fields.embed(categorical, dense)
    pair_tokens = torch.stack([pair_fields[:, i] * pair_fields[:, j]
                               for i, j in combinations(range(model.num_fields), 2)], dim=1) * model.pair_scale
    selector = F.one_hot(batch.domain, 3).to(dtype=pair_tokens.dtype)

    def mixture(tokens, stream, local, gate, context):
        bottom = stream.bottom(tokens)
        experts = [F.linear(bottom, weight, bias)
                   for group, count in ((stream.shared_experts, 4), (local, 2))
                   for weight, bias in zip(group.weight.chunk(count), group.bias.chunk(count))]
        gate_input = torch.cat((context[:, None].expand(-1, tokens.shape[1], -1), tokens), dim=2)
        weights = gate(gate_input).softmax(2)
        return (torch.stack(experts, dim=2) * weights.unsqueeze(-1)).sum(dim=2).flatten(1)

    outputs = []
    for task in range(2):
        context = model.domain_embedding(batch.domain) * model.task_embedding.weight[task]
        context = context * (selector @ model.context_scale[task])
        pair_values, field_values = [], []
        for domain in range(3):
            cell = model.cells[domain][task]
            scores = cell.pair_scores(mixture(pair_tokens, model.pairs, cell.pair_experts, cell.gate, context))
            fields = cell.field_scores(mixture(field_tokens, model.fields, cell.field_experts, cell.gate, context))
            fields = fields.softmax(dim=1)
            torch.testing.assert_close(fields.sum(1), torch.ones_like(fields[:, 0]))
            if model.hard_sparse:
                weights = scores.tanh().relu()
                assert torch.equal(weights == 0, scores <= 0)
                masked_values = weights.unsqueeze(-1) * pair_tokens
                assert torch.count_nonzero(masked_values[weights == 0]) == 0
                pair_values.append(cell.pair_reduce(masked_values.transpose(1, 2)).squeeze(-1))
            else:
                weights = scores.softmax(dim=1)
                torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
                pair_values.append((weights.unsqueeze(-1) * pair_tokens).sum(1))
            field_values.append((fields.unsqueeze(-1) * field_tokens).sum(1))
        pairs = torch.einsum("bd,dbf->bf", selector, torch.stack(pair_values))
        fields = torch.einsum("bd,dbf->bf", selector, torch.stack(field_values))
        outputs.append(model.towers[task](torch.cat((pairs, fields + selector @ model.cell_bias[task]), dim=1)))
    return torch.cat(outputs, dim=1)


@pytest.mark.parametrize("hard_sparse", [True, False])
def test_source_branches_statistics_and_gradients(hard_sparse):
    torch.manual_seed(63)
    model, batch = fixture(hard_sparse=hard_sparse, dtype=torch.float64)
    with torch.no_grad():
        model.cell_bias.normal_()
    source_recurrence = deepcopy(model)
    actual = model(batch)
    expected = _upstream_recurrence(source_recurrence, batch)
    torch.testing.assert_close(actual["logits"], expected)
    pairs = list(zip(*model.pair_indices.tolist()))
    assert pairs == list(combinations(range(7), 2))

    loss = model.training_loss(batch, actual, epoch=1, batch_index=0)["loss"]
    reference_loss = F.binary_cross_entropy_with_logits(expected, batch.y)
    torch.testing.assert_close(loss, reference_loss)
    loss.backward()
    reference_loss.backward()
    for (name, actual_param), (_, ref_param) in zip(model.named_parameters(), source_recurrence.named_parameters(), strict=True):
        assert actual_param.grad is not None, name
        torch.testing.assert_close(actual_param.grad, ref_param.grad, atol=1e-9, rtol=1e-7, msg=name)
    for (name, actual_buffer), (_, ref_buffer) in zip(model.named_buffers(), source_recurrence.named_buffers(), strict=True):
        torch.testing.assert_close(actual_buffer, ref_buffer, msg=name)

    old_gate = model.cells[1][0].gate.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    optimizer.step()
    assert not torch.equal(model.cells[1][0].gate.weight, old_gate)


def test_schema_singleton_checkpoint_and_eval_mask_totals():
    torch.manual_seed(103)
    model, batch = fixture()
    kuairand, kuai_batch = fixture(movielens=False)
    assert (model.num_fields, model.num_pairs) == (7, 21)
    assert (kuairand.num_fields, kuairand.num_pairs) == (33, 528)
    assert kuairand.pairs.dense_projection is None and kuairand.fields.dense_projection is None
    kuai_prediction = kuairand(kuai_batch)
    assert kuai_prediction["logits"].shape == (4, 2)
    kuairand.training_loss(kuai_batch, kuai_prediction, epoch=1, batch_index=0)["loss"].backward()

    model(batch)
    singleton = SimpleNamespace(x={name: values[:1] for name, values in batch.x.items()},
                                domain=batch.domain[:1], y=batch.y[:1])
    before = {name: values.clone() for name, values in model.named_buffers()}
    prediction = model(singleton)
    assert prediction["logits"].shape == (1, 2)
    model.training_loss(singleton, prediction, epoch=1, batch_index=1)["loss"].backward()
    for name, values in model.named_buffers():
        torch.testing.assert_close(values, before[name])
    assert model.towers[0][1].bias.grad.abs().sum() > 0

    with torch.no_grad():
        for domain in range(3):
            for task in range(2):
                pair_linear, pair_bn = model.cells[domain][task].pair_scores
                pair_linear.weight.zero_()
                pair_linear.bias.fill_(-2.0)
                count = domain * 2 + task + 1
                pair_linear.bias[:count] = 2.0
                pair_linear.bias[count] = 0.0
                pair_bn.running_mean.zero_()
                pair_bn.running_var.fill_(1.0)
    model.eval()
    evaluated = model(batch)
    torch.testing.assert_close(evaluated["logits"], _upstream_recurrence(model, batch))
    torch.testing.assert_close(evaluated["metrics"]["zero_masks"], torch.tensor([[20, 19], [36, 34], [16, 15]]))
    torch.testing.assert_close(evaluated["metrics"]["total_masks"], torch.tensor([[21, 21], [42, 42], [21, 21]]))
    torch.testing.assert_close(model(singleton)["logits"], evaluated["logits"][:1])

    state = BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    restored, _ = fixture()
    restored.load_state_dict(torch.load(state))
    torch.testing.assert_close(restored.eval()(batch), evaluated)
