"""CPU fixtures for HiNet source parity and the EXP088 adapter contract."""

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.published_models_20261215 import HiNet as adapter, runner
from experiments.published_models_20261215.data import Packed
from experiments.published_models_20261215.HiNet import run


CPU = torch.device("cpu")
DOMAIN = "domain_indicator"


def schema(columns, vocab_sizes):
    return {"columns": columns, "vocab_sizes": vocab_sizes, "domain_column": DOMAIN,
            "sparse_columns": [name for name in columns if name in vocab_sizes],
            "dense_columns": [name for name in columns if name not in vocab_sizes]}


SMALL_SCHEMA = schema(["item", "age", "user", DOMAIN], {"item": 7, "user": 6, DOMAIN: 3})
ML_SCHEMA = schema(
    ["user_id", "movie_id", "gender", "age", "occupation", "zip", "cate_id", DOMAIN],
    dict(user_id=5401, movie_id=3663, gender=3, occupation=22, zip=3201,
         cate_id=19, domain_indicator=3),
)
KR_VOCAB = dict(
    user_active_degree=10, is_live_streamer=3, is_video_author=3, follow_user_num_range=9,
    fans_user_num_range=10, friend_user_num_range=8, register_days_range=9,
    **{f"onehot_feat{i}": size for i, size in enumerate(
        (3, 8, 50, 1461, 17, 35, 4, 119, 455, 8, 6, 6, 4, 4, 4, 4, 4, 4))},
    video_type=4, upload_dt=4, upload_type=15, server_width=157, server_height=121,
    music_type=7, tag=112, counts=126, domain_indicator=3,
)
KR_SCHEMA = schema(list(KR_VOCAB), KR_VOCAB)


def fixture(spec=SMALL_SCHEMA, count=5):
    rows = np.arange(count, dtype=np.int64)
    domains = np.array([0, 1, 2, 2, 1])[rows % 5]
    x = np.empty((count, len(spec["columns"])), dtype=np.float32)
    for i, name in enumerate(spec["columns"]):
        if name == DOMAIN:
            x[:, i] = domains
        elif name in spec["dense_columns"]:
            x[:, i] = rows / count
        else:
            x[:, i] = rows % spec["vocab_sizes"][name]
    y = np.column_stack((rows % 2, (rows // 2) % 2)).astype(np.float32)
    return Packed(spec, (x, y, rows + 100))


def make_model(spec=SMALL_SCHEMA):
    torch.manual_seed(92)
    return adapter.build_model(spec, num_domains=3, num_tasks=2,
                               config=adapter.CONFIG, train_data=None)


def positive_parameters(model):
    # Nondegenerate activations make gradient routing observable in every block.
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.uniform_(0.05 / layer.in_features, 0.5 / layer.in_features)
                layer.bias.uniform_(0.05, 0.25)
        model.san[-2].bias.copy_(torch.tensor([7.0, 0.15, 0.32]))
        model.input_scale.uniform_(0.9, 1.1)
        model.input_bias.uniform_(-0.1, 0.1)


def affine(x, layer):
    return x @ layer.weight.T + layer.bias


def reference_relu_layers(x, layers):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            x = affine(x, layer).clamp_min(0)
    return x


def reference_encode(model, batch, spec):
    raw = torch.cat([
        batch.x[name].reshape(-1, 1) if name in spec["dense_columns"]
        else model.embeddings[name].weight[batch.x[name]]
        for name in spec["columns"] if name != spec["domain_column"]
    ], dim=-1).float()
    return model.input_scale * raw * math.sqrt(1 / 1.001) + model.input_bias


def reference_sei(x, block):
    scores = affine(x, block.gate).clamp_min(0)
    weights = torch.exp(scores) / torch.exp(scores).sum(-1, keepdim=True)
    return sum(weights[:, k:k + 1] * reference_relu_layers(x, expert)
               for k, expert in enumerate(block.experts))


def reference_scenarios(model, encoded, domain):
    scenario_values = [reference_sei(encoded, block) for block in model.domain_sei]
    shared = reference_sei(encoded, model.shared_sei)
    scores = reference_relu_layers(model.scenario_embedding.weight[domain], model.san)
    weights = torch.exp(scores) / torch.exp(scores).sum(-1, keepdim=True)
    transfer = torch.stack([
        sum(weights[row, d] * scenario_values[d][row] for d in range(3) if d != active)
        for row, active in enumerate(domain.tolist())
    ])
    current = torch.stack([scenario_values[d][row] for row, d in enumerate(domain.tolist())])
    return torch.cat((transfer, current, shared), dim=1), weights


def reference_logits(model, features):
    outputs = []
    for gate, private, tower in zip(model.cgc_gates, model.cgc_private, model.towers, strict=True):
        candidates = [reference_relu_layers(features, expert)
                      for expert in [*private, *model.cgc_shared]]
        scores = affine(features, gate).clamp_min(0)
        exp_scores = torch.exp(scores)
        mix = sum(exp_scores[:, k:k + 1] * candidate for k, candidate in enumerate(candidates))
        mix = mix / exp_scores.sum(-1, keepdim=True)
        outputs.append(affine(reference_relu_layers(mix, tower[0]), tower[1]))
    return torch.cat(outputs, dim=1).reshape(len(features), 3, 2)


@pytest.mark.parametrize("spec,width", [(ML_SCHEMA, 193), (KR_SCHEMA, 1056)])
def test_schema_order_oov_initialization_and_label_free_tail(spec, width):
    data = fixture(spec)
    model = make_model(spec)
    batch = data.batch(slice(0, 1), CPU, labels=False)
    assert batch.y is None
    assert model.encode(batch.x).shape == (1, width)
    assert set(model.embeddings) == set(spec["sparse_columns"]) - {DOMAIN}
    for table in [*model.embeddings.values(), model.scenario_embedding]:
        assert table.padding_idx is None
        assert table.weight[0].count_nonzero() == table.embedding_dim
        assert table.weight.abs().max() <= 2 / math.sqrt(table.embedding_dim)
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            assert not layer.bias.count_nonzero()
            assert layer.weight.abs().max() <= math.sqrt(6 / (layer.in_features + layer.out_features))
    torch.testing.assert_close(model.encode(batch.x), reference_encode(model, batch, spec))
    with torch.no_grad():
        model.eval()
        logits = model(batch)
        assert logits.shape == (1, 2) and logits.dtype == torch.float32
        spoofed = replace(batch, x=dict(batch.x, domain_indicator=torch.tensor([2])))
        torch.testing.assert_close(model(spoofed), logits, rtol=0, atol=0)
        torch.testing.assert_close(model(batch), logits, rtol=0, atol=0)
    assert json.loads(json.dumps(model.reporting_metadata)) == model.reporting_metadata


def test_forward_and_observed_bce_gradients_match_reference():
    batch = fixture().batch(slice(None), CPU)
    model = make_model().eval()
    positive_parameters(model)
    encoded = reference_encode(model, batch, SMALL_SCHEMA)
    torch.testing.assert_close(model.encode(batch.x), encoded)
    for block in [model.shared_sei, *model.domain_sei]:
        torch.testing.assert_close(block(encoded), reference_sei(encoded, block))
    features, attention = reference_scenarios(model, encoded, batch.domain)
    assert attention[0, 0] > 0.99
    san_scores = reference_relu_layers(model.scenario_embedding.weight[batch.domain], model.san)
    torch.testing.assert_close(model.san(model.scenario_embedding(batch.domain)), san_scores)
    actual_features = model.scenario_features(encoded, batch.domain)
    torch.testing.assert_close(actual_features, features)
    # For row 0, exclusion before softmax would divide transfer by this mass.
    renormalized = features[0, :64] / attention[0, 1:].sum()
    assert torch.linalg.vector_norm(renormalized) > 100 * torch.linalg.vector_norm(features[0, :64])
    all_logits = reference_logits(model, features)
    torch.testing.assert_close(model.all_logits(actual_features), all_logits)
    expected = torch.stack([all_logits[i, d] for i, d in enumerate(batch.domain.tolist())])
    logits = model(batch)
    torch.testing.assert_close(logits, expected)
    parts = model.training_loss(batch, logits, epoch=1, batch_index=0)
    elements = F.softplus(expected) - batch.y * expected
    for d in range(3):
        for t in range(2):
            torch.testing.assert_close(parts[f"bce_d{d}_t{t}"],
                                       elements[batch.domain == d, t].sum() / len(batch.rows))
    ref_loss = elements.sum() / len(batch.rows)
    torch.testing.assert_close(parts["loss"], ref_loss)
    torch.testing.assert_close(parts["bce_sum"], ref_loss)
    ref_gradients = torch.autograd.grad(ref_loss, tuple(model.parameters()))
    parts["loss"].backward()
    for parameter, gradient in zip(model.parameters(), ref_gradients, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, rtol=3e-4, atol=1e-8)
    assert model.embeddings["item"].weight.grad[0].abs().sum() > 0


def test_singleton_supervision_routes_gradients_to_observed_heads_and_san_sources():
    batch = fixture().batch(slice(1, 2), CPU)
    model = make_model().eval()
    positive_parameters(model)
    parts = model.training_loss(batch, model(batch), epoch=1, batch_index=0)
    parts["loss"].backward()
    for h in range(6):
        active = h in (2, 3)
        for component in (model.cgc_private[h], model.cgc_gates[h], model.towers[h]):
            magnitude = sum(parameter.grad.abs().sum() for parameter in component.parameters())
            assert bool(magnitude > 0) == active
    for component in [*model.cgc_shared, model.shared_sei, *model.domain_sei, model.san]:
        assert sum(parameter.grad.abs().sum() for parameter in component.parameters()) > 0
    assert model.scenario_embedding.weight.grad[1].abs().sum() > 0
    assert model.scenario_embedding.weight.grad[[0, 2]].count_nonzero() == 0
    assert all(parts[f"bce_d{d}_t{t}"].item() == 0 for d in (0, 2) for t in range(2))


def test_cgc_expert_axis_corrects_literal_singleton_softmax():
    model = make_model().eval()
    features = torch.ones(1, 192)
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    values = torch.arange(1.0, 5.0).view(1, 4, 1).expand(-1, -1, 64)
    literal_weights = scores.unsqueeze(-1).softmax(dim=-1)
    torch.testing.assert_close(literal_weights, torch.ones_like(literal_weights))
    literal_output = (values * literal_weights).sum(dim=1)
    torch.testing.assert_close(literal_output, values.sum(dim=1))
    assert torch.autograd.grad(literal_output.sum(), scores)[0].count_nonzero() == 0

    captured = []
    modules = [*model.cgc_private[0], *model.cgc_shared]
    for k, expert in enumerate(modules):
        expert.register_forward_hook(lambda module, inputs, result, k=k: values[:, k])
    model.cgc_gates[0].register_forward_hook(lambda module, inputs, result: scores)

    def capture(module, inputs):
        captured.append(inputs[0])

    model.towers[0].register_forward_pre_hook(capture)
    model.all_logits(features)
    weights = scores.softmax(dim=1)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(1))
    torch.testing.assert_close(captured[0], (values * weights.unsqueeze(-1)).sum(dim=1))
    assert torch.autograd.grad(captured[0].sum(), scores)[0].abs().sum() > 0
    scores = scores.detach().flip(1)
    model.all_logits(features)
    assert not torch.allclose(captured[0], captured[1])


def test_joint_tail_dropout_and_repeatable_ram_restore(tmp_path):
    config = runner.resolved_config(adapter, None)
    population = SimpleNamespace(features=SMALL_SCHEMA, manifest={"dataset": "fixture"}, identity={})
    packed = fixture(count=config["batch_size"] + 1)
    members = runner.build_members(adapter, config, population, packed, 2022,
                                   config["learning_rates"][0], CPU, tmp_path)
    assert len(members) == 1
    member = members[0]
    assert (member.domain, member.task) == (None, None)
    batches = list(runner.batches(member, packed, member.positions(packed), config["batch_size"], CPU))
    assert [len(batch.rows) for batch in batches] == [4096, 1]
    assert torch.equal(torch.cat([batch.rows for batch in batches]), packed.rows)
    assert torch.equal(torch.cat([batch.y for batch in batches]), packed.y)

    packed = fixture()
    config = dict(config, batch_size=4)
    model = member.model
    full_batch = packed.batch(slice(None), CPU)
    model.train()
    encoded = model.encode(full_batch.x)
    torch.manual_seed(11)
    dropout = model.shared_sei(encoded)
    torch.manual_seed(11)
    torch.testing.assert_close(model.shared_sei(encoded), dropout, rtol=0, atol=0)
    assert not torch.equal(model.shared_sei(encoded), dropout)
    model.eval()
    assert not torch.equal(model.shared_sei(encoded), dropout)
    torch.testing.assert_close(model.encode(full_batch.x), encoded, rtol=0, atol=0)

    initial = member.snapshot()
    result = runner.train_epoch(member, packed, member.positions(packed), config, CPU, 1)
    assert (result["rows"], result["labels"], result["optimizer_calls"]) == (5, 10, 2)
    assert all(math.isfinite(value) for value in result["objective"].values())
    assert not runner.exp068.equal(member.snapshot()["model"], initial["model"])

    selection = runner.Selection()
    selection.update(1, {"macro_auc": 0.6}, members)
    snapshot = selection.best["state"][0]
    unchanged = runner.exp068.cpu_copy(snapshot)
    model.eval()
    logits = model(full_batch).detach()
    uninterrupted = runner.train_epoch(member, packed, member.positions(packed), config, CPU, 2)
    expected = member.snapshot()
    selection.update(2, {"macro_auc": 0.6}, members)
    assert selection.best["epoch"] == 1 and selection.bad == 1
    for _ in range(2):
        member.restore(snapshot)
        assert member.steps == 2
        model.eval()
        torch.testing.assert_close(model(full_batch), logits, rtol=0, atol=0)
        replay = runner.train_epoch(member, packed, member.positions(packed), config, CPU, 2)
        assert replay["objective"] == uninterrupted["objective"]
        assert runner.exp068.equal(member.snapshot(), expected)
        assert runner.exp068.equal(snapshot, unchanged)


def test_entry_scopes_choices_and_uses_shared_output_tree(tmp_path, monkeypatch, capsys):
    choices = runner.MODELS
    run.main(["--print-config"])
    assert json.loads(capsys.readouterr().out) == adapter.CONFIG
    assert runner.MODELS is choices
    with pytest.raises(SystemExit):
        run.main(["--model", "STEM", "--print-config"])
    assert runner.MODELS is choices

    def stub_run_seed(args, module, config, directory, cache_dir):
        assert runner.MODELS == ("HiNet",)
        assert (args.model, args.dataset, args.seed, args.device) == ("HiNet", "movielens", 2022, CPU)
        assert module is adapter and config == adapter.CONFIG
        assert directory / f"seed_{args.seed}.json" == tmp_path / "raw/HiNet/movielens/seed_2022.json"
        assert cache_dir == tmp_path / "cache"
        return "parsed"

    monkeypatch.setattr(runner, "run_seed", stub_run_seed)
    assert run.main([
        "--dataset", "ml", "--data", str(tmp_path / "fixture.csv"), "--seed", "2022",
        "--device", "cpu", "--config", str(Path(adapter.__file__).with_name("config.json")),
        "--output", str(tmp_path / "raw"), "--cache-dir", str(tmp_path / "cache"),
    ]) == "parsed"
    assert runner.MODELS is choices
    receipt = runner.source_receipt("HiNet")
    code_directory = Path(adapter.__file__).parent.relative_to(runner.HERE.parents[1])
    for name in ("__init__.py", "model.py", "run.py", "config.json", "DESIGN.md", "LICENSE"):
        assert receipt["files"][str(code_directory / name)] == runner.sha(runner.HERE / "HiNet" / name)
