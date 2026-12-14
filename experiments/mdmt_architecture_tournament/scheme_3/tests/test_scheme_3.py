import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import scheme_3 as backend
from common.config import DATA_MANIFEST, HOLDOUT, OFFICIAL
from common.data_whitelist import DatasetBundle, _split, load_dataset
from common.ema import FastEMA
from common.row_order import epoch_permutation
from common.seed_streams import configure_process, derive_seed
from common.worker import make_batch
from scheme_3.losses import _margins, pairwise_logistic
from scheme_3.model import COUPLED, NO_BRIDGE, PRIMARY, SharedGradientBridge
from scheme_3.pair_sampler import CELLS, PAIR_K, CellStep, cell_name

DEVICE = torch.device("cpu")
SEED = 2022


def _fixture(dataset):
    ml = dataset == "movielens"
    sparse = [f"f{i}" for i in range(6 if ml else 33)] + ["domain"]
    columns = sparse + (["age"] if ml else [])
    spec = {
        "dataset": dataset, "columns": columns, "sparse_columns": sparse, "domain_column": "domain",
        "vocab_sizes": {**dict.fromkeys(sparse, 5), "domain": 3}, "oov_index": 0,
        "dense_columns": ["age"] if ml else [], "age_mean": 25., "age_std": 4.,
    }
    domain = np.repeat(np.arange(3), (158, 45, 17))
    rng = np.random.default_rng(3)
    x = rng.integers(1, 5, size=(len(domain), len(columns))).astype(np.float32)
    x[:, columns.index("domain")] = domain
    if ml:
        x[:, -1] = rng.integers(16, 50, size=len(domain))
    rows = np.arange(len(x))
    y = np.stack((rows % 3 == 0, rows % 4 == 0), axis=1).astype(np.float32)
    ids = rows.astype(np.int64) * 7 + 1000
    mask = np.ones((3, 2), dtype=bool)
    mask[0, 1] = not ml
    # Same backing arrays, disjoint indices, and fitting order unlike physical row IDs.
    held = np.array([1, 4, 5, 6, 159, 160, 163, 165, 204, 205, 206, 207])
    fit = _split((x, y, ids), np.setdiff1d(rows, held)[::-1], columns.index("domain"), mask)
    evaluation = _split((x, y, ids), held, columns.index("domain"), mask)
    return DatasetBundle(spec, "fixture", fit, evaluation, mask, {})


def _state(bundle):
    return backend.prepare_training(bundle.fit, bundle.dataset_spec, bundle.valid_cells)


def _model(bundle, metadata, arm=PRIMARY):
    return backend.build_model(
        bundle.dataset_spec | {"scheme_3_fit": metadata},
        {"arm": arm, "dropout_seed": derive_seed(bundle.dataset_spec["dataset"], "scheme_3", SEED, "dropout")},
        derive_seed(bundle.dataset_spec["dataset"], "scheme_3", SEED, "init"), DEVICE,
    )


def _batch(bundle, state, positions, epoch=1, update=1, ordinal=1):
    context = {"seed": SEED, "epoch": epoch, "optimizer_step": update, "batch_ordinal": ordinal}
    batch = make_batch(bundle, bundle.fit, positions, DEVICE, step_context=context)
    calls = []

    def fetch(positions):
        assert positions.dtype == np.int64 and positions.ndim == 1
        calls.append(positions.copy())
        return make_batch(bundle, bundle.fit, positions, DEVICE)

    backend.prepare_step(state, batch, context, fetch)
    return batch, calls[0]


@pytest.mark.parametrize("dataset,dense", [("kuairand", 454914), ("movielens", 341655)])
def test_architecture_priors_and_mask(dataset, dense):
    bundle = _fixture(dataset)
    _, metadata = _state(bundle)
    model = _model(bundle, metadata)
    counts = backend.parameter_counts(model)
    vocabulary = 16 * sum(bundle.dataset_spec["vocab_sizes"].values())
    assert counts == {"vocabulary": vocabulary, "dense": dense, "total": dense + vocabulary}
    assert model.trunk.input.in_features == (128 if dataset == "movielens" else 544)
    assert model.trunk.input.out_features == 192
    assert len(model.trunk.blocks) == 2
    assert [module.output.bias for module in model.towers.values()] == [None] * len(model.cells)
    for key, (n0, n1) in metadata["class_counts"].items():
        assert model.calibrators[key].intercept.item() == pytest.approx(math.log(n1 / n0))
        torch.testing.assert_close(model.calibrators[key].slopes(), torch.ones(10))
    np.testing.assert_allclose(metadata["domain_mass"], np.array([154, 41, 13]) / 208)
    x = torch.zeros((1, len(bundle.dataset_spec["columns"])), dtype=torch.float32)
    embed = model.adapter(x)
    torch.testing.assert_close(embed[0, :-32 if dataset == "movielens" else -16],
                               torch.zeros(96 if dataset == "movielens" else 528))
    domain_start = 96 if dataset == "movielens" else 528
    assert embed[0, domain_start:domain_start + 16].abs().sum() > 0
    embed.sum().backward()
    oov = model.adapter.offsets[model.adapter.has_oov]
    assert model.adapter.table.weight.grad[oov].count_nonzero() == 0
    assert model.adapter.table.weight.grad[model.adapter.offsets[-1]].abs().sum() > 0

    batch = make_batch(bundle, bundle.evaluation, slice(None), DEVICE)
    output = backend.forward_batch(model.eval(), batch, training=False)
    assert output.logits.shape == output.aux["rank_logits"].shape == batch.y.shape
    assert output.logits.dtype == torch.float32
    if dataset == "movielens":
        assert "d0t1" not in model.towers and "d0t1" not in model.calibrators
        assert output.logits[~batch.valid_mask].count_nonzero() == 0
        assert output.aux["rank_logits"][~batch.valid_mask].count_nonzero() == 0


@pytest.mark.parametrize("anchor_label", [0, 1])
def test_sample_order_replacement_fit_membership_and_fallback(anchor_label):
    bundle = _fixture("kuairand")
    state, metadata = _state(bundle)
    x, y = bundle.fit.x[bundle.fit.indices], bundle.fit.y[bundle.fit.indices]
    domains = x[:, -1]
    evaluation_ids = bundle.evaluation.row_ids[bundle.evaluation.indices]
    for d, t in CELLS:
        for label, pool in enumerate(state.pools[cell_name(d, t)]):
            np.testing.assert_array_equal(pool, np.flatnonzero((domains == d) & (y[:, t] == label)))
            assert not np.isin(bundle.fit.row_ids[bundle.fit.indices[pool]], evaluation_ids).any()

    positions = np.flatnonzero((domains == 0) & (y[:, 0] == anchor_label))[:5]
    batch, draws = _batch(bundle, state, positions, epoch=2, update=5)
    step = batch.step_context["scheme_3"]
    np.testing.assert_array_equal(step.calibration_rows.numpy(), np.arange(5))
    expected = []
    for (d, t), cell in zip(CELLS, step.cells, strict=True):
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, 2, 3*t+d, 2, 5])))
        key = cell_name(d, t)
        for label, pool in enumerate(state.pools[key]):
            chosen = generator.choice(pool, PAIR_K, replace=len(pool) < PAIR_K)
            if cell.pool_counts[label]:
                expected.extend(chosen)
                assert state.seen[key][label].sum() == len(np.unique(chosen))
                assert len(np.unique(chosen)) < PAIR_K if len(pool) < PAIR_K else len(np.unique(chosen)) == PAIR_K
    np.testing.assert_array_equal(draws, expected)
    np.testing.assert_array_equal(draws, _batch(bundle, state, positions, epoch=2, update=5)[1])
    assert len(draws) <= 192
    assert step.cells[0].anchor_counts[anchor_label] == 5
    assert step.cells[0].pool_counts[anchor_label] == 0
    assert step.cells[0].pool_counts[1 - anchor_label] == PAIR_K
    assert step.cells[1].anchor_counts == (0, 0)
    assert step.cells[1].pool_counts == (PAIR_K, PAIR_K)
    model = _model(bundle, metadata)
    output = backend.forward_batch(model, batch, training=True)
    loss, parts = backend.compute_loss(output, batch, model, {}, batch.step_context)
    loss.backward()
    diagnostics = backend.collect_diagnostics(model, output, batch, parts, 2)
    assert diagnostics["d0t0_pairs"] == 5 * PAIR_K
    assert diagnostics["d1t0_pairs"] == PAIR_K ** 2
    assert diagnostics["calibration_labels"] == 10
    assert diagnostics["d0t0_pair_grad_finite"] == 5 + PAIR_K
    assert diagnostics["d1t0_pair_grad_finite"] == 2 * PAIR_K


def test_ranking_tower_scores_anchors_then_each_label_pool():
    bundle = _fixture("kuairand")
    state, metadata = _state(bundle)
    model = _model(bundle, metadata)
    domains = bundle.fit.x[bundle.fit.indices, -1]
    positions = np.flatnonzero(domains == 0)[:40]
    batch, _ = _batch(bundle, state, positions)
    trunk_outputs, tower_calls = [], []
    model.trunk.register_forward_hook(lambda _, inputs, output: trunk_outputs.append(output))
    for key, tower in model.towers.items():
        tower.register_forward_hook(
            lambda _, inputs, output, key=key: tower_calls.append((key, inputs[0], output))
        )

    output = backend.forward_batch(model, batch, training=True)
    features, = trunk_outputs
    expected = []
    next_pool = len(positions)
    for d, t in CELLS:
        key = cell_name(d, t)
        if d == 0:
            expected.append((key, torch.arange(len(positions))))
        for _ in (0, 1):
            expected.append((key, torch.arange(next_pool, next_pool + PAIR_K)))
            next_pool += PAIR_K
    assert features.shape[0] == next_pool
    for (key, inputs, _), (expected_key, rows) in zip(tower_calls, expected, strict=True):
        assert key == expected_key
        torch.testing.assert_close(inputs, features.index_select(0, rows), rtol=0, atol=0)

    chunk_scores = tuple(scores for _, _, scores in tower_calls)
    loss, _ = backend.compute_loss(output, batch, model, {}, batch.step_context)
    gradients = torch.autograd.grad(loss, chunk_scores)
    assert all(torch.isfinite(gradient).all() and gradient.count_nonzero() == gradient.numel()
               for gradient in gradients)


def test_logistic_pair_has_two_live_vertices():
    negative, positive = torch.tensor(0.25, requires_grad=True), torch.tensor(0.75, requires_grad=True)
    cell = CellStep((1, 0), (0, 1), (torch.tensor([0]), torch.empty(0, dtype=torch.long)))
    margin, = _margins(torch.stack((negative, positive)), cell)
    loss = pairwise_logistic(margin).mean()
    assert loss.item() == pytest.approx(math.log1p(math.exp(-0.5)))
    loss.backward()
    expected = 1 / (1 + math.exp(0.5))
    assert negative.grad.item() == pytest.approx(expected)
    assert positive.grad.item() == pytest.approx(-expected)


def test_bridge_identity_private_gradients_and_no_bridge():
    features = torch.tensor([[0., -0., 0.21], [-0.33, 0.12, -0.18]], requires_grad=True)
    tower = torch.nn.Linear(3, 2)
    reference = tower(features)
    original = torch.autograd.grad(reference.square().sum(), (features, *tower.parameters()))
    for scale in (torch.tensor([[0.33], [1.55]]), torch.ones(2, 1)):
        bridged = SharedGradientBridge.apply(features, scale)
        assert torch.equal(bridged.view(torch.int32), features.view(torch.int32))
        actual = torch.autograd.grad(tower(bridged).square().sum(), (features, *tower.parameters()))
        torch.testing.assert_close(actual[0], original[0] * scale, rtol=0, atol=0)
        for left, right in zip(actual[1:], original[1:], strict=True):
            assert torch.equal(left, right)


def test_all_arms_share_rng_and_forward_conditions_and_isolate_calibration():
    configure_process(SEED)
    bundle = _fixture("movielens")
    positions = epoch_permutation(len(bundle.fit.indices), SEED, 2)
    order = positions.copy()
    initial_rng = torch.get_rng_state().clone()
    expected_rows = np.sort(np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([SEED, 3, 2, 7]),
    )).choice(len(positions), 128, replace=False))
    expected = None
    for arm in backend.SUPPORTED_ARMS:
        state, metadata = _state(bundle)
        model = _model(bundle, metadata, arm)
        batch, draws = _batch(bundle, state, positions, epoch=2, update=7)
        step = batch.step_context["scheme_3"]
        assert len(draws) <= 160
        np.testing.assert_array_equal(step.calibration_rows.numpy(), expected_rows)
        assert len(step.calibration_labels) == batch.valid_mask[expected_rows].sum().item()
        output = backend.forward_batch(model, batch, training=True)
        local_rng = model.dropout_generator.get_state()
        raw, calibration = model.calibration_forward(batch, step)
        assert model.training
        assert torch.equal(local_rng, model.dropout_generator.get_state())
        assert raw.requires_grad == (arm == COUPLED)
        loss = F.binary_cross_entropy_with_logits(calibration, step.calibration_labels)
        gradients = torch.autograd.grad(loss, (*model.ranker_parameters(), *model.calibrators.parameters()),
                                        allow_unused=True)
        ranker_count = len(tuple(model.ranker_parameters()))
        ranker, calibrator = gradients[:ranker_count], gradients[ranker_count:]
        assert any(gradient.count_nonzero() for gradient in calibrator)
        assert all(parameter.grad is None for parameter in model.parameters())
        if arm == COUPLED:
            plain = make_batch(bundle, bundle.fit, positions[expected_rows], DEVICE)
            plain_logits = backend.forward_batch(model, plain, training=False).logits
            plain_loss = F.binary_cross_entropy_with_logits(plain_logits[plain.valid_mask], plain.y[plain.valid_mask])
            plain_gradients = torch.autograd.grad(plain_loss, tuple(model.ranker_parameters()))
            assert any(gradient.count_nonzero() for gradient in ranker)
            for actual, unscaled in zip(ranker, plain_gradients, strict=True):
                torch.testing.assert_close(actual, unscaled)
        else:
            assert all(gradient is None for gradient in ranker)
        torch.testing.assert_close(
            model.bridge_scales, torch.ones(3) if arm == NO_BRIDGE else 3 * torch.tensor(metadata["domain_mass"]),
        )
        if expected is None:
            expected = output.logits.detach().clone(), raw.detach().clone(), calibration.detach().clone(), draws
        else:
            assert torch.equal(output.logits, expected[0])
            assert torch.equal(raw, expected[1]) and torch.equal(calibration, expected[2])
            np.testing.assert_array_equal(draws, expected[3])
        assert torch.equal(initial_rng, torch.get_rng_state())
        np.testing.assert_array_equal(order, epoch_permutation(len(bundle.fit.indices), SEED, 2))


def test_monotone_calibration_and_raw_diagnostics():
    bundle = _fixture("movielens")
    _, metadata = _state(bundle)
    model = _model(bundle, metadata)
    scores = torch.linspace(-12, 12, 10000)
    with torch.no_grad():
        for calibrator in model.calibrators.values():
            calibrator.alpha.copy_(torch.linspace(-2, 2, 10))
            logits = calibrator(scores, model.knots)
            assert (logits[1:] > logits[:-1]).all()
    domain = np.repeat(np.arange(3), 2)
    y = np.tile([[0, 0], [1, 1]], (3, 1))
    raw = np.tile([[80, -81], [81, -80]], (3, 1)).astype(np.float32)
    stats = backend.validation_diagnostics({"rank_logits": raw}, y, domain, bundle.valid_cells[domain])
    assert stats["raw_d0t1_auc"] is None
    assert stats["raw_macro_auc"] == stats["raw_traffic_auc"] == 1.


def test_adam_group_decay_and_paired_ema_snapshots():
    bundle = _fixture("movielens")
    _, metadata = _state(bundle)
    model = _model(bundle, metadata)
    optimizer = backend.build_optimizer(model, {"lr": .001, "betas": (.9, .999), "eps": 1e-8, "weight_decay": 1e-4})
    assert [group["name"] for group in optimizer.param_groups] == [
        "embedding_full", "shared_dense", "ranking_towers", "calibration_no_decay", "bias_norm_no_decay",
    ]
    assigned = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert sorted(assigned) == sorted(map(id, model.parameters()))
    ema = FastEMA(model)
    before = {id(parameter): parameter.detach().clone() for parameter in model.parameters()}
    for parameter in model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    backend.post_optimizer_step(model, optimizer, {})
    for i, group in enumerate(optimizer.param_groups):
        for parameter in group["params"]:
            initial = before[id(parameter)]
            if i >= 3:
                assert torch.equal(initial, parameter)
            else:
                assert parameter.norm() < initial.norm()
    with torch.no_grad():
        model.calibrators["d0t0"].intercept.add_(3.)
        model.towers["d0t0"].output.weight.mul_(2.)
    ema.update()
    assert ema.updates == 1
    for target, source in ema.parameters:
        torch.testing.assert_close(target, before[id(source)] * .999 + source.detach() * .001)
    batch = make_batch(bundle, bundle.evaluation, slice(None), DEVICE)
    outputs = []
    for network in (model, ema.model):
        output = backend.forward_batch(network.eval(), batch, training=False)
        rows = batch.domain_indices[0]
        raw = output.aux["rank_logits"][rows, 0]
        expected = network.calibrators["d0t0"](raw, network.knots)
        assert torch.equal(output.logits[rows, 0], expected)
        outputs.append(output.logits)
    assert not torch.equal(*outputs)


@pytest.mark.parametrize("dataset,split,arm", [("kuairand", HOLDOUT, PRIMARY), ("movielens", OFFICIAL, COUPLED)])
def test_real_first_batch_backward_and_epoch_diagnostic_contract(dataset, split, arm):
    configure_process(SEED)
    bundle = load_dataset(DATA_MANIFEST, dataset, split)
    assert bundle.test_access_count == 0
    state, metadata = _state(bundle)
    for key, counts in metadata["class_counts"].items():
        support = bundle.fit.supports[key]
        assert counts == [support["rows"] - support["positives"], support["positives"]]
    positions = epoch_permutation(len(bundle.fit.indices), SEED, 1)[:1024]
    model = _model(bundle, metadata, arm)
    batch, draws = _batch(bundle, state, positions)
    added_ids = bundle.fit.row_ids[bundle.fit.indices[draws]]
    assert not np.isin(added_ids, bundle.evaluation.row_ids[bundle.evaluation.indices]).any()

    output = backend.forward_batch(model, batch, training=True)
    assert output.logits.shape == batch.y.shape and output.logits.dtype == torch.float32
    assert output.logits[~batch.valid_mask].count_nonzero() == 0
    loss, parts = backend.compute_loss(output, batch, model, {}, batch.step_context)
    assert set(parts) == {"rank_loss", "calibration_bce"}
    assert torch.isfinite(loss) and all(parameter.grad is None for parameter in model.parameters())
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    norms = {id(parameter): parameter.grad.norm() for parameter in model.parameters()}
    before = batch.step_context["scheme_3"].scores
    sums = backend.collect_diagnostics(model, output, batch, parts, 1)
    sums["shared_grad_norm"] = backend.shared_grad_norm(model, norms)
    sums = {key: float(value) for key, value in sums.items()}
    stats = backend.epoch_diagnostics(model, state, sums, 1)
    assert "scheme_3" not in batch.step_context
    assert stats["calibration_rows"] == 128
    assert stats["sampled_rows"] == stats["max_added_rows_per_step"] == len(draws)
    assert stats["calibration_backbone_probe_count"] == 1
    assert (stats["calibration_backbone_grad_norm"] > 0) == (arm == COUPLED)
    assert sum(stats[f"{key}_anchors_y{label}"] for key in state.pools for label in (0, 1)) == batch.valid_mask.sum()
    for (d, t), score in zip(model.cells, before, strict=True):
        key = cell_name(d, t)
        assert stats[f"{key}_pair_grad_finite_fraction"] == 1
        assert stats[f"{key}_pair_grad_entries"] == len(score)
        assert stats[f"{key}_pair_grad_norm_mean"] == pytest.approx(score.grad.norm().item())
        anchors = stats[f"{key}_anchors_y0"] + stats[f"{key}_anchors_y1"]
        assert stats[f"{key}_pairs"] == PAIR_K * (anchors or PAIR_K)
        assert not any(seen.any() for seen in state.seen[key])
    if dataset == "movielens":
        assert stats["d0t1_margin_mean"] is None
