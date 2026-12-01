import copy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.objectives import source_config
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.protocol import make_optimizer, update_ema
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import objectives as ga31
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.audited_data import FeatureSchema
from experiments.cct_20261130_v3 import diagnostics
from experiments.cct_20261130_v3.controls import ReplayBank, balanced_events, build_history_term, pooled_positions
from experiments.cct_20261130_v3.history import CCTHistory, bias_den, make_event
from experiments.cct_20261130_v3.legacy_adapters import CollapsedMatchedOptimizer
from experiments.cct_20261130_v3.objectives import cell_losses, forward_with_logits, make_training_parts
from experiments.cct_20261130_v3.pairs import project_pair_contrasts, sample_cell_pairs
from experiments.cct_20261130_v3.projection import FixedSignProjector, ProjectionSchema
from experiments.cct_20261130_v3.solver import ridge_solve

CTX = dict(dataset="movielens", seed=2022, epoch=1, global_step=1)
D64 = dict(atol=1e-10, rtol=1e-8)
D32 = dict(atol=1e-6, rtol=1e-5)


class SmallModel(nn.Module):
    perturb_slices = ((0, 2),)

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 2)
        self.shared_weight = nn.Parameter(torch.tensor(1.))
        self.tower = nn.ModuleList(nn.Linear(3, 1) for _ in range(6))
        self.forwards = 0

    def forward(self, x, *, view=None, kappa=0.):
        self.forwards += 1
        embeds = self.embedding(x[0].long())
        if view is not None:
            embeds = embeds + kappa * embeds.detach().square().mean(1, keepdim=True).sqrt() * view["noise"][:, 0]
        values = torch.cat((embeds, x[1, :, None]), dim=1) * self.shared_weight
        out = torch.cat([tower(values) for tower in self.tower], 1)
        domains = x[-1].long()
        row = torch.arange(len(domains))
        return torch.stack((out[row, domains], out[row, domains + 3]), 1).sigmoid()


@pytest.fixture
def fixture():
    torch.manual_seed(92)
    schema = FeatureSchema("movielens", ("id", "age", "domain_indicator"),
                           ("age",), ("id", "domain_indicator"), {"id": 8, "domain_indicator": 3})
    x = torch.tensor([[1., 2., 1., 5., 0., 3., 2., 5., 6., 6., 2., 4.],
                      [.1, .1, .3, .9, .6, .3, .1, .8, .7, .45, .9, .3],
                      [0.] * 4 + [1.] * 4 + [2.] * 4])
    y = torch.tensor([[1., 1.], [1., 0.], [0., 0.], [0., 1.]] * 3)
    rows = np.arange(len(y), dtype=np.int64)
    bundle = SimpleNamespace(dataset="movielens", features=schema, train_x=x.T.numpy(), train_y=y.numpy(),
                             train_row_ids=rows, val_x=x.T.numpy(), val_y=y.numpy(), val_row_ids=rows)
    return x, y, rows, bundle


def config(method, **kwargs):
    values = dict(dataset="movielens", method_id=method, seed=2022, r_ema=.9828205985452511,
                  gaussian_kappa=.05, lr=.01, weight_decay=.0001, projection_salt=0,
                  alpha_pair=.05, lambda_cct=.2, K=8, M=16, beta_h=.99, rho_ridge=.01,
                  control="SIGNED", gamma=0., eps_w=1e-12, eta_var=0., history_group="CELL", scope=[],
                  gaussian=False, augmented_margin=False, aggregation="equal")
    return dict(values, **kwargs)


def assert_tree(a, b, *, exact=True):
    tolerance = dict(atol=0, rtol=0) if exact else D32
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, **tolerance)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree(a[k], b[k], exact=exact)
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            assert_tree(x, y, exact=exact)
    else:
        assert a == b


def test_projection_and_pair_reference(fixture):
    x, y, rows, bundle = fixture
    schema = ProjectionSchema.from_features(bundle.features)
    p = FixedSignProjector(schema, bundle.dataset, 2022, 32)
    salt = FixedSignProjector(schema, bundle.dataset, 2022, 32, 1)
    longer = FixedSignProjector(schema, bundle.dataset, 2022, 64)
    sign = p.sign_columns(torch.arange(schema.width))
    torch.testing.assert_close(sign, longer.sign_columns(torch.arange(schema.width))[:, :32], atol=0, rtol=0)
    for projector in (p, salt):
        digest = hashlib.sha256(f"CCT-RP-v1|movielens|{schema.schema_hash}|2022|{projector.salt}|0|0".encode())
        expected = [1 if ((digest.digest()[k // 8] >> (k % 8)) & 1) else -1 for k in range(32)]
        assert projector.sign_columns(torch.tensor(0)).tolist() == expected
    assert not torch.equal(sign, salt.sign_columns(torch.arange(schema.width)))
    onehot = torch.cat((F.one_hot(x[0].long(), 8), x[1, :, None], F.one_hot(x[-1].long(), 3)), 1)
    reference = onehot.double() @ (sign.double() / np.sqrt(32))
    torch.testing.assert_close(p.project_rows(x.T), reference, **D64)
    rng = torch.get_rng_state()
    pairs = sample_cell_pairs(x, y, rows, CTX, 64)
    same = sample_cell_pairs(x, y, rows, dict(CTX, arm="b"), 64)
    assert set(pairs) == set(range(6))
    observed = project_pair_contrasts(p, x, pairs)
    for cell, pair in pairs.items():
        assert pair.pair_hash == same[cell].pair_hash
        assert pair.support()["unique_pairs"] == 4
        torch.testing.assert_close(observed[cell], reference[pair.pos_idx] - reference[pair.neg_idx], **D64)
        assert (x[-1, pair.pos_idx] == pair.d).all() and (x[-1, pair.neg_idx] == pair.d).all()
        assert (y[pair.pos_idx, pair.t] == 1).all() and (y[pair.neg_idx, pair.t] == 0).all()
    assert torch.equal(torch.get_rng_state(), rng)
    y[:4, 1] = 1
    assert set(sample_cell_pairs(x, y, rows, CTX, 64)) == {0, 2, 3, 4, 5}


def test_uniform_replacement_and_missing_label(fixture):
    x, y, rows, _ = fixture
    y[:4, 0] = torch.tensor([1., 0., 0., 0.])
    side = np.zeros(4, dtype=np.int64)
    for step in range(1, 41):
        p = sample_cell_pairs(x, y, rows, dict(CTX, global_step=step), 64)[0]
        assert p.M == 64 and len(np.unique(p.pos_row_ids)) == 1
        side += np.bincount(p.neg_row_ids, minlength=4)
    assert side[0] == 0
    assert np.max(np.abs(side[1:] / side.sum() - 1 / 3)) < .03


@pytest.mark.parametrize("beta", [0., .99, .9999999])
def test_event_bias_correction_with_gaps_and_ridge(beta):
    h = CCTHistory(2, 2, beta)
    psi = torch.tensor([[0., 1.], [1., 3.], [2., 5.]], dtype=torch.float64)
    events = []
    for j, step in enumerate((1, 2, 7)):
        q = torch.tensor([-.8, -.6 + j / 10, -.1], dtype=torch.float64)
        event = make_event(psi + j, q)
        old = h.read(0, .01)
        assert old.count == j
        h.write(0, event, step=step, epoch=1)
        assert old.count == j
        events.append(event)
    now = h.read(0, .01)
    assert h.counts == [3, 0]
    age = torch.arange(2, -1, -1, dtype=torch.float64)
    w = beta ** age
    w /= w.sum()
    for got, expected in zip(now.moments.tensors(), zip(*(e.tensors() for e in events))):
        oracle = sum(coefficient * moment for coefficient, moment in zip(w, expected))
        torch.testing.assert_close(got, oracle, **D64)
    C, b = now.moments.covariance()
    expected = torch.linalg.solve(C + .01 * torch.eye(2, dtype=C.dtype), b)
    torch.testing.assert_close(now.slope, expected, **D64)
    assert now.status["residual"] < 1e-8
    assert h.support(0, 7, 1)["event_ess"] == pytest.approx(float(1 / w.square().sum()), abs=1e-7)


def test_rank_deficient_and_cancellation():
    C = torch.tensor([[1., 1.], [1., 1.]], dtype=torch.float64)
    b = torch.ones(2, dtype=torch.float64)
    slope, status = ridge_solve(C, b, .01)
    torch.testing.assert_close(slope, torch.full((2,), 1 / 2.01, dtype=C.dtype), **D64)
    assert status["jitter"] == 0
    slope, status = ridge_solve(-torch.eye(2, dtype=torch.float64) * 1e-11, b, 1e-12)
    assert status["jitter"] == 1e-11
    with pytest.raises(FloatingPointError):
        ridge_solve(-C, b, .01)
    with pytest.raises(FloatingPointError):
        ridge_solve(C, b * torch.nan, .01)


def test_control_sign_stop_gradient_and_loss_oracles():
    margins = torch.tensor([.4, -1., 1.1], requires_grad=True)
    psi = torch.tensor([[2., 2.], [1., -1.], [4., 3.]], dtype=torch.float64)
    q = margins.detach().double().sigmoid() - 1
    event = make_event(psi, q)
    history = CCTHistory(1, 2, .99)
    history.write(0, make_event(psi, q.flip(0)), step=1, epoch=1)
    fit = history.read(0, .01)
    cfg = config("C05")
    value = lambda c: build_history_term(c, margins, q, psi, fit, event, cfg, CTX, 0)
    original, reverse, shuffle = map(value, ("SIGNED", "REVERSE", "SHUFFLE"))
    assert not original.a.requires_grad
    assert abs(float(original.a.sum())) < 1e-10
    assert original.a.norm() > 0
    torch.testing.assert_close(original.a.sort().values, shuffle.a.sort().values, **D64)
    torch.testing.assert_close(reverse.a, -original.a, **D64)
    observed, = torch.autograd.grad(.05 * F.softplus(-margins).mean() + .2 * original.loss, margins)
    torch.testing.assert_close(observed.double(), (.05 * q + .2 * original.a) / len(q), **D32)
    for control, effect in (
        ("SCALAR_HIST", fit.moments.q.expand_as(q)), ("CURRENT_CONF", q - q.mean()),
        ("CURRENT_FIT", (psi - psi.mean(0)) @ ridge_solve(*event.covariance(), .01)[0]),
        ("SOFT_KD", q + 1 - (fit.predict_q(psi) + 1).clamp(0, 1)),
        ("VAR_MARGIN", (margins - margins.mean()).detach().double()),
    ):
        g, = torch.autograd.grad(value(control).loss, margins)
        torch.testing.assert_close(g.double(), effect / len(q), **D32)
    w = build_history_term("NONNEG_PAIR", margins, q, psi, fit, event, dict(cfg, gamma=1.), CTX, 0)
    w0 = value("NONNEG_PAIR")
    g, = torch.autograd.grad(w.pair_loss, margins)
    assert w0.pair_loss is None
    assert w.details["weight_mean"] == pytest.approx(1.)
    expected = 3 * torch.softmax(-original.a / (original.a.square().mean().sqrt() + 1e-12), 0) * q / 3
    torch.testing.assert_close(g.double(), expected, **D32)
    assert bool((g < 0).all())
    assert build_history_term("CURRENT_FIT", margins, q, psi, CCTHistory(1, 2, .99).read(0, .01),
                              event, cfg, CTX, 0).loss is None
    for repeated in (psi[:1], psi[:1].expand(3, -1)):
        term = build_history_term("SIGNED", margins[:len(repeated)], q[:len(repeated)], repeated,
                                  fit, event, cfg, CTX, 0)
        assert not bool(term.a.any())


def test_balanced_clock_support_and_replay(fixture):
    x, y, rows, bundle = fixture
    pairs = sample_cell_pairs(x, y, rows, CTX, 256)
    by_method = {}
    psi = {cell: torch.zeros((256, 3), dtype=torch.float64) + cell for cell in pairs}
    q = {cell: torch.arange(256, dtype=torch.float64) / 256 for cell in pairs}
    for mode, size in (("CELL", 252), ("GLOBAL", 42), ("DOMAIN", 126), ("TASK", 84)):
        inc = pooled_positions(mode, pairs, CTX)
        assert all(sum(map(len, values.values())) == 252 for values in inc.values())
        for row in inc.values():
            assert all(len(positions) == size for positions in row.values())
        by_method[mode] = [sorted(j for row in inc.values() for j in row.get(c, [])) for c in pairs]
        pending, side, support = balanced_events(mode, pairs, psi, q, CTX, within=(mode == "GLOBAL"))
        assert len(side) == (36 if mode == "GLOBAL" else 0)
        assert len(pending) == 6 and sum(s["pair_count"] for s in support.values()) == 1512
    assert by_method["CELL"] == by_method["GLOBAL"] == by_method["DOMAIN"] == by_method["TASK"]
    invalid = {c: p for c, p in pairs.items() if c < 5}
    assert pooled_positions("GLOBAL", invalid, CTX) == {}
    bank = ReplayBank(bundle, 0.)
    assert bank.sample(pairs, CTX, torch.device("cpu")) == ({}, {})
    bank.write(pairs, CTX)
    bank.write(pairs, dict(CTX, epoch=2, global_step=5))
    _, receipts = bank.sample(pairs, dict(CTX, epoch=3, global_step=7), torch.device("cpu"))
    assert all(len(r["ages"]) == 256 and set(map(tuple, r["ages"])) == {(2, 1, 0)} for r in receipts.values())


@pytest.mark.parametrize("method,gaussian,alpha", [("C00", False, 0.), ("C01", True, 0.), ("C02", False, .05)])
def test_exact_clean_gaussian_and_strict_pair_paths(fixture, method, gaussian, alpha):
    x, y, rows, bundle = fixture
    reference, model = SmallModel(), None
    model = copy.deepcopy(reference)
    ref_ema, ema = (copy.deepcopy(v).requires_grad_(False) for v in (reference, model))
    cfg = config(method, gaussian=gaussian, alpha_pair=alpha, lambda_cct=0.)
    optimizer, adapter = make_training_parts(model, cfg, bundle)
    ref_opt = make_optimizer(reference, cfg)
    for step in range(1, 33):
        context = dict(CTX, global_step=step)
        ref_opt.zero_grad(set_to_none=True)
        if alpha:
            pred, logits = forward_with_logits(reference, x)
            pairs = sample_cell_pairs(x, y, rows, context, cfg["M"])
            strict = torch.stack([F.softplus(-m).mean() for m in cell_losses(logits, pairs).values()]).mean()
            expected = F.binary_cross_entropy(pred, y, reduction="none").mean(1).mean() + alpha * strict
        else:
            expected, source = ga31.losses(reference, x, y, 0, source_config(gaussian), bundle.dataset,
                                           2022, step, mix_lambda=.5, kappa=.05)
        expected.backward()
        ref_opt.step()
        update_ema(ref_ema, reference, cfg["r_ema"])
        got = adapter.step(model, optimizer, ema, x, y, rows, cfg, context)
        assert got["loss"] == float(expected.detach())
        if gaussian:
            assert got["diagnostics"]["gaussian_bce"]["hash"] == source["views"][0]["hash"]
            assert got["counts"]["training_forwards"] == 2
        else:
            assert got["counts"]["training_forwards"] == 1
        assert_tree(reference.state_dict(), model.state_dict())
        assert_tree(ref_opt.state_dict(), optimizer.state_dict())
        assert_tree(ref_ema.state_dict(), ema.state_dict())


def test_cct_update_old_before_new_and_observer_parity(fixture, monkeypatch):
    x, y, rows, bundle = fixture
    monkeypatch.setattr(diagnostics, "parameter_registry", lambda model, features: dict(
        records=[dict(name=n, group="OTHER", start=0, stop=p.numel()) for n, p in model.named_parameters()],
        counts={"OTHER": sum(p.numel() for p in model.parameters())}))
    cfg = config("C05")
    original, traced = SmallModel(), None
    traced = copy.deepcopy(original)
    original_ema, traced_ema = (copy.deepcopy(m).requires_grad_(False) for m in (original, traced))
    opt_a, adapter_a = make_training_parts(original, cfg, bundle)
    opt_b, adapter_b = make_training_parts(traced, cfg, bundle)
    for step in (1, 2):
        context = dict(CTX, global_step=step)
        pairs = sample_cell_pairs(x, y, rows, context, cfg["M"])
        with torch.no_grad():
            _, pre_logits = forward_with_logits(original, x)
            pre_margin = cell_losses(pre_logits, pairs)
        before = adapter_a.state_dict()["history"]
        obs_a = adapter_a.step(original, opt_a, original_ema, x, y, rows, cfg, context)
        obs_b = adapter_b.step(traced, opt_b, traced_ema, x, y, rows, cfg, context, diagnostics_level=2 if step == 2 else 0)
        assert obs_a["loss"] == obs_b["loss"]
        state = adapter_a.state_dict()["history"]
        for c in pairs:
            expected_q = 0.99 * before["raw"][1][c] + .01 * (pre_margin[c].double().sigmoid() - 1).mean()
            torch.testing.assert_close(state["raw"][1][c], expected_q, **D64)
            assert obs_a["diagnostics"]["history_events"][c]["old_clock"] == step - 1
        assert_tree(original.state_dict(), traced.state_dict())
        assert_tree(opt_a.state_dict(), opt_b.state_dict())
        assert_tree(original_ema.state_dict(), traced_ema.state_dict())
        assert_tree(adapter_a.state_dict(), adapter_b.state_dict())
    assert obs_a["diagnostics"]["cells"][0]["rms_a"] > 0
    assert obs_b["diagnostics"]["L2"]["on_matches_actual"]
    assert obs_b["diagnostics"]["L2"]["marginal_update_norm"] > 0


def test_p_q_equal_over_32_successful_updates(fixture, monkeypatch):
    from experiments.cct_20261130_v3 import objectives
    x, y, rows, bundle = fixture
    canonical = objectives.make_event
    cfg = config("C05")
    model_q = SmallModel()
    model_p = copy.deepcopy(model_q)
    ema_q, ema_p = (copy.deepcopy(m).requires_grad_(False) for m in (model_q, model_p))
    opt_q, adapter_q = make_training_parts(model_q, cfg, bundle)
    opt_p, adapter_p = make_training_parts(model_p, cfg, bundle)
    max_errors = dict(raw_shift=0., slopes=0., coefficient=0., gradient=0., parameter=0., prediction=0.)
    for step in range(1, 33):
        labels = y if step % 7 else torch.ones_like(y)
        context = dict(CTX, global_step=step)
        monkeypatch.setattr(objectives, "make_event", canonical)
        a = adapter_q.step(model_q, opt_q, ema_q, x, labels, rows, cfg, context)
        monkeypatch.setattr(objectives, "make_event", lambda psi, q: canonical(psi, q + 1))
        b = adapter_p.step(model_p, opt_p, ema_p, x, labels, rows, cfg, context)
        for c in range(6):
            history_q, history_p = adapter_q.history, adapter_p.history
            delta = torch.tensor(bias_den(cfg["beta_h"], history_q.counts[c]), dtype=torch.float64)
            raw_shift = history_p.raw.q[c] - history_q.raw.q[c]
            torch.testing.assert_close(raw_shift, delta, **D64)
            torch.testing.assert_close(history_p.raw.psiq[c] - history_q.raw.psiq[c], history_q.raw.psi[c], **D64)
            qfit, pfit = history_q.read(c, .01), history_p.read(c, .01)
            torch.testing.assert_close(qfit.slope, pfit.slope, **D64)
            max_errors["raw_shift"] = max(max_errors["raw_shift"], float((raw_shift - delta).abs()))
            max_errors["slopes"] = max(max_errors["slopes"], float((qfit.slope - pfit.slope).abs().max()))
            if c in a["diagnostics"]["cells"]:
                max_errors["coefficient"] = max(max_errors["coefficient"],
                    abs(a["diagnostics"]["cells"][c]["rms_a"] - b["diagnostics"]["cells"][c]["rms_a"]))
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-6)
        torch.testing.assert_close(a["pred"], b["pred"], **D32)
        max_errors["prediction"] = max(max_errors["prediction"], float((a["pred"] - b["pred"]).abs().max()))
        assert_tree(model_q.state_dict(), model_p.state_dict(), exact=False)
        assert_tree(opt_q.state_dict(), opt_p.state_dict(), exact=False)
        assert_tree(ema_q.state_dict(), ema_p.state_dict(), exact=False)
        with torch.no_grad():
            torch.testing.assert_close(ema_q(x), ema_p(x), **D32)
            for pq, pp in zip(model_q.parameters(), model_p.parameters(), strict=True):
                torch.testing.assert_close(pq.grad, pp.grad, **D32)
                max_errors["gradient"] = max(max_errors["gradient"], float((pq.grad - pp.grad).abs().max()))
                max_errors["parameter"] = max(max_errors["parameter"], float((pq - pp).abs().max()))
    print(f"p/q 32-step maximum absolute errors {max_errors}")


def test_c07_ratio_one_and_strict_pair(fixture):
    from experiments.conditional_information_momentum_20261102_v3.optimizers import PairOptimizer
    x, y, rows, bundle = fixture
    cfg = config("C07", lambda_cct=0.)
    a = SmallModel()
    b = copy.deepcopy(a)
    left = CollapsedMatchedOptimizer(a, cfg)
    right = PairOptimizer(b, dict(cfg, mode="collapsed", lambda_pair=cfg["alpha_pair"]))
    reference = dict(selected=0, index=0, q=[1.], w=[1.])
    for step in (1, 2, 3):
        pairs = sample_cell_pairs(x, y, rows, dict(CTX, global_step=step), cfg["M"])
        for model, optimizer in ((a, left), (b, right)):
            optimizer.zero_grad()
            pred, logits = forward_with_logits(model, x)
            sup = torch.stack([(F.softplus(-(logits[p.pos_idx, p.t] - logits[p.neg_idx, p.t]))).mean()
                               for p in pairs.values()]).mean()
            (raw,) = torch.autograd.grad(sup, [model.shared_weight], retain_graph=True)
            (F.binary_cross_entropy(pred, y, reduction="none").mean(1).mean() + cfg["alpha_pair"] * sup).backward()
            if optimizer is left:
                left.step((raw,), True)
            else:
                right.step(reference, (raw,))
        assert_tree(a.state_dict(), b.state_dict())
        assert_tree(left.adam.state_dict(), right.adam.state_dict())
        assert_tree(left.moments["shared_weight"]["h"], right.history[-1][0])
    model = SmallModel()
    ema = copy.deepcopy(model).requires_grad_(False)
    opt, adapter = make_training_parts(model, cfg, bundle)
    out = adapter.step(model, opt, ema, x, y, rows, cfg, CTX)
    assert out["diagnostics"]["pair_clock"] == 1 and out["diagnostics"]["raw_pair_grad_hash"]


@pytest.mark.parametrize("method", ["C03", "C04"])
def test_legacy_original_step_parity(fixture, method):
    from experiments.conditional_information_momentum_20261102_v3.objectives import train_step

    x, y, rows, bundle = fixture
    cfg = config(method)
    model = SmallModel()
    reference = copy.deepcopy(model)
    ema, ref_ema = (copy.deepcopy(m).requires_grad_(False) for m in (model, reference))
    optimizer, adapter = make_training_parts(model, cfg, bundle)
    ref_opt = adapter.make_optimizer(reference)
    before = adapter.state_dict()
    for step in (1, 2):
        context = dict(CTX, global_step=step, study="EMA02V2")
        actual = adapter.step(model, optimizer, ema, x, y, rows, cfg, context)
        expected = train_step(reference, ref_opt, ref_ema, x, y, rows, adapter.config, context)
        assert actual["loss"] == expected["loss"]
        assert actual["diagnostics"]["pair_index_hash"] == expected["diagnostics"]["pair_index_hash"]
        assert_tree(model.state_dict(), reference.state_dict())
        assert_tree(optimizer.state_dict(), ref_opt.state_dict())
        assert_tree(ema.state_dict(), ref_ema.state_dict())
        assert adapter.state_dict() == before


def test_fixed1_raw_route_scope_and_parameter_updates(fixture):
    from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2.views import make_model

    x, y, rows, bundle = fixture
    model = make_model(bundle, {"perturbable_sparse_fields": ["id"]})
    pred, logits = forward_with_logits(model, x)
    torch.testing.assert_close(pred, logits.sigmoid(), **D32)
    assert all(not tower._forward_hooks for tower in model.tower)
    registry = diagnostics.parameter_registry(model, bundle.features)
    assert sum(registry["counts"].values()) == sum(p.numel() for p in model.parameters())
    for groups, allowed in ((["EMBED", "STAR_SKIP", "EXPERT"], {"EMBED", "STAR_SKIP", "EXPERT"}),
                            (["EMBED"], {"EMBED"}), (["STAR_SKIP", "EXPERT"], {"STAR_SKIP", "EXPERT"}),
                            (["D0", "D1", "D2"], {"D0", "D1", "D2"}),
                            (["ALL_DT", "T0", "T1"], {"T0", "T1", *(f"DT{d}{t}" for d in range(3) for t in range(2))})):
        mask = diagnostics.parameter_masks(model, bundle.features, groups)
        count = sum(part.stop - part.start for v in mask for part in v)
        assert count == sum(registry["counts"][group] for group in allowed)
    cfg = config("P05", scope=["T0", "T1", "ALL_DT"])
    opt, adapter = make_training_parts(model, cfg, bundle)
    ema = copy.deepcopy(model).requires_grad_(False)
    pairs = sample_cell_pairs(x, y, rows, CTX, 4)
    direction = tuple(torch.ones_like(p) * 1e-3 for p in model.parameters())
    assert all(torch.isfinite(v).all() for v in diagnostics._training_jvp(model, x, pairs, direction).values())
    adapter.step(model, opt, ema, x, y, rows, cfg, CTX)
    value = adapter.step(model, opt, ema, x, y, rows, cfg, dict(CTX, global_step=2), diagnostics_level=1)
    observed = value["diagnostics"]["L1"]["parameter_groups"]
    for group, entry in observed.items():
        if group.startswith(("T", "DT")):
            assert entry["norms"]["HISTORY"] > 0
        else:
            assert entry["norms"]["HISTORY"] == 0
    with pytest.raises(IndexError):
        forward_with_logits(model, x[:1])
    assert all(not tower._forward_hooks for tower in model.tower)


def test_restored_history_state_and_pair_identity(fixture):
    x, y, rows, bundle = fixture
    cfg = config("C05")
    model = SmallModel()
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer, adapter = make_training_parts(model, cfg, bundle)
    for step in range(1, 6):
        adapter.step(model, optimizer, ema, x, y, rows, cfg, dict(CTX, global_step=step, last_batch=step == 5))
    states = copy.deepcopy((model.state_dict(), optimizer.state_dict(), ema.state_dict(), adapter.state_dict()))
    model_b = SmallModel()
    ema_b = copy.deepcopy(model_b).requires_grad_(False)
    opt_b, adapter_b = make_training_parts(model_b, cfg, bundle)
    assert_tree(adapter_b.projector.state_dict(), adapter.projector.state_dict())
    model_b.load_state_dict(states[0])
    opt_b.load_state_dict(states[1])
    ema_b.load_state_dict(states[2])
    adapter_b.load_state_dict(states[3])
    for step in range(6, 13):
        context = dict(CTX, epoch=2, global_step=step)
        value = adapter.step(model, optimizer, ema, x, y, rows, cfg, context)
        value_b = adapter_b.step(model_b, opt_b, ema_b, x, y, rows, cfg, context)
        assert value["loss"] == value_b["loss"]
        assert value["diagnostics"]["cells"] == value_b["diagnostics"]["cells"]
        assert "lagged_prequential" in value["diagnostics"]["cells"][0]
    assert_tree(model.state_dict(), model_b.state_dict())
    assert_tree(optimizer.state_dict(), opt_b.state_dict())
    assert_tree(ema.state_dict(), ema_b.state_dict())
    assert_tree(adapter.state_dict(), adapter_b.state_dict())
