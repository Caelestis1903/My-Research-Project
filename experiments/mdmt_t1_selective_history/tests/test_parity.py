"""Synthetic CPU checks. Real native/device parity is the separate broker CLI."""
import copy

import numpy as np
import pytest
import torch
from torch import nn

from experiments.mdmt_t1_selective_history import objective as obj
from experiments.mdmt_t1_selective_history.check_parity import (
    check_detached, compare, copy_order, exact, native_step, proposed_step, restore, rng_state, snapshot,
)
from experiments.mdmt_t1_selective_history.diagnostics import Diagnostics
from experiments.mdmt_t1_selective_history.policy import Policy
from experiments.va_hat_20261220 import models as va


@pytest.mark.parametrize("order", [torch.tensor([3, 1, 2, 0], dtype=torch.int64),
                                   np.array([3, 1, 2, 0], dtype=np.int64)])
def test_copy_order_preserves_native_type_values_and_rng(order):
    before = rng_state(torch.device("cpu"))
    retained = copy_order(order)
    assert exact(order, retained)
    assert exact(before, rng_state(torch.device("cpu")))
    order[0] = 9
    assert retained[0] == 3
    retained[1] = 8
    assert order[1] == 1


@pytest.mark.parametrize("a,b", [
    (torch.tensor(0.), torch.tensor(-0.)),
    (torch.tensor([0.]), torch.tensor([-0.])),
    (torch.tensor(1., dtype=torch.float32), torch.tensor(1., dtype=torch.float64)),
    (torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int64)),
    (torch.tensor(1.), torch.tensor([1.])),
    (np.array(0.), np.array(-0.)),
    (np.array([0.]), np.array([-0.])),
    (np.array([1], dtype=np.int32), np.array([1], dtype=np.int64)),
    (np.array(1.), np.array([1.])),
    (np.float32(0.), np.float32(-0.)),
    (0., -0.),
    (1, True),
    ([1], (1,)),
])
def test_exact_rejects_distinct_nested_recovery_values(a, b):
    # Exercise nested state, including scalar Adam steps and loss tensors.
    assert not exact({"state": {1: [None, (a,)]}}, {"state": {1: [None, (b,)]}})


def test_exact_accepts_equal_contiguous_bytes_and_scalar_tensors():
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
    sample = np.arange(12, dtype=np.int32).reshape(3, 4).T
    a = {"model": (matrix, sample), "adam": {1: torch.tensor(1.)}, "loss": torch.tensor(-0.)}
    b = {"model": (matrix.contiguous(), np.ascontiguousarray(sample)),
         "adam": {1: torch.tensor(1.)}, "loss": torch.tensor(-0.)}
    assert exact(a, b)


def test_check_detached_rejects_live_attached_tensors():
    leaf = torch.tensor(1., requires_grad=True)
    with pytest.raises(AssertionError, match="gradient is attached"):
        check_detached(gradient=leaf)
    offset = leaf * 2
    with pytest.raises(AssertionError, match="radius is attached"):
        check_detached(radius=offset)
    check_detached(gradient=leaf.detach(), radius=offset.detach())


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.non_domain_width = 4
        self.embedding = nn.Embedding(32, 6)
        self.layers = nn.Sequential(nn.Linear(6, 7), nn.Tanh(), nn.Dropout(.3), nn.Linear(7, 2))

    def embed(self, x):
        return self.embedding(x[:, 0].long())

    def logits(self, embedding, masks):
        return self.layers(embedding)


@pytest.fixture
def tiny(monkeypatch):
    # Keep native probe generation, normalization, BCE and isolated dropout;
    # substitute only the expensive fixed1 trunk and frozen input embedding.
    monkeypatch.setattr(va, "embed", lambda model, dataset, x: model.embed(x))
    monkeypatch.setattr(va, "forward_from_embedding", lambda model, dataset, embedding, masks: model.logits(embedding, masks))
    monkeypatch.setattr(va.r5, "forward_from_embedding", lambda model, embedding, masks: model.logits(embedding, masks))
    monkeypatch.setattr(va, "forward_clean_logits", lambda model, dataset, x, masks: model.logits(model.embed(x), masks))
    torch.manual_seed(193)
    model = Tiny().train()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    with torch.no_grad():
        teacher.layers[-1].bias.add_(.15)
    config = dict(dataset=va.p.KUAI, profile="KR_R5", arm="P", mechanism="A2", seed=2022,
                  eps_rel=.10, lambda_max=1., xi=.01, non_domain_width=4, steps_per_epoch=2,
                  h=.25, signal="bce", rho_teacher=.5, batch_size=8, tail_rows=4,
                  train_rows=12, epochs=4, config_hash="synthetic", source_config_hash=None)
    x = torch.stack((torch.arange(8), torch.arange(8) % 3), dim=1).float()
    y = torch.stack((torch.arange(8) % 2, (torch.arange(8)+1) % 2), dim=1).float()
    masks = va.membership(x[:, -1])
    return config, model, teacher, x, y, masks


@pytest.mark.parametrize("profile,dataset", [("ML_A00", va.p.ML), ("KR_R5", va.p.KUAI)])
@pytest.mark.parametrize("mechanism", ["A2", "A5"])
def test_native_and_proposed_scratch_updates(tiny, monkeypatch, profile, dataset, mechanism):
    # Exercise the recovery wrappers, including R7 INCUMBENT's actual probe
    # signature and result. Only the expensive trunk/forward is synthetic.
    cfg, model, teacher, x, y, masks = tiny
    cfg = dict(cfg, profile=profile, dataset=dataset, rho_fast=.25)
    monkeypatch.setattr(va.r7, "trunk_from_embedding",
                        lambda model, embedding, masks, return_cross=False:
                        (embedding, None) if return_cross else embedding)
    monkeypatch.setattr(va.r7, "logits_from_trunk",
                        lambda model, trunk, masks, detach_gate=True: model.logits(trunk, masks))
    device = torch.device("cpu")
    shadows = va.Shadows(model, cfg)
    shadows.teacher.model.load_state_dict(teacher.state_dict())
    optimizer = torch.optim.Adam(model.parameters())
    initial = snapshot(model, shadows, optimizer, device)
    native, native_trace = native_step(dict(cfg, mechanism=mechanism), model, shadows, optimizer,
                                      x, y, masks, 4, 7, device)
    restore(initial, model, shadows, optimizer, device)
    action = torch.full_like(y, mechanism == "A5", dtype=torch.bool)
    proposed, proposed_trace, diag = proposed_step(cfg, model, shadows, optimizer,
                                                  x, y, masks, 4, 7, device, action)
    compare(native, proposed, native_trace, proposed_trace, f"{profile}/{mechanism}")
    assert diag["action_slots"] == (2 * len(x) if mechanism == "A5" else 0)
    assert native_trace.get("incumbent", False) == (profile == "ML_A00" and mechanism == "A5")


@pytest.mark.parametrize("arm,signal", [("P","bce"), ("G","bce"), ("D","bce"), ("L","bce"),
                                        ("T","bce"), ("B","bce"), ("B","rank"), ("GB","bce"), ("GB","rank")])
def test_closed_endpoint_native_terms_gradients_and_rng(tiny, arm, signal):
    cfg, model, teacher, x, y, masks = tiny
    cfg = dict(cfg, arm=arm, signal=signal)
    rng = torch.get_rng_state()
    native = va.loss_terms(model, teacher, cfg, x, y, masks, 4, 7)
    native_rng = torch.get_rng_state()
    native.total.backward()
    grad = {k: v.grad.clone() for k, v in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    action = torch.zeros_like(y, dtype=torch.bool)
    policy = Policy(2, .25, .5, signal, "cpu")
    previous = policy.read_previous(4, 7)
    diagnostic = Diagnostics(cfg, "cpu")
    domains = x[:, -1].long()
    capture = {}

    def observe(student, target):
        obs = policy.observe_clean(student, target, y, masks, domains, 7)
        diagnostic.observe(previous, action.new_zeros((3, 2)), obs, y, masks, domains, student, target,
                           action, action, action, action, action, action.new_zeros((3, 2)))

    # Diagnostics and prequential observation are retained during forced-off recovery.
    actual = obj.active_terms(model, teacher, cfg, x, y, masks, action, 4, 7, observe, True,
                              diagnostics=diagnostic, capture=capture.update)
    assert exact(torch.get_rng_state(), native_rng)
    assert exact(actual, native)
    assert exact(capture["perturbed"][:, 4:], capture["embedding"][:, 4:])
    assert all(p.grad is None for p in model.parameters())
    check_detached(**{name: capture[name] for name in ("p", "q", "inner_target", "outer_target",
                                                       "delta", "gradient", "radius")})
    assert capture["embedding"].requires_grad and capture["perturbed"].requires_grad
    outer_gradient = torch.autograd.grad(actual.consistency, model.embedding.weight, retain_graph=True)[0]
    assert outer_gradient[:, :4].abs().sum() > 0 and outer_gradient[:, 4:].abs().sum() > 0
    actual.total.backward()
    assert all(exact(v.grad, grad[k]) for k, v in model.named_parameters())
    assert not any(p.grad is not None for p in teacher.parameters())
    assert model.training and not teacher.training
    assert not policy.state.any()
    policy.commit()
    assert policy.state[..., 0].sum() == 16
    diag = diagnostic.records()
    assert diag["total_slots"] == 16 and diag["action_slots"] == 0
    assert diag["row_modes"] == [8, 0, 0, 0]


def test_all_on_and_mixed_direction_targets(tiny):
    cfg, model, teacher, x, y, masks = tiny
    rng = torch.get_rng_state()
    reference = va.loss_terms(model, teacher, dict(cfg, mechanism="A5"), x, y, masks, 4, 7)
    torch.set_rng_state(rng)
    all_on = torch.ones_like(y, dtype=torch.bool)
    actual = obj.active_terms(model, teacher, cfg, x, y, masks, all_on, 4, 7, lambda *_: None, False)
    assert exact(reference, actual)
    mixed = torch.tensor([[0,0],[0,1],[1,0],[1,1]] * 2, dtype=torch.bool)
    traces = {}
    for arm in ("P", "B", "L", "T"):
        torch.set_rng_state(rng)
        out = {}
        obj.active_terms(model, teacher, dict(cfg, arm=arm), x, y, masks, mixed, 4, 7,
                         lambda *_: None, True, capture=out.update)
        traces[arm] = out
    assert torch.equal(traces["B"]["inner_target"], traces["B"]["p"])
    assert torch.equal(traces["B"]["outer_target"], torch.where(mixed, traces["B"]["q"], traces["B"]["p"]))
    assert torch.equal(traces["L"]["radius"], traces["T"]["radius"])
    assert torch.equal(traces["L"]["outer_target"], traces["L"]["p"])
    assert torch.equal(traces["T"]["outer_target"], torch.where(mixed, traces["T"]["q"], traces["T"]["p"]))
    assert torch.equal(traces["P"]["radius"][~mixed.any(1)], traces["L"]["radius"][~mixed.any(1)])
    assert not torch.equal(traces["P"]["gradient"], traces["B"]["gradient"])
    # L/T inherit the selected gradient's dose but preserve the local direction.
    assert torch.allclose(traces["P"]["radius"].norm(dim=1), traces["L"]["radius"].norm(dim=1), atol=1e-7)


def test_matched_radius_zero_small_and_all_off():
    local = torch.tensor([[0.,0.], [1e-11,0.], [0.,2e-10], [1.,2.]])
    selected = torch.tensor([[1.,0.], [0.,2e-10], [2.,1.], [2.,1.]])
    scale = torch.ones((4,1))
    action = torch.tensor([[1,0], [1,1], [0,0], [1,0]], dtype=torch.bool)
    radius, target_eta, _, unmatched = obj.matched_radius(local, selected, scale, .1, action)
    assert unmatched.tolist() == [True,False,False,False]
    assert radius[0].eq(0).all()
    assert torch.isclose(radius[1].norm(), .1 * target_eta[1])
    # Native multiply/divide order is significant on below-clamp all-off rows.
    native_exact = (.1 * scale) * (local / local.norm(dim=1, keepdim=True).clamp_min(1e-8))
    assert torch.equal(radius[2], native_exact[2])
    assert torch.isclose(radius[3].norm(), torch.tensor(.1))


def test_engine_commits_and_reconstructs_complete_actions(tiny, tmp_path):
    cfg, model, teacher, x, y, masks = tiny
    path = tmp_path / "source.gz"
    engine = obj.Engine(cfg, "cpu", action_path=path)
    for e in range(1, 4):
        engine.begin_epoch(e)
        assert engine.end_epoch()["total_slots"] == 0
    engine.begin_epoch(4)
    for step, B in [(7,8),(8,4)]:
        engine.loss_terms(model, teacher, x[:B], y[:B], masks[:, :B], 4, step,
                          np.arange(B, dtype=np.int64), "order")
        with pytest.raises(ValueError):
            engine.end_epoch()
        assert engine.policy.last_step == step-1
        engine.commit()
    source = engine.end_epoch()
    engine.close(require_complete=True)
    assert source["total_slots"] == 24 and len(source["geometry"]) == 2
    for arm in ("G", "D", "L", "T"):
        control_cfg = dict(cfg, arm=arm, config_hash=arm, source_config_hash=cfg["config_hash"])
        control = obj.Engine(control_cfg, "cpu", source_path=path)
        for e in range(1,4):
            control.begin_epoch(e)
            control.end_epoch()
        control.begin_epoch(4)
        for step, B in [(7,8),(8,4)]:
            control.loss_terms(model, teacher, x[:B], y[:B], masks[:, :B], 4, step,
                               np.arange(B, dtype=np.int64), "order", domain_ids=x[:B,-1].numpy())
            control.commit()
        summary = control.end_epoch()
        control.close(require_complete=True)
        assert summary["source_prefix_digest"] == source["action_prefix_digest"]
        assert summary["action_slots"] == source["action_slots"]
        assert summary["row_modes"] == source["row_modes"]
