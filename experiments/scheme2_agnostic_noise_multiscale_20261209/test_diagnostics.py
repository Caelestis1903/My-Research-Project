"""Synthetic mechanism checks for the registered S1/S2 implementation."""

import copy
import json

import numpy as np
import torch

from experiments.kuairand_diagnosis_20261205.train import Shadow
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.basic.features import SparseFeature

from experiments.scheme2_agnostic_noise_multiscale_20261209 import diagnostics as d
from experiments.scheme2_agnostic_noise_multiscale_20261209.preconditioner import step_with_diagonal


def test_native_and_diagonal_adam_preserve_distinct_step_and_grad_cases():
    first, second, lazy, missing = [torch.nn.Parameter(torch.tensor([.3, -.7])) for _ in range(4)]
    optimizer = torch.optim.Adam(
        [{"params": [first, second], "weight_decay": .1},
         {"params": [lazy, missing], "lr": .007, "betas": (.8, .97)}],
        lr=.01,
    )
    first.grad = torch.tensor([.2, -.5])
    optimizer.step()
    first.grad = None
    second.grad = torch.tensor([0., 0.])
    optimizer.step()
    initial = (first, second, lazy, missing)
    for p, g in zip(initial, (torch.zeros(2), torch.tensor([.6, .2]), torch.tensor([.1, -.9]), None)):
        p.grad = g
    native_params, native = copy.deepcopy((initial, optimizer))
    exact_params, exact = copy.deepcopy((initial, optimizer))
    for original, pc, pv in zip(initial, native_params, exact_params, strict=True):
        pc.grad = pv.grad = original.grad
    diagonal = torch.tensor([.02, 0.], dtype=torch.float64)
    native.step()
    step_with_diagonal(exact, {p: diagonal for p in exact_params})
    for p0, pc, pv in zip(initial, native_params, exact_params, strict=True):
        assert (pc in native.state) == (pv in exact.state)
        if p0.grad is None:
            assert torch.equal(p0, pv)
            continue
        c, v = native.state[pc], exact.state[pv]
        assert all(torch.equal(c[key], v[key]) for key in c)
        group = next(group for group in exact.param_groups if any(p is pv for p in group["params"]))
        beta1, beta2 = group["betas"]
        step = v["step"].item()
        mhat = v["exp_avg"].double() / (1 - beta1 ** step)
        vhat = v["exp_avg_sq"].double() / (1 - beta2 ** step)
        expected = p0.double() - group["lr"] * mhat / ((vhat + diagonal).sqrt() + group["eps"])
        assert torch.equal(expected[0].float(), pv[0])
        assert torch.equal(pc[1], pv[1])

    clean_params, clean = copy.deepcopy((initial, optimizer))
    for original, pc in zip(initial, clean_params, strict=True):
        pc.grad = original.grad
    step_with_diagonal(clean, {p: torch.zeros_like(p) for p in clean_params})
    assert all(torch.equal(a, b) for a, b in zip(clean_params, native_params, strict=True))


def test_streaming_moments_and_precision_keep_bias_and_zeros():
    fit = d.Moments(3, "cpu")
    data = torch.tensor([[1., 3., 0.], [3., 1., 0.], [5., 3., 0.], [7., 1., 0.]], dtype=torch.float64)
    for sample in data:
        fit.add(sample)
    mean, raw, var = fit.statistics()
    torch.testing.assert_close(mean, data.mean(0))
    torch.testing.assert_close(raw, data.square().mean(0))
    torch.testing.assert_close(var, data.var(0, unbiased=True))
    assert mean[0] > 0 and var[0] > var[1] > var[2] == 0

    class Layout:
        shared_size, device = 3, "cpu"
        fields = dict(embedding0=None, embedding1=None)
        ranges = dict(embedding0=slice(0, 1), embedding1=slice(1, 3))

    precision = d.FitPrecision(Layout)
    for draw in range(d.LOOKS[0]):
        precision.add(draw, torch.tensor([1. + 2 * (draw // d.BLOCKS % 2), -1., 0.], dtype=torch.float64))
    look = precision.look(d.LOOKS[0])
    assert look["status"] == "PASS"
    assert look["fields"]["embedding0"]["shared_variance_fraction"] == 1.
    assert look["fields"]["embedding1"]["point"] == 0.


def model_and_batches():
    torch.manual_seed(531)
    model = d.views.MDMTRec(
        [SparseFeature(0, 5, embed_dim=2), SparseFeature(1, 3, embed_dim=2)],
        domain_num=3, task_num=2, fcn_dims=[8, 4, 4, 2], expert_num=4,
        exp_d=1, exp_t=1, bal_d=1, bal_t=1,
    )
    model.field_slices = dict(field=(0, 2), domain_indicator=(2, 4))
    model.perturb_slices = [(0, 2)]
    for expert in (*model.expert, *model.domain_expert, *model.task_expert):
        expert.domain_specific.append(torch.nn.Dropout(.3))
    b1 = torch.stack([torch.arange(1024) % 5, torch.arange(1024) % 3], dim=1).float()
    b2 = b1.roll(2, dims=0)
    y1 = torch.stack([torch.arange(1024) % 2, torch.arange(1024) % 4 // 2], dim=1).float()
    y2 = y1.roll(2, dims=0)
    return model, ((b1, y1), (b2, y2))


def test_anchor_mechanics_with_synthetic_batches_and_scalar_thunk(monkeypatch):
    monkeypatch.setattr(d, "LOOKS", (16,))
    torch.set_num_threads(1)
    model, batches = model_and_batches()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    x, y = batches[0]
    torch.nn.functional.binary_cross_entropy(model(x.T), y).backward()
    optimizer.step()
    shadows = {"fast": Shadow(model, .999), "slow": Shadow(model, .999875)}
    context = dict(seed=2022, epoch=5, global_step=9800, row_digest="controlled_b1",
                   row_digest_b2="controlled_b2", feature_names=["field", "domain_indicator"])
    before = d.live_hashes(model, optimizer, shadows, x.device)
    outputs = {}
    original_probe = d.FixedGradients.run

    def checked_probe(self, *args, **kwargs):
        assert d.state_digest(self.model.state_dict()) == before["model"]
        return original_probe(self, *args, **kwargs)

    monkeypatch.setattr(d.FixedGradients, "run", checked_probe)

    def emit(name, payload):
        outputs[name] = json.loads(json.dumps(payload, allow_nan=False))

    @torch.inference_mode()
    def eval_stub(scratch):
        score = float(scratch(x[:4].T).mean())
        return {key: score for key in (*d.CELL_METRICS, "macro_auc", "macro_logloss")}

    result = d.audit_anchor(model, optimizer, shadows, batches, eval_stub, context, emit, lambda: False)
    assert result["before"] == before == result["after"]
    assert result["canonical_v_exact_moments_equal_clean"]
    assert result["status"] == "COMPLETE"
    assert outputs["s1.json"]["zero_checks"]["kappa_zero"]["exact_gradient_match"]
    assert outputs["s1.json"]["covered_domain_check"] == {"d0": "active", "d1": "zero", "d2": "zero"}
    assert set(outputs["s1.json"]["field_scope"]) == {"embedding.embed_dict.0.weight"}
    calls = outputs["s2.json"]["draws"]
    actions = outputs["s2.json"]["actions"]
    assert set(actions) == set(d.ACTIONS)
    assert [len(calls[a]) for a in d.ACTIONS] == [1, 16, 16, 16, 1]
    assert np.allclose([row["true_shared_center_residual_l2"] for row in calls["TRUE"]],
                       [row["injected_shared_l2"] for row in calls["ISO"]], rtol=1e-12, atol=0.)
    assert len({v["first"] for v in result["rng"]["purposes"].values()}) == 5

    cancelled = d.audit_anchor(model, optimizer, shadows, batches, eval_stub, context, emit, lambda: True)
    assert cancelled["status"] == "STOPPED"
    assert cancelled["before"] == before == cancelled["after"]
    assert outputs["s2.json"]["draws"] == {action: [] for action in d.ACTIONS}
