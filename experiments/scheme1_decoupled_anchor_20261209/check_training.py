"""Check Stage 1.1 routing and G-D0 algebra on controlled CPU minibatches."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_step2_20261207 import worker as step2
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import (
    objectives as source_objectives,
)
from experiments.scheme1_decoupled_anchor_20261209 import worker
from experiments.scheme1_decoupled_anchor_20261209.diagnostics import RouteMoments, evaluate
from experiments.scheme1_decoupled_anchor_20261209.models import (
    gaussian_objective, install_semantic_gate, routed_forward, routed_objective, row_noise,
)

SEED = 2022
CPU = torch.device("cpu")
FEATURES = SimpleNamespace(**baseline.LOCK["data"]["features"])
X = torch.zeros((8, 34), dtype=torch.float32)
X[:, -1] = torch.tensor([2, 0, 1, 0, 2, 1, 0, 1])
Y = torch.tensor([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [0, 0], [1, 1], [1, 0]],
                 dtype=torch.float32)
IDS = np.array([104, 72218, 98, 3200, 84, 921, 14_060, 200])
D0 = np.flatnonzero(X[:, -1].numpy() == 0)
BUNDLE = SimpleNamespace(features=FEATURES, val_x=X.numpy(), val_y=Y.numpy())
VIEW_CONFIG = dict(num_views=1, view_family="gaussian", pairing="iid")


def protocol(arm):
    return worker.configuration(SimpleNamespace(
        arm=arm, model=step2.M3, data_root=step2.INPUT_ROOT,
        epochs=50, batch_size=1024, eval_batch_size=40960, lr=.001,
        weight_decay=1e-5, dropout=.30, rho=.999,
    ))


def build(routed=False):
    baseline.setup(SEED, baseline.A1, CPU)
    model = baseline.build_model(BUNDLE, baseline.A1)
    if routed:
        install_semantic_gate(model)
    return model


def digest(model):
    return baseline.state_digest(model.state_dict())


def zero_or_none(grads):
    return all(value is None or torch.count_nonzero(value) == 0 for value in grads)


def check_gaussian(config):
    for case, x, indices, kappa, mix in (
        ("zero dose", X, D0, 0., .5),
        ("zero mix", X, D0, .1, 0.),
        ("no d0", X.clone(), np.empty(0, dtype=np.int64), .1, .5),
    ):
        if case == "no d0":
            x[:, -1] = 1
        native, actual = build(), build()
        initial_rng = torch.random.get_rng_state()
        optimizers = [baseline.make_optimizer(model, config) for model in (native, actual)]
        shadows = [baseline.Shadow(model, config["rho"]) for model in (native, actual)]
        expected = baseline.objective(native, x, Y, baseline.A1, {"domains": ()}, SEED, 1)[0]["loss"]
        final_rng = torch.random.get_rng_state()
        torch.random.set_rng_state(initial_rng)
        values, diagnostic, trace = gaussian_objective(
            actual, x, Y, IDS, indices, seed=SEED, epoch=1, step=1, kappa=kappa, mix=mix, trace=True,
        )
        torch.testing.assert_close(values["loss"], expected, rtol=0, atol=0)
        assert diagnostic is None and trace is None and torch.equal(final_rng, torch.random.get_rng_state())
        expected.backward()
        values["loss"].backward()
        for p, q in zip(native.parameters(), actual.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for optimizer, shadow in zip(optimizers, shadows, strict=True):
            optimizer.step()
            shadow.update()
        assert digest(native) == digest(actual)
        assert digest(shadows[0].model) == digest(shadows[1].model)

    model = build()
    step, epoch = 37, 2
    key = source_objectives.view_key("kuairand", SEED, "train", step, "gaussian", 1)
    vendor = baseline.views.draw_view(model, len(D0), "gaussian", key, CPU)
    with patch("experiments.scheme1_decoupled_anchor_20261209.models.row_noise",
               return_value=vendor["noise"].numpy()):
        initial_rng = torch.random.get_rng_state()
        actual, sums, trace = gaussian_objective(
            model, X, Y, IDS, D0, seed=SEED, epoch=epoch, step=step, kappa=.1, mix=.5, trace=True,
        )
    grads_actual = torch.autograd.grad(actual["loss"], tuple(model.parameters()))
    final_rng = torch.random.get_rng_state()
    torch.random.set_rng_state(initial_rng)
    with torch.random.fork_rng(devices=[]):
        ref_clean = F.binary_cross_entropy(model(X.T), Y, reduction="none")
        assert torch.equal(final_rng, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(trace["dropout_seed"])
        ref_prediction = model(X[D0].T, view=vendor, kappa=.1)
        ref_view = F.binary_cross_entropy(ref_prediction, Y[D0], reduction="none")
        reference = (ref_clean.sum() + .5 * (ref_view.sum() - ref_clean[D0].sum())) / (2 * len(X))
    torch.testing.assert_close(actual["loss"], reference, rtol=0, atol=0)
    torch.testing.assert_close(sums[0], ref_clean[D0].sum(), rtol=0, atol=0)
    torch.testing.assert_close(sums[1], ref_view.sum(), rtol=0, atol=0)
    assert trace["row_ids_hash"] == baseline.bytes_sha(IDS[D0])
    assert trace["noise_hash"] == vendor["hash"]
    ref_grad = torch.autograd.grad(reference, tuple(model.parameters()), retain_graph=True)
    for calculated, expected in zip(grads_actual, ref_grad, strict=True):
        torch.testing.assert_close(calculated, expected, rtol=0, atol=0)
    assert not zero_or_none(torch.autograd.grad(ref_view.sum(), tuple(model.embedding.parameters())))

    # The vendored replacement supplies the same calculation with its original step-key draw.
    model.eval()
    source, _ = source_objectives.losses(model, X.T, Y, 0, VIEW_CONFIG, "kuairand", SEED, step)
    with patch("experiments.scheme1_decoupled_anchor_20261209.models.row_noise",
               return_value=vendor["noise"].numpy()):
        actual, _, _ = gaussian_objective(
            model, X, Y, IDS, D0, seed=SEED, epoch=epoch, step=step, kappa=.1, mix=.5,
        )
    torch.testing.assert_close(actual["loss"], source, rtol=0, atol=0)
    for calculated, expected in zip(torch.autograd.grad(actual["loss"], tuple(model.parameters())),
                                    torch.autograd.grad(source, tuple(model.parameters())), strict=True):
        torch.testing.assert_close(calculated, expected, rtol=0, atol=0)

    embedded = model.embedding(X[D0].T, model.features, squeeze_dim=True)
    transformed = baseline.views.apply_view(embedded, model.perturb_slices, vendor)
    bounds = tuple(model.field_slices.values())
    for i, (lo, hi) in enumerate(model.perturb_slices):
        field = embedded[:, lo:hi]
        expected = field + .1 * field.square().mean(1, keepdim=True).sqrt() * vendor["noise"][:, i]
        torch.testing.assert_close(transformed[:, lo:hi], expected)
    lo, hi = bounds[-1]
    torch.testing.assert_close(transformed[:, lo:hi], embedded[:, lo:hi], rtol=0, atol=0)
    noise = row_noise(IDS[D0], SEED, epoch, 33)
    np.testing.assert_array_equal(noise[::-1], row_noise(IDS[D0][::-1], SEED, epoch, 33))
    manual_key = np.random.SeedSequence([SEED, 1, epoch, int(IDS[D0[1]])])
    expected = np.random.Generator(np.random.PCG64(manual_key)).standard_normal((33, 16), dtype=np.float32)
    np.testing.assert_array_equal(noise[1], expected)


def check_routing(configs):
    native = build()
    native_rng = torch.random.get_rng_state()
    instances = []
    for _ in configs:
        instances.append(build(routed=True))
        assert torch.equal(native_rng, torch.random.get_rng_state())
    with torch.no_grad():
        native(X.T)
        after_native = torch.random.get_rng_state()
        torch.random.set_rng_state(native_rng)
        instances[0](X.T)
        assert torch.equal(after_native, torch.random.get_rng_state())
    assert len({digest(model) for model in instances}) == 1
    assert all(worker.base_parameter_hash(model) == worker.base_parameter_hash(native) for model in instances)
    model = instances[0]
    shadow = baseline.Shadow(model, .999)
    assert digest(model) == digest(shadow.model)
    model.eval()
    shadow.model.eval()
    predictions, _, _, gates = model(X.T, diagnostics=True)
    assert predictions.shape == (len(X), 2)
    torch.testing.assert_close(gates.sum(-1), torch.ones_like(gates.sum(-1)))
    domain = X[:, -1].long()
    with torch.no_grad():
        star = model.star(model.embedding(X.T, model.features, squeeze_dim=True),
                          [domain == d for d in range(3)])
        a_d, a_t = model.gate.semantic_features(model.lookup_anchor(X.T))
        for d in range(3):
            for t in range(2):
                mask = domain == d
                weights = model.gate.weights(star, domain, a_d, a_t, t, d)
                torch.testing.assert_close(gates[mask, t], weights[mask])
                shared = [expert(star[mask]) for expert in model.expert]
                experts = torch.stack(
                    [*shared, model.domain_expert[d](star[mask]), model.task_expert[t](star[mask])], dim=1,
                )
                fused = 3 * (weights[mask, :, None] * experts).sum(dim=1)
                torch.testing.assert_close(predictions[mask, t], model.tower[3 * t + d](fused).squeeze(1).sigmoid())
    terms = routed_objective(model, shadow.model, X, Y, configs[0])
    tables = (model.gate.domain_anchor.weight, model.gate.task_anchor.weight)
    base = (*model.embedding.parameters(), model.shared_weight, *model.star_mlp.parameters())
    aug = (*model.gate.domain_aug.parameters(), *model.gate.task_aug.parameters())
    for name, table, other in (("domain_aux", tables[0], tables[1]), ("task_aux", tables[1], tables[0])):
        grads = torch.autograd.grad(terms[name], (table, other, *base), allow_unused=True, retain_graph=True)
        assert grads[0] is not None and grads[0].abs().sum() > 0 and zero_or_none(grads[1:])
    pred_grads = torch.autograd.grad(terms["predictive"], (*tables, *base, *aug),
                                    retain_graph=True, allow_unused=True)
    assert zero_or_none(pred_grads[:2])
    assert not zero_or_none(pred_grads[2:2 + len(base)]) and not zero_or_none(pred_grads[-len(aug):])
    anchored = model.lookup_anchor(X.T).detach().requires_grad_()
    star = model.star(model.embedding(X.T, model.features, squeeze_dim=True), [domain == d for d in range(3)])
    a_d, a_t = model.gate.semantic_features(anchored)
    weights = model.gate.weights(star, domain, a_d, a_t, 0, 0)
    fixed_expert_loss = (weights * torch.arange(6)).sum()
    grads = torch.autograd.grad(fixed_expert_loss, (anchored, *base, *tables, *aug), allow_unused=True)
    assert zero_or_none(grads[:-len(aug)]) and not zero_or_none(grads[-len(aug):])

    ctrl = instances[2]
    control = routed_objective(ctrl, shadow.model, X, Y, configs[2])
    torch.testing.assert_close(control["loss"], control["predictive"], rtol=0, atol=0)
    control["loss"].backward()
    ctrl_anchor = ctrl.gate.domain_anchor.weight
    assert ctrl_anchor.grad is not None and torch.count_nonzero(ctrl_anchor.grad) == 0
    start = ctrl_anchor.detach().clone()
    baseline.make_optimizer(ctrl, configs[2]).step()
    assert not torch.equal(ctrl_anchor, start)

    opt = baseline.make_optimizer(model, configs[1])
    inputs = X.T
    for _ in range(2):
        old_anchors = shadow.model.lookup_anchor(inputs)
        torch.testing.assert_close(
            routed_forward(model, shadow.model, inputs, "ema_fast")[0], model(inputs, anchor=old_anchors)[0],
            rtol=0, atol=0,
        )
        online = routed_forward(model, shadow.model, inputs, "online")[0]
        torch.testing.assert_close(online, model(inputs)[0], rtol=0, atol=0)
        fast = routed_forward(shadow.model, shadow.model, inputs, "ema_fast")[0]
        torch.testing.assert_close(fast, routed_forward(shadow.model, shadow.model, inputs, "online")[0],
                                   rtol=0, atol=0)
        assert all(not p.requires_grad and p.grad is None for p in shadow.model.parameters())
        old_weight = next(shadow.model.embedding.parameters()).clone()
        opt.zero_grad(set_to_none=True)
        routed_objective(model, shadow.model, X, Y, configs[1])["loss"].backward()
        opt.step()
        torch.testing.assert_close(shadow.model.lookup_anchor(inputs), old_anchors, rtol=0, atol=0)
        torch.testing.assert_close(
            routed_forward(model, shadow.model, inputs, "ema_fast")[0], model(inputs, anchor=old_anchors)[0],
            rtol=0, atol=0,
        )
        shadow.update()
        expected_weight = old_weight.mul(.999).add(next(model.embedding.parameters()), alpha=1 - .999)
        torch.testing.assert_close(next(shadow.model.embedding.parameters()), expected_weight, rtol=0, atol=0)
        assert not torch.equal(shadow.model.lookup_anchor(inputs), old_anchors)

    with torch.no_grad():
        for gate in model.gate.gates:
            gate[-1].weight.zero_()
            gate[-1].bias.zero_()
    _, _, _, gates = model(inputs, diagnostics=True)
    prior = torch.tensor([1 / 12] * 4 + [1 / 3] * 2)
    torch.testing.assert_close(gates, prior.expand_as(gates))
    routed_config = dict(configs[0], eval_batch_size=3)
    metrics, diagnostics, previous = evaluate(model, shadow.model, BUNDLE, routed_config, CPU, None)
    assert metrics["d0t0_n"] == 3 and metrics["d2t1_positives"] == 1
    assert diagnostics["cells"]["d0t0"]["adjacent_mean_absolute_change"] is None
    _, next_diagnostics, _ = evaluate(model, shadow.model, BUNDLE, routed_config, CPU, previous)
    for cell in next_diagnostics["cells"].values():
        np.testing.assert_allclose(cell["probability_mean"], prior.numpy())
        assert max(cell["probability_sd"]) < 1e-7
        assert 0 < cell["entropy_mean"] < np.log(6)
        assert cell["adjacent_mean_absolute_change_over_gates"] == 0
    tie = baseline.best_by_readout([
        dict(readout="online", macro_auc=.69, epoch=20),
        dict(readout="online", macro_auc=.69, epoch=10),
        dict(readout="ema_fast", macro_auc=np.nextafter(.69, 1), epoch=50),
        dict(readout="ema_fast", macro_auc=.69, epoch=3),
    ])
    assert tie["online"]["epoch"] == 10 and tie["ema_fast"]["epoch"] == 50


def check_row_aligned_moments():
    rng = np.random.default_rng(SEED)
    values = rng.dirichlet(np.ones(6), size=(len(X), 2)).astype(np.float32)
    new_values = np.roll(values, 1, axis=0)
    domains = X[:, -1].numpy()
    moments = RouteMoments(Y.numpy(), domains, values.copy())
    for start, end in ((0, 3), (3, 6), (6, 8)):
        moments.add(start, new_values[start:end], domains[start:end], Y.numpy()[start:end])
    diagnostics = moments.finish()
    difference = np.abs(new_values - values)
    np.testing.assert_allclose(diagnostics["adjacent_mean_absolute_change"], difference.mean())
    for d in range(3):
        for t in range(2):
            cell = diagnostics["cells"][f"d{d}t{t}"]
            select = domains == d
            np.testing.assert_allclose(cell["probability_mean"], new_values[select, t].mean(axis=0))
            np.testing.assert_allclose(cell["probability_sd"], new_values[select, t].std(axis=0), rtol=1e-6)
            np.testing.assert_allclose(cell["adjacent_mean_absolute_change"], difference[select, t].mean(axis=0))
    np.testing.assert_array_equal(moments.current, new_values)


def check_cuda_rng(device):
    baseline.setup(SEED, baseline.A1, device)
    model = baseline.build_model(BUNDLE, baseline.A1).to(device)
    x, y = X.to(device), Y.to(device)
    initial = torch.cuda.get_rng_state(device)
    models_cpu_rng = torch.random.get_rng_state()
    with torch.no_grad():
        model(x.T)
        expected = torch.cuda.get_rng_state(device)
        torch.cuda.set_rng_state(initial, device)
        values, _, _ = gaussian_objective(
            model, x, y, IDS, D0, seed=SEED, epoch=1, step=1, kappa=.1, mix=.5,
        )
    assert torch.isfinite(values["loss"])
    assert torch.equal(expected, torch.cuda.get_rng_state(device))
    assert torch.equal(models_cpu_rng, torch.random.get_rng_state())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=int, help="also check the selected CUDA device RNG")
    args = parser.parse_args()
    check_gaussian(protocol(worker.GD0))
    check_routing([protocol(arm) for arm in (worker.ON, worker.EMA, worker.CTRL)])
    check_row_aligned_moments()
    if args.cuda is not None:
        check_cuda_rng(torch.device("cuda", args.cuda))
    print("Training self-check passed")
