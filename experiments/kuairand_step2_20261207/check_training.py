"""Exercise Step 2 objectives on a small CPU batch of frozen Train rows."""
import json
from types import SimpleNamespace

import numpy as np
import torch

from . import worker
from .worker import baseline


def check_model(bundle, model_name, x, y, alpha, balance, seed):
    hg = model_name == worker.HG
    base_arm = baseline.HG if hg else baseline.A1
    baseline.setup(seed, base_arm, torch.device("cpu"))
    model = baseline.build_model(bundle, base_arm)
    reference = baseline.REPO / "research_report/kuairand_diagnosis_20261205/runs"
    manifest = json.loads((reference / base_arm / f"s{seed}" / "attempt1/run_manifest.json").read_text())
    assert baseline.state_digest(model.state_dict()) == manifest["init_hash"]
    shadow = baseline.Shadow(model, .999)
    layer = worker.embedding_layer(model, hg)
    cfg = dict(baseline.config_for(base_arm), model=model_name, base_arm=base_arm, regularizer="trust",
               lambda_tr=.05, kappa=.1, lambda_p=.5, dombal=False, weight_decay=0 if hg else 1e-5)
    cpu_rng = torch.get_rng_state()
    original, _ = baseline.objective(model, x, y, base_arm, cfg, seed, 1)
    torch.set_rng_state(cpu_rng)
    trust = worker.objective(model, shadow, x, y, cfg, alpha, balance, seed, 1)
    assert trust["trust"].requires_grad and trust["trust"].item() == 0.
    torch.testing.assert_close(trust["loss"], original["loss"], rtol=1e-6, atol=1e-7)
    if hg:
        for name in ("predictive", "domain_aux", "task_aux"):
            torch.testing.assert_close(trust[name], original[name])

    optim = baseline.make_optimizer(model, cfg)
    before = [p.detach().clone() for p in shadow.model.parameters()]
    worker.update(model, optim, shadow, x, y, cfg, alpha, balance, seed, 1)
    for prev, live, fast in zip(before, model.parameters(), shadow.model.parameters(), strict=True):
        assert torch.equal(fast, prev.mul_(.999).add_(live.detach(), alpha=1-.999))
        assert not fast.requires_grad and fast.grad is None
    trust = worker.objective(model, shadow, x, y, cfg, alpha, balance, seed, 2)
    emb_params = tuple(layer.parameters())
    grads = torch.autograd.grad(trust["trust"], emb_params, allow_unused=True)
    assert trust["trust"] > 0 and any(g is not None and g.abs().sum() > 0 for g in grads)

    cfg["regularizer"] = "perturb"
    rng = torch.get_rng_state()
    pert = worker.objective(model, shadow, x, y, cfg, alpha, balance, seed, 2)
    grads = torch.autograd.grad(pert["perturb"], emb_params, allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    torch.set_rng_state(rng)
    cfg["dombal"] = True
    balanced = worker.objective(model, shadow, x, y, cfg, alpha, balance, seed, 2)
    torch.set_rng_state(rng)
    pred, aux = worker.prediction_terms(model, x, y, hg, natural=True)
    expected = (balance[x[:, -1].long()] * pred).mean()
    torch.testing.assert_close(expected, balanced["predictive"])
    torch.testing.assert_close(pert["perturb"], balanced["perturb"], rtol=0, atol=0)
    torch.testing.assert_close(balanced["loss"], sum(aux.values(), expected) + pert["perturb"])
    for p in shadow.model.parameters():
        assert not p.requires_grad and p.grad is None


def main():
    data = worker.INPUT_ROOT / "train_validation_inputs/kuairand"
    schema = json.loads((data / "features.json").read_text())
    bundle = SimpleNamespace(features=SimpleNamespace(**schema))
    train_x, train_y = [np.load(data / f"train_{key}.npy", mmap_mode="r", allow_pickle=False)
                        for key in ("x", "y")]
    stats = worker.domain_statistics(train_x, train_y)
    assert stats["rows"] == [172782, 1743898, 89452]
    assert stats["positives"] == [[15704, 7121], [658901, 446583], [55180, 43367]]
    np.testing.assert_allclose(np.average(stats["balance"], weights=stats["rows"]), 1., atol=1e-15, rtol=0)
    alpha, balance = [torch.tensor(stats[key], dtype=torch.float32) for key in ("alpha", "balance")]
    seed = 2022
    order = baseline.epoch_order(seed, len(train_y), 1, None)[:96]
    x, y = torch.tensor(train_x[order]), torch.tensor(train_y[order])
    assert set(x[:, -1].tolist()) == {0, 1, 2}
    for model_name in (worker.M3, worker.HG):
        check_model(bundle, model_name, x, y, alpha, balance, seed)

    # Noise has its own stream and the additive view retains the identity derivative.
    e = x.detach().requires_grad_(True)
    teacher = x.detach().clone().requires_grad_(True)
    a = alpha[x[:, -1].long()]
    rng = torch.get_rng_state()
    view = worker.perturb_embedding(e, teacher, a, seed, 5, .1)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(view, worker.perturb_embedding(e, teacher, a, seed, 5, .1))
    assert not torch.equal(view, worker.perturb_embedding(e, teacher, a, seed, 6, .1))
    online_grad, teacher_grad = torch.autograd.grad(view.sum(), (e, teacher), allow_unused=True)
    assert torch.equal(online_grad, torch.ones_like(e)) and teacher_grad is None
    print(json.dumps(dict(device="cpu", seed=seed, train_rows=len(y), test_access_count=0,
                          checks=["initial_hashes", "native_losses", "shadow_timing", "trust_gradient",
                                  "perturb_gradient", "domain_weights", "hypergate_aux", "noise_replay"])))


if __name__ == "__main__":
    main()
