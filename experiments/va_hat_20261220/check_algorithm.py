"""Numerical checks on a fixed few real rows and synthetic perturbation geometry."""
import argparse
import copy
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import models as m, provenance as p, diagnostics
from experiments.kuairand_diagnosis_20261205 import train as baseline


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(value, b[key]) for key, value in a.items())
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            random.getstate(), np.random.get_state())


def restore_rng(state, device):
    cpu, cuda, py, numpy = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)
    random.setstate(py)
    np.random.set_state(numpy)


def sample(bundle, device):
    indices = np.concatenate([np.flatnonzero(bundle.train_x[:, -1] == d)[:4] for d in range(3)])
    x = torch.as_tensor(bundle.train_x[indices].copy(), device=device)
    y = torch.as_tensor(bundle.train_y[indices].copy(), device=device)
    return x, y, m.membership(x[:, -1])


def check_inputs():
    source_hash = p.digest(p.preflight_inputs())
    locks = []
    for profile in p.PROFILES:
        for seed in p.SEEDS:
            key = profile, "A5_BASE", seed
            config = p.config(key)
            bundle = p.load_inputs(config["dataset"])
            model = m.initialize(bundle, config, torch.device("cpu"))
            init = baseline.state_digest(model.state_dict())
            assert init == p.expected_init(key)
            gen = p.order_generator(key)
            hashes = [p.r7.ordered_row_hash(config["dataset"], p.epoch_order(key, epoch, bundle, gen), bundle)
                      for epoch in p.EPOCHS]
            order = p.digest(hashes)
            assert order == p.expected_order(key)
            locks.append(dict(key=list(key), init=init, order_digest=order))
    return dict(source_hash=source_hash, roster=len(p.roster()), locks=locks)


def residual(a, b):
    difference = (a - b).double()
    size = float(a.double().norm())
    relative = float(difference.norm()) / max(size, 1e-30)
    max_abs = float(difference.abs().max())
    assert relative <= 1e-4 or max_abs <= 1e-7
    return dict(relative=relative, max_abs=max_abs, nonzero=int(a.ne(0).any(dim=1).sum()))


def check_decomposition(model, teacher, config, x, masks):
    dataset, width = config["dataset"], config["non_domain_width"]
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        embedding = m.embed(model, dataset, x).detach()
        p_target = m.forward_from_embedding(model, dataset, embedding, masks).sigmoid()
        q_target = m.forward_clean_logits(teacher, dataset, x, masks).sigmoid()
        q_base = m.forward_from_embedding(teacher, dataset, embedding, masks).sigmoid()
    _, scale, random_direction = m.random_probe(config, embedding, 4, 1)
    delta = (config["xi"] * scale * random_direction).requires_grad_(True)
    e, protected = embedding[:, :width], embedding[:, width:]
    z = m.forward_from_embedding(model, dataset, torch.cat((e + delta, protected), dim=1), masks)
    pr = z.detach().sigmoid()
    weights = {"local": pr - p_target, "hist": p_target - q_target, "HA": pr - q_target}
    grads = {}
    terms = {}
    for component, weight in weights.items():
        full = weight / (2 * len(x))
        grads[component] = torch.autograd.grad(z, delta, full, retain_graph=True)[0]
        task = []
        for t in range(2):
            output = full.clone()
            output[:, 1-t] = 0
            task.append(torch.autograd.grad(z, delta, output, retain_graph=True)[0])
        terms[component] = residual(grads[component], task[0] + task[1])
    terms["decomposition"] = residual(grads["HA"], grads["local"] + grads["hist"])
    for target, component in ((p_target, "local"), (q_target, "HA")):
        value = torch.autograd.grad(F.binary_cross_entropy_with_logits(z, target), delta, retain_graph=True)[0]
        terms[f"bce_{component}"] = residual(grads[component], value)

    teacher_delta = delta.detach().requires_grad_(True)
    t_logits = m.forward_from_embedding(teacher, dataset, torch.cat((e + teacher_delta, protected), dim=1), masks)
    teacher_g = torch.autograd.grad(F.binary_cross_entropy_with_logits(t_logits, q_base), teacher_delta)[0]
    assert bool(teacher_g.ne(0).any())
    assert not any(parameter.grad is not None for parameter in teacher.parameters())
    model.train()
    common = {"A2": grads["local"], "A3": grads["local"], "A4": teacher_g, "A5": grads["HA"],
              "A6": grads["HA"], "A7": grads["hist"], "A8": grads["HA"]}
    for arm, expected in common.items():
        direction = m.probe_direction(model, teacher, dict(config, mechanism=arm), embedding,
                                      masks, p_target, q_target, 4, 1)
        terms[f"direction_{arm}"] = residual(expected, direction.gradient)
        assert not direction.gradient.requires_grad
        perturbed, radius = m.perturb(embedding, width, config["eps_rel"], direction)
        assert torch.equal(perturbed[:, width:], protected)
        dose = m.dose_values(radius, config["eps_rel"], direction)
        assert bool((dose.relative_radius <= 1.000002).all())
    assert not any(parameter.grad is not None for parameter in teacher.parameters())
    assert not any(parameter.grad is not None for parameter in model.parameters())
    return terms


def check_geometry(device):
    # Real ML_A00 batch width and size, with exact zero, below-clamp and
    # above-clamp synthetic gradients. Geometry alone needs no full network.
    generator = torch.Generator(device=device).manual_seed(2022)
    e = torch.randn((40960, 113), device=device, generator=generator)
    width = 96
    raw = e[:, :width].norm(dim=1)
    scale = raw[:, None].clamp_min(1e-6)
    g = torch.randn((len(e), width), device=device, generator=generator)
    g[0] = 0
    g[1:3] *= 1e-11
    unit = g / g.norm(dim=1, keepdim=True).clamp_min(1e-8)
    direction = m.Direction(raw, scale, unit, g)
    perturbed, radius = m.perturb(e, width, .05, direction)
    dose = m.dose_values(radius, .05, direction)
    assert torch.equal(perturbed[:, width:], e[:, width:])
    assert dose.zero[0] and dose.clamped[1:3].all()
    assert not dose.zero[1:].any() and not dose.clamped[3:].any()
    assert dose.relative_radius[0] == 0
    assert bool((dose.relative_radius <= 1.000002).all())
    assert torch.allclose(dose.relative_radius[3:], torch.ones_like(raw[3:]), rtol=2e-6)
    return dict(rows=len(e), width=width, zero_count=int(dose.zero.sum()), clamped_count=int(dose.clamped.sum()),
                max_relative_radius=float(dose.relative_radius.max()))


def train_step(model, shadows, opt, config, x, y, masks, historical=False, epoch=4):
    opt.zero_grad(set_to_none=True)
    if historical:
        old = p.r10.config(p.historical_key((config["profile"], config["arm_variant"], config["seed"])))
        terms = m.r10.loss_terms(model, shadows.teacher.model, old, x, y, masks, epoch, 1)
    else:
        terms = m.loss_terms(model, shadows.teacher.model, config, x, y, masks, epoch, 1)
    terms.total.backward()
    opt.step()
    shadows.update()
    hashes = {name: baseline.state_digest(estimate.state_dict()) for name, estimate in shadows.readouts(model).items()}
    return terms.total.detach().clone(), hashes


def check_state_parity(config, bundle, device):
    x, y, masks = sample(bundle, device)
    model = m.initialize(bundle, config, device)
    shadows = m.Shadows(model, config)
    assert shadows.teacher is not shadows.fast
    model_clone = copy.deepcopy(model)
    clone_shadows = m.Shadows(model_clone, config)
    opt = baseline.make_optimizer(model, config)
    clone_opt = baseline.make_optimizer(model_clone, config)
    original = rng_state(device)
    new_loss, new_hashes = train_step(model, shadows, opt, config, x, y, masks)
    end = rng_state(device)
    restore_rng(original, device)
    old_loss, old_hashes = train_step(model_clone, clone_shadows, clone_opt, config, x, y, masks, historical=True)
    assert new_loss.equal(old_loss) and new_hashes == old_hashes and exact(opt.state_dict(), clone_opt.state_dict())
    assert exact(rng_state(device), end)
    assert all(parameter.grad is None for parameter in shadows.teacher.model.parameters())
    # Preserve the updated teacher and student for a nonzero history difference.
    original = rng_state(device)
    before = {name: baseline.state_digest(estimate.state_dict()) for name, estimate in shadows.readouts(model).items()}
    measure = diagnostics.measure(model, shadows.teacher.model, config, bundle, 4, device)
    after = {name: baseline.state_digest(estimate.state_dict()) for name, estimate in shadows.readouts(model).items()}
    assert before == after and exact(rng_state(device), original) and model.training and not shadows.teacher.model.training
    new_loss, new_hashes = train_step(model, shadows, opt, config, x, y, masks)
    end = rng_state(device)
    restore_rng(original, device)
    old_loss, old_hashes = train_step(model_clone, clone_shadows, clone_opt, config, x, y, masks)
    assert new_loss.equal(old_loss) and new_hashes == old_hashes and exact(opt.state_dict(), clone_opt.state_dict())
    assert exact(rng_state(device), end)
    return dict(native_step_exact=True, diagnostic_step_exact=True, diagnostic_rows=len(measure["quality"]),
                gradient_decomposition=check_decomposition(model, shadows.teacher.model, config, x, masks))


def check_arms(config, bundle, device):
    x, y, masks = sample(bundle, device)
    model = m.initialize(bundle, config, device)
    teacher = m.Shadows(model, config).teacher.model
    # A tiny deterministic change makes the history target distinct for the check.
    with torch.no_grad():
        list(teacher.parameters())[-1].add_(.01)
    initial_rng = rng_state(device)
    after = None
    for arm in (f"A{i}" for i in range(9)):
        restore_rng(initial_rng, device)
        terms = m.loss_terms(model, teacher, dict(config, mechanism=arm, lambda_max=0. if arm=="A0" else 1.),
                             x, y, masks, 4, 1)
        current = rng_state(device)
        if after is None:
            after = current
        else:
            assert exact(after, current)
        assert model.training and not teacher.training
        assert all(parameter.grad is None for parameter in model.parameters())
        assert all(parameter.grad is None for parameter in teacher.parameters())
        assert (terms.consistency is None) == (arm == "A0")
        if terms.dose is not None:
            assert bool((terms.dose.relative_radius <= 1.000002).all())
            assert (terms.dose.raw_grad_norm is None) == (arm == "A1")
            if arm == "A1":
                assert torch.allclose(terms.dose.relative_radius, torch.ones_like(terms.dose.relative_radius), rtol=2e-6)
        del terms
    alias = m.Shadows(model, dict(config, mechanism="A8", rho_teacher=config["rho_fast"]))
    assert alias.fast is alias.teacher
    reference = baseline.Shadow(model, config["rho_fast"])
    alias.update()
    reference.update()
    assert baseline.state_digest(alias.fast.model.state_dict()) == baseline.state_digest(reference.model.state_dict())
    return dict(ambient_rng_exact=True, all_arms=9, teacher_frozen=True, shared_fast_single_update=True)


def check_warmup(config, bundle, device):
    x, y, masks = sample(bundle, device)
    reference = None
    for mechanism in (f"A{i}" for i in range(9)):
        arm_config = dict(config, mechanism=mechanism, lambda_max=0. if mechanism == "A0" else 1.)
        model = m.initialize(bundle, arm_config, device)
        shadows = m.Shadows(model, arm_config)
        opt = baseline.make_optimizer(model, arm_config)
        loss, hashes = train_step(model, shadows, opt, arm_config, x, y, masks, epoch=1)
        if reference is None:
            reference = loss, hashes
        else:
            assert loss.equal(reference[0])
            assert all(hashes[role] == reference[1][role] for role in (p.ONLINE, p.FAST))
            if mechanism == "A8":
                assert hashes[p.TEACHER] == hashes[p.FAST]
            else:
                assert hashes[p.TEACHER] == reference[1][p.TEACHER]
    return dict(warmup_all_arms_exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--only", default="all", choices=("all", "inputs", "algorithm"))
    args = parser.parse_args()
    results = dict(test_access_count=0)
    if args.only != "algorithm":
        results["inputs"] = check_inputs()
    if args.only != "inputs":
        device = torch.device(args.device)
        results["geometry"] = check_geometry(device)
        records = []
        for profile in p.PROFILES:
            for seed in p.SEEDS:
                cfg = p.config((profile, "A5_BASE", seed))
                bundle = p.load_inputs(cfg["dataset"])
                records.append(dict(profile=profile, seed=seed,
                                    **check_state_parity(cfg, bundle, device),
                                    **check_arms(cfg, bundle, device),
                                    **check_warmup(cfg, bundle, device)))
        results["algorithm"] = records
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
