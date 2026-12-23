"""Broker-only short native A2/A5 endpoint and real-update parity checks."""
from __future__ import annotations

import argparse
import copy
import json
import struct
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import provenance as p
from .diagnostics import Diagnostics
from .objective import active_terms
from .policy import Policy
from .train import ProcessMemory, cuda_device, resources
from experiments.va_hat_20261220 import models as va
from experiments.va_hat_20261220.check_algorithm import rng_state, restore_rng
from experiments.kuairand_diagnosis_20261205 import train as baseline


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def exact(a, b):
    """Compare recovery state by type, shape, dtype and raw value bytes."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        # Flatten before reinterpreting the bytes, including scalar losses
        # and Adam's zero-dimensional step tensors.
        a_bytes = a.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        b_bytes = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        return a_bytes == b_bytes
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes(order="C") == b.tobytes(order="C")
    if isinstance(a, np.generic):
        return a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return len(a) == len(b) and all(exact(ka, kb) and exact(va, vb)
                                        for (ka, va), (kb, vb) in zip(a.items(), b.items(), strict=True))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return struct.pack("=d", a) == struct.pack("=d", b)
    return a == b


def check_detached(**tensors):
    """Assert attachment on live tensors before cpu_tree removes the graph."""
    for name, tensor in tensors.items():
        check(not tensor.requires_grad and tensor.grad_fn is None, f"{name} is attached")


def copy_order(order):
    """Retain the native ML tensor or KR array without aliasing its storage."""
    if isinstance(order, torch.Tensor):
        return torch.clone(order)
    if isinstance(order, np.ndarray):
        return np.copy(order)
    raise TypeError(f"Unexpected native order type: {type(order)}")


def cpu_tree(value):
    """Copy complete state to host, to avoid simultaneous resident models/graphs."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return copy.deepcopy(value)


def snapshot(model, shadows, optimizer, device):
    return dict(models=cpu_tree({name: estimator.state_dict() for name, estimator in shadows.readouts(model).items()}),
                adam=cpu_tree(optimizer.state_dict()), rng=rng_state(device),
                modes={name: estimator.training for name, estimator in shadows.readouts(model).items()})


def restore(state, model, shadows, optimizer, device):
    for name, estimator in shadows.readouts(model).items():
        estimator.load_state_dict(state["models"][name])
        estimator.train(state["modes"][name])
    optimizer.load_state_dict(copy.deepcopy(state["adam"]))
    optimizer.zero_grad(set_to_none=True)
    restore_rng(state["rng"], device)


def update(terms, model, shadows, optimizer, device):
    check(all(parameter.grad is None for parameter in model.parameters()), "Probe wrote student parameter gradients")
    check(all(parameter.grad is None for parameter in shadows.teacher.model.parameters()), "Probe wrote teacher gradients")
    value = cpu_tree(terms)
    terms.total.backward()
    gradients = cpu_tree({name: parameter.grad for name, parameter in model.named_parameters()})
    check(all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients.values()), "Nonfinite training gradient")
    optimizer.step()
    shadows.update()
    state = snapshot(model, shadows, optimizer, device)
    check(all(parameter.grad is None for parameter in shadows.fast.model.parameters()), "Fast shadow has gradients")
    check(all(parameter.grad is None for parameter in shadows.teacher.model.parameters()), "Teacher shadow has gradients")
    check(model.training and not shadows.fast.model.training and not shadows.teacher.model.training, "Model modes changed")
    return dict(terms=value, gradients=gradients, state=state)


def native_step(config, model, shadows, optimizer, x, y, masks, epoch, step, device):
    """Observe the actual native kernel without changing its computations."""
    trace = {}
    native_probe, native_perturb = va.probe_direction, va.perturb
    native_random, incumbent = va.random_probe, va.r7.vat_direction

    def random_probe(cfg, embedding, e, k):
        result = native_random(cfg, embedding, e, k)
        _, scale, unit = result
        delta = cfg["xi"] * scale * unit
        check_detached(delta=delta, random_unit=unit, scale=scale)
        trace["delta"] = cpu_tree(delta)
        trace["random_unit"] = cpu_tree(unit)
        return result

    def r7_incumbent(*args, **kwargs):
        result = incumbent(*args, **kwargs)
        check(kwargs["arm"] == va.p.r7.INCUMBENT, "Native ML A5 did not take R7 INCUMBENT")
        delta = va.r7.XI * result.emb_scale * result.emb_random
        check_detached(delta=delta, random_unit=result.emb_random, scale=result.emb_scale,
                       gradient=result.emb_gradient, unit=result.emb_adversarial)
        trace["delta"] = cpu_tree(delta)
        trace["random_unit"] = cpu_tree(result.emb_random)
        trace["incumbent"] = True
        return result

    def probe(student, teacher, cfg, embedding, membership, p_target, q_target, e, k):
        target = p_target if cfg["mechanism"] == "A2" else q_target
        check_detached(inner_target=target, outer_target=target)
        if p_target is not None:
            check_detached(p=p_target)
        if q_target is not None:
            check_detached(q=q_target)
        result = native_probe(student, teacher, cfg, embedding, membership, p_target, q_target, e, k)
        check_detached(gradient=result.gradient, unit=result.unit, scale=result.scale)
        trace.update(inner_target=cpu_tree(target), outer_target=cpu_tree(target),
                     gradient=cpu_tree(result.gradient), embedding=cpu_tree(embedding))
        return result

    def perturb(embedding, width, eps, direction):
        perturbed, radius = native_perturb(embedding, width, eps, direction)
        check_detached(radius=radius)
        check(embedding.requires_grad and perturbed.requires_grad, "Native outer embedding lost its training gradient")
        trace.update(radius=cpu_tree(radius), perturbed=cpu_tree(perturbed))
        return perturbed, radius

    with (patch.object(va, "probe_direction", probe), patch.object(va, "perturb", perturb),
          patch.object(va, "random_probe", random_probe), patch.object(va.r7, "vat_direction", r7_incumbent)):
        terms = va.loss_terms(model, shadows.teacher.model, config, x, y, masks, epoch, step)
    result = update(terms, model, shadows, optimizer, device)
    return result, trace


def proposed_step(config, model, shadows, optimizer, x, y, masks, epoch, step, device, action, diagnostic=True):
    trace = {}
    diagnostics = Diagnostics(config, device)
    domains = x[:, -1].long()
    policy = Policy(config["steps_per_epoch"], config["h"], config["rho_teacher"], config["signal"], device)
    # This fixture exercises one actual update at the registered epoch/step.
    # Earlier training history is unnecessary for a forced endpoint check.
    policy.last_step = step - 1
    previous = policy.read_previous(epoch, step)
    check(not bool(previous.available.any()), "Parity fixture did not start with empty statistics")

    def observe(student_logits, teacher_logits):
        observation = policy.observe_clean(student_logits, teacher_logits, y, masks, domains, step)
        diagnostics.observe(previous, policy.decide(previous), observation, y, masks, domains,
                            student_logits, teacher_logits, action, torch.ones_like(action), torch.zeros_like(action),
                            torch.zeros_like(action), action, None)

    def capture(tensors):
        check_detached(**{name: tensors[name] for name in ("p", "q", "inner_target", "outer_target",
                                                          "delta", "gradient", "radius")})
        check(tensors["embedding"].requires_grad and tensors["perturbed"].requires_grad,
              "Outer embedding lost its training gradient")
        trace.update(cpu_tree(tensors))

    terms = active_terms(model, shadows.teacher.model, config, x, y, masks, action, epoch, step, observe,
                         diagnostic, diagnostics=diagnostics, capture=capture)
    check(not bool(policy.state.any()), "Observation entered old state before Adam/EMA commit")
    result = update(terms, model, shadows, optimizer, device)
    policy.commit()
    check(bool(policy.state[..., 0].sum() > 0.), "Observation was not committed after successful updates")
    values = diagnostics.records()
    check(values["total_slots"] == 2 * len(x), "Diagnostic exposure differs")
    check(exact(trace["perturbed"][:, config["non_domain_width"]:], trace["embedding"][:, config["non_domain_width"]:]),
          "Protected embedding slice changed")
    return result, trace, values


def compare(native, proposed, native_trace, proposed_trace, label):
    for field in ("terms", "gradients", "state"):
        check(exact(native[field], proposed[field]), f"{label}: native {field} differs")
    for field in ("inner_target", "outer_target", "gradient", "radius", "perturbed", "embedding", "delta"):
        check(exact(native_trace[field], proposed_trace[field]), f"{label}: native {field} differs")


def pin_preflight(profile):
    records = [record for record in p.preflight()["native_cpu_replay"]["seeds"] if record["key"][0] == profile]
    check(len(records) == 5 and {record["key"][2] for record in records} == set(p.SEEDS), "Missing five-seed preflight coverage")
    for record in records:
        key = tuple(record["key"])
        check(record["init_hash"] == p.va.expected_init(key) and record["row_order_digest"] == p.va.expected_order(key)
              and record["epochs_verified"] == 50, "Preflight lock differs from EXP094")
    return records


def check_profile(profile, seed, device, monitor):
    primary = p.config(profile, "P", .25, seed)
    native_cfg = p.va.config(p.native_key(primary))
    a5_cfg = dict(native_cfg, mechanism="A5")
    bundle = p.load_inputs(primary["dataset"])
    locks = pin_preflight(profile)
    model = va.initialize(bundle, native_cfg, device)
    init = baseline.state_digest(model.state_dict())
    check(init == p.va.expected_init(p.native_key(primary)), "CUDA initialization differs from locked init")
    shadows = va.Shadows(model, native_cfg)
    optimizer = baseline.make_optimizer(model, native_cfg)
    check(all(baseline.state_digest(estimator.state_dict()) == init for estimator in shadows.readouts(model).values()),
          "Initial model/shadow states differ")
    generator = p.va.order_generator(p.native_key(primary))
    orders = {}
    for epoch in range(1, 10):
        order = p.va.epoch_order(p.native_key(primary), epoch, bundle, generator)
        digest = p.va.r7.ordered_row_hash(primary["dataset"], order, bundle)
        p.assert_order(primary, epoch, digest)
        if epoch in (1, 4, 9):
            orders[epoch] = copy_order(order)

    def batch(epoch, tail=False):
        order = orders[epoch]
        window = order[-primary["tail_rows"]:] if tail else order[:primary["batch_size"]]
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = va.membership(x[:, -1])
        check(int((masks.sum(dim=1) > 0).sum()) >= 2, "Parity real batch lacks mixed domain masks")
        return x, y, masks

    # Native probability BCE (KR) vs VA warmup, then retain one genuine Adam
    # update in the common snapshot so optimizer moments and EMA states are live.
    x, y, masks = batch(1, tail=True)
    initial = snapshot(model, shadows, optimizer, device)
    warm_step = primary["steps_per_epoch"]
    warm = va.loss_terms(model, shadows.teacher.model, native_cfg, x, y, masks, 1, warm_step)
    native_warm = update(warm, model, shadows, optimizer, device)
    del warm
    restore(initial, model, shadows, optimizer, device)
    if primary["dataset"] == p.va.KUAI:
        supervised = F.binary_cross_entropy(model(x.T), y)
        proposed_warm = update(va.Terms(supervised, None, supervised, native_warm["terms"][3].to(device), None, None),
                               model, shadows, optimizer, device)
        del supervised
    else:
        warm = va.loss_terms(model, shadows.teacher.model, primary, x, y, masks, 1, warm_step)
        proposed_warm = update(warm, model, shadows, optimizer, device)
        del warm
    check(exact(native_warm, proposed_warm), "Native warmup update differs")
    live = snapshot(model, shadows, optimizer, device)
    del initial, native_warm, proposed_warm, x, y, masks
    check(bool(live["adam"]["state"]), "Parity snapshot has no Adam moments")

    configs = [primary]
    for arm in ("G", "D", "L", "T"):
        configs.append(p.config(profile, arm, .25, seed, source_config_hash=primary["config_hash"]))
    for signal in ("bce", "rank"):
        bcfg = p.config(profile, "B", .25, seed, signal=signal)
        configs.extend((bcfg, p.config(profile, "GB", .25, seed, signal=signal, source_config_hash=bcfg["config_hash"])))
    records = []
    for epoch, tail in ((4, False), (9, True)):
        p.assert_running()
        x, y, masks = batch(epoch, tail)
        step = epoch * primary["steps_per_epoch"] if tail else (epoch-1) * primary["steps_per_epoch"] + 1
        action = torch.zeros_like(y, dtype=torch.bool)
        restore(live, model, shadows, optimizer, device)
        a2, a2_trace = native_step(native_cfg, model, shadows, optimizer, x, y, masks, epoch, step, device)
        # Comparing full exact tuples also covers dose, abs difference and the
        # native floating-point mean reduction on the short tail.
        for cfg in configs:
            restore(live, model, shadows, optimizer, device)
            result, trace, diag = proposed_step(cfg, model, shadows, optimizer, x, y, masks, epoch, step, device, action)
            label = f"{profile}/{cfg['arm']}/{cfg['signal']}/E{epoch}"
            compare(a2, result, a2_trace, trace, label)
            check(diag["action_slots"] == 0, "Closed endpoint used a historical slot")
            records.append(dict(arm=cfg["arm"], signal=cfg["signal"], endpoint="A2", epoch=epoch,
                                step=step, B=len(x), exact=True, diagnostic_vjps=diag["diagnostic_vjp_calls"]))
            del result, trace, diag
        del a2, a2_trace
        restore(live, model, shadows, optimizer, device)
        a5, a5_trace = native_step(a5_cfg, model, shadows, optimizer, x, y, masks, epoch, step, device)
        if profile == "ML_A00":
            check(a5_trace.get("incumbent") is True, "ML A5 native special path was not exercised")
        restore(live, model, shadows, optimizer, device)
        result, trace, diag = proposed_step(primary, model, shadows, optimizer, x, y, masks, epoch, step,
                                            device, ~action)
        compare(a5, result, a5_trace, trace, f"{profile}/all-on/E{epoch}")
        check(diag["action_slots"] == 2 * len(x) and not exact(trace["p"], trace["q"]),
              "All-on endpoint did not use a distinct teacher")
        records.append(dict(arm="P", signal="bce", endpoint="A5", epoch=epoch, step=step, B=len(x),
                            exact=True, ml_incumbent=a5_trace.get("incumbent", False)))
        del a5, a5_trace, result, trace, diag
        # Mixed row-level actions and independence of the diagnostic VJPs.
        if tail:
            pattern = torch.arange(len(x), device=device) % 4
            mixed = torch.stack((pattern >= 2, pattern % 2 == 1), dim=1)
            restore(live, model, shadows, optimizer, device)
            off, off_trace, _ = proposed_step(primary, model, shadows, optimizer, x, y, masks, epoch, step,
                                              device, mixed, diagnostic=False)
            restore(live, model, shadows, optimizer, device)
            on, on_trace, diag = proposed_step(primary, model, shadows, optimizer, x, y, masks, epoch, step,
                                              device, mixed, diagnostic=True)
            check(exact(off, on) and exact(off_trace, on_trace), "Geometry diagnostics altered a mixed-action update")
            check(all(n > 0 for n in diag["row_modes"]), "Mixed-action check lacks a row mode")
            records.append(dict(arm="P", endpoint="mixed_diagnostic_invariance", exact=True, epoch=epoch,
                                B=len(x), row_modes=diag["row_modes"]))
            del off, off_trace, on, on_trace, diag, mixed
        del x, y, masks, action
        monitor.sample()
    return dict(initial_hash=init, five_seed_preflight_locks=locks, warmup_native_exact=True,
                recovery_cases=records, device_resources=resources(device, monitor))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=p.PROFILES, required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, default=2022)
    args = parser.parse_args(argv)
    p.assert_running()
    lease = p.require_lease(args.profile)
    runtime = p.verify_environment(device=True)
    source_hash = p.canonical_hash(p.verify_sources())
    output = p.OUTPUT / f"parity_{args.profile}_{args.seed}_{source_hash}.json"
    check(not output.exists(), "Parity receipt already exists; preserve the original")
    started = time.perf_counter()
    device = cuda_device(args.profile)
    try:
        with ProcessMemory() as monitor:
            value = check_profile(args.profile, args.seed, device, monitor)
        record = dict(passed=True, profile=args.profile, seed=args.seed, source_hash=source_hash,
                      saved_weights=0, test_access_count=0, lease=lease, runtime=runtime,
                      elapsed_seconds=time.perf_counter()-started, **value)
        check(record["device_resources"]["process_gpu_resident_samples"] > 0, "No full-process residency samples")
        p.atomic_json(output, record)
        print(json.dumps(dict(passed=True, receipt=str(output)), allow_nan=False))
    except BaseException as exc:
        p.atomic_json(p.OUTPUT / f"parity_{args.profile}_{args.seed}_{source_hash}_FAILED_{time.time_ns()}.json",
                      dict(passed=False, profile=args.profile, seed=args.seed, source_hash=source_hash,
                           saved_weights=0, test_access_count=0, error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
