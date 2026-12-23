"""Independent-of-training-entry kernel checks for the approved T2 mechanism."""
import copy
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import random
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.va_hat_20261220 import models as native
from . import models
from .response import (ResponseState, ScaleHistory, batch_medians, choose, matched_weights,
                       outer_consistency, shuffle_teacher)


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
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


def config_for(family="P", variant="HIST", sign=1, alpha=.5):
    return dict(t2_family=family, t2_variant=variant, t2_sign=sign, t2_alpha=alpha,
                dataset="movielens", seed=2022)


def numerical_history(device):
    rows = torch.arange(65, device=device)
    domains = torch.where(rows < 32, 0, torch.where(rows < 63, 1, 2))
    masks = native.membership(domains)
    student = torch.stack((rows.float() + 1, 2 * rows.float() + 2), dim=1)
    teacher = torch.zeros_like(student)
    nonzero = torch.ones_like(rows, dtype=torch.bool)
    nonzero[-1] = False
    batch, supported = batch_medians(student, masks, nonzero)
    expected_support = torch.tensor([[True, True], [False, False], [False, False],
                                     [True, True]], device=device)
    assert exact(supported, expected_support), "32-element support boundary"
    assert exact(batch, torch.tensor([[16., 32.], [0., 0.], [0., 0.], [32., 64.]], device=device)), "lower median"
    history = ScaleHistory(device)
    cfg = config_for()
    first = choose(student, teacher, masks, nonzero, history, cfg, 4, 1)
    assert not bool(first.valid.any()), "Initial statistics must be unavailable"
    pending = history.propose(student, masks, nonzero)
    assert not bool(history.count.any()), "A proposal changed committed statistics"
    history.commit(pending)
    second = choose(student + 10, teacher, masks, nonzero, history, cfg, 4, 2)
    assert not bool(second.valid.any()), "One supported batch is insufficient"
    pending = history.propose(student + 10, masks, nonzero)
    assert exact(history.median, batch), "The current batch changed its own old scale"
    history.commit(pending)
    assert torch.allclose(history.median, batch + expected_support, atol=1e-6, rtol=0)
    third = choose(student, teacher, masks, nonzero, history, cfg, 4, 3)
    assert bool(third.local_ready[:32].all()) and not bool(third.local_ready[32:].any())
    assert bool(third.pooled_ready[32:].all()) and not bool(third.pooled_ready[:32].any())
    assert int(third.valid.sum()) == 128, "Zero-perturbation row must remain weight one"
    pooled = choose(student, teacher, masks, nonzero, history, config_for(variant="POOL"), 4, 3)
    assert not bool(pooled.local_ready.any()) and bool(pooled.pooled_ready.all())
    assert exact(pooled.scale, history.median[3].expand_as(student))
    # Even when the current batch has no representatives, history is untouched.
    tail_masks = native.membership(torch.tensor([1], device=device))
    proposal = history.propose(student[:1], tail_masks, nonzero[:1])
    assert exact(proposal, (history.count, history.median))
    zero_history = ScaleHistory(device)
    for _ in range(2):
        zero_history.commit(zero_history.propose(torch.zeros_like(student), masks, nonzero))
    floor, _, _ = zero_history.scales(domains, False)
    assert exact(floor, torch.full_like(student, 1e-6))

    state = ResponseState(cfg, device)
    state.begin_epoch()
    state.stage(state.history.propose(student, masks, nonzero), {})
    state.discard()
    assert not bool(state.history.count.any()) and state.pending is None
    state.commit()  # Warm-up/off or discarded failures cannot create stats.
    assert not bool(state.history.count.any())
    return dict(lower_medians=batch.tolist(), supported=supported.tolist(),
                second_commit=history.median.tolist(), counts=history.count.tolist(),
                valid_elements=int(third.valid.sum()), local_elements=int(third.local_ready.sum()),
                pooled_elements=int(third.pooled_ready.sum()), floor=float(floor.min()),
                failed_step_uncommitted=True, empty_singleton_tail_preserved=True)


def numerical_shuffle(device):
    domains = torch.tensor([0, 1, 0, 2, 1, 0, 1, 2], device=device)
    masks = native.membership(domains)
    eligible = torch.tensor([True, True, False, True, True, True, True, False], device=device)
    teacher = torch.arange(16, device=device, dtype=torch.float32).reshape(8, 2)
    cfg = config_for(variant="SHUFFLE")
    rng = rng_state(device)
    shuffled, moved, singleton, source = shuffle_teacher(teacher, masks, eligible, cfg, 5, 117)
    assert exact(rng, rng_state(device)), "Shuffle changed ambient RNG"
    expected = np.arange(8)
    for d in range(3):
        positions = np.flatnonzero((domains.cpu().numpy() == d) & eligible.cpu().numpy())
        if len(positions) >= 2:
            key = f"T2|shuffle|movielens|2022|5|117|{d}"
            key_int = int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "little")
            displacement = np.random.Generator(np.random.PCG64(key_int)).integers(1, len(positions))
            expected[positions] = np.roll(positions, displacement)
            assert not bool((source[positions] == torch.as_tensor(positions, device=device)).any())
        got = shuffled[torch.as_tensor(positions, device=device)].cpu().tolist()
        assert sorted(got) == sorted(teacher[positions].cpu().tolist()), "Two-column multiset"
    assert exact(source, torch.as_tensor(expected, device=device))
    assert exact(shuffled, teacher[source]) and int(moved.sum()) == 5 and int(singleton.sum()) == 1

    history = ScaleHistory(device)
    history.count.fill_(2)
    history.median.fill_(1.)
    student = torch.ones_like(teacher)
    teacher[2] = 0  # C must exclude an otherwise eligible zero-norm teacher row.
    c_choice = choose(student, teacher, masks, torch.ones_like(eligible), history,
                      config_for("C", "SHUFFLE"), 5, 117)
    assert not bool(c_choice.valid[2].any())
    assert exact(c_choice.teacher_used[2], teacher[2])
    for d in range(3):
        ok = c_choice.valid[:, 0] & masks[d]
        assert sorted(c_choice.teacher_used[ok].cpu().tolist()) == sorted(teacher[ok].cpu().tolist())
    return dict(source_rows=source.tolist(), expected_rows=expected.tolist(),
                shuffled_rows=int(moved.sum()), singleton_rows=int(singleton.sum()),
                c_support=int(c_choice.valid[:, 0].sum()), rng_equal=True)


def numerical_angles(device):
    student = torch.tensor([[1., 1.], [1., 1.], [1., -1.], [0., 0.], [1., 0.], [2., 2.]], device=device)
    teacher = torch.tensor([[3., 3.], [1., -1.], [-1., 1.], [1., 1.], [0., 0.], [2., 2.]], device=device)
    masks = native.membership(torch.tensor([0, 0, 1, 1, 2, 2], device=device))
    support = torch.ones(len(student), device=device, dtype=torch.bool)
    history = ScaleHistory(device)
    history.count.fill_(2)
    history.median.fill_(1.)
    c = choose(student, teacher, masks, support, history, config_for("C"), 4, 7)
    assert exact(c.valid[:, 0], torch.tensor([True, True, True, False, False, True], device=device))
    assert torch.allclose(c.score[:, 0], torch.tensor([0., .5, 1., 0., 0., 0.], device=device),
                          rtol=1e-6, atol=1e-7)
    assert exact(c.score[:, 0], c.score[:, 1])
    assert exact(c.observation, student.abs())
    current = choose(student, teacher, masks, support, history, config_for("C", "CURRENT"), 4, 7)
    altered = choose(student, -teacher + 27., masks, support, history, config_for("C", "CURRENT"), 4, 7)
    assert exact((current.score, current.valid, current.observation),
                 (altered.score, altered.valid, altered.observation))
    assert torch.allclose(current.score[:, 0], torch.tensor([0., 0., 1., 0., .5, 0.], device=device),
                          rtol=1e-6, atol=1e-7)
    assert bool(current.valid[4].all()), "C CURRENT ignores teacher norms"
    p = choose(student, teacher, masks, support, history, config_for(), 4, 7)
    assert exact(p.observation, (student - teacher).abs())
    assert exact(p.score, p.observation / (p.observation + 1.))
    return dict(c_scores=c.score.tolist(), c_valid=c.valid.tolist(),
                current_scores=current.score.tolist(), current_valid=current.valid.tolist(),
                p_scores=p.score.tolist())


def numerical_kl(device):
    target = torch.tensor([[.01, .97], [0., 1.], [.5, .5], [.3, .9]], device=device)
    a = torch.tensor([[3., -4.], [1000., -1000.], [.1, -.1], [2., 3.]],
                     device=device, requires_grad=True)
    q = torch.tensor([[0., 1.], [.2, .8], [.3, .7], [.4, .6]], device=device)
    valid = torch.ones_like(q, dtype=torch.bool)
    valid[0, 1] = False
    choice = SimpleNamespace(score=q, valid=valid)
    positive = matched_weights(a, target, choice, 1, .5)
    negative = matched_weights(a, target, choice, -1, .5)
    assert not positive.weight.requires_grad and not positive.entropy.requires_grad
    assert bool((positive.weight[~valid] == 1).all())
    assert bool((positive.weight >= .5).all()) and bool((positive.weight <= 1.5).all())
    assert torch.allclose(positive.weight + negative.weight, torch.full_like(q, 2.), atol=1e-7, rtol=0)
    grad = torch.autograd.grad(outer_consistency(a, target, positive), a)[0]
    expectation = positive.weight * (a.detach().sigmoid() - target) / target.numel()
    assert torch.allclose(grad, expectation, rtol=1e-5, atol=1e-8)
    expected_kl = F.binary_cross_entropy_with_logits(a.detach().double(), target.double(), reduction="none")
    expected_kl = expected_kl - positive.entropy
    assert torch.allclose(positive.kl, expected_kl.clamp_min(0), rtol=0, atol=0)
    unit = matched_weights(a, target, SimpleNamespace(score=torch.full_like(q, .625), valid=valid), 1, .5)
    empty = matched_weights(a, target, SimpleNamespace(score=q, valid=torch.zeros_like(valid)), 1, .5)
    force = matched_weights(a, target, choice, 1, .5, force_unit=True)
    zero = matched_weights(torch.zeros_like(a), torch.full_like(target, .5), choice, 1, .5)
    tiny = matched_weights(torch.full_like(a, 1e-7), torch.full_like(target, .5), choice, 1, .5)
    saturated = matched_weights(torch.tensor([[1000., -1000.]], device=device),
                                torch.tensor([[1., 0.]], device=device),
                                SimpleNamespace(score=q[:1], valid=valid[:1]), 1, .5)
    for name, match in (("constant", unit), ("empty", empty), ("force", force), ("tiny_kl", tiny),
                        ("zero_kl", zero), ("saturated_zero_kl", saturated)):
        assert bool(match.weight.eq(1).all()), name
    assert exact(outer_consistency(a, target, unit), F.binary_cross_entropy_with_logits(a, target))
    assert bool(zero.kl.eq(0).all()) and bool(saturated.kl.eq(0).all())
    failed_nonfinite = None
    if device.type == "cpu":
        # A deliberate device-side assert is unsuitable for a live CUDA lease.
        try:
            matched_weights(torch.full_like(a, float("nan")), target, choice, 1, .5)
        except RuntimeError:
            failed_nonfinite = True
        assert failed_nonfinite
    return dict(positive_weights=positive.weight.tolist(), negative_weights=negative.weight.tolist(),
                residual=float(positive.residual), tolerance=float(positive.tolerance),
                residual_negative=float(negative.residual), raw_kl=float(positive.kl.sum()),
                max_gradient_abs_error=float((grad - expectation).abs().max()),
                native_unit_fallbacks=["constant", "empty", "force", "tiny_kl", "zero_kl", "saturated_zero_kl"],
                nonfinite_rejected=failed_nonfinite)


def numerical_geometry(device):
    e = torch.ones((3, 4), device=device)
    g = torch.tensor([[0., 0.], [1e-9, 0.], [2e-8, 0.]], device=device)
    raw = e[:, :2].norm(dim=1)
    scale = raw[:, None].clamp_min(1e-6)
    direction = native.Direction(raw, scale, g / g.norm(dim=1, keepdim=True).clamp_min(1e-8), g)
    perturbed, r = native.perturb(e, 2, .1, direction)
    dose = native.dose_values(r, .1, direction)
    assert exact(perturbed[:, 2:], e[:, 2:])
    assert torch.allclose(dose.relative_radius, torch.tensor([0., .1, 1.], device=device), rtol=1e-6, atol=1e-8)
    assert exact(dose.zero, torch.tensor([True, False, False], device=device))
    assert exact(dose.clamped, torch.tensor([False, True, False], device=device))
    return dict(actual_radius=dose.radius.tolist(), relative_radius=dose.relative_radius.tolist(),
                raw_grad_norm=dose.raw_grad_norm.tolist(), protected_exact=True)


def numerical_commit(device):
    cfg = config_for()
    state = ResponseState(cfg, device)
    state.begin_epoch()
    student = torch.arange(1, 65, dtype=torch.float32, device=device).reshape(32, 2) / 100
    teacher = student * .5
    domains = torch.zeros(len(student), dtype=torch.long, device=device)
    masks = native.membership(domains)
    nonzero = torch.ones_like(domains, dtype=torch.bool)
    target = torch.full_like(student, .5)
    adv = student.clone()
    norm = torch.ones_like(domains, dtype=torch.float32)
    dose = native.Dose(norm, norm, norm, ~nonzero, ~nonzero)
    for step in range(3):
        choice = choose(student, teacher, masks, nonzero, state.history, cfg, 4, step + 1)
        match = matched_weights(adv, target, choice, 1, .5)
        state.stage(state.history.propose(choice.observation, masks, nonzero), dict(
            student=student, teacher=teacher, choice=choice, match=match,
            p=target, adv=adv, supervised=F.binary_cross_entropy_with_logits(adv, target, reduction="none"),
            y=target, masks=masks, nonzero=nonzero, dose=dose, nominal=norm))
        if step < 2:
            assert not bool(choice.valid.any())
            assert bool(match.weight.eq(1).all())
        else:
            assert bool(choice.valid.all()) and bool(match.weight.ne(1).any())
        assert int(state.history.count[0, 0]) == step
        state.commit()
    audit = state.end_epoch()
    assert audit["active_steps"] == 3 and audit["unit_steps"] == 2
    assert audit["cells"][0]["n"] == 192 and audit["cells"][1]["n"] == 96
    assert audit["cells"][3]["n"] == 0 and audit["cells"][3]["metrics"]["w"]["p50"] is None
    assert audit["cells"][0]["counts"]["score_valid"] == 64
    assert audit["cells"][0]["metrics"]["w"]["n"] == 192
    assert audit["max_kl_residual_over_tolerance"] <= 1
    before = state.history.count.clone()
    state.begin_epoch()
    assert exact(before, state.history.count), "Epoch boundary reset committed history"
    assert state.end_epoch()["active_steps"] == 0
    return dict(active_steps=audit["active_steps"], valid_elements=audit["cells"][0]["counts"]["score_valid"],
                counts=before.tolist(), empty_cells=[row["n"] == 0 for row in audit["cells"]],
                max_kl_ratio=audit["max_kl_residual_over_tolerance"], committed_only=True)


def _numerical_suite(device):
    return dict(passed=True, history=numerical_history(device), shuffle=numerical_shuffle(device),
                angle=numerical_angles(device), kl=numerical_kl(device),
                geometry=numerical_geometry(device), commit=numerical_commit(device))


def check_numerics(device):
    """CPU-only public numerical checks. CUDA suite is reached through run()."""
    device = torch.device(device)
    if device.type != "cpu":
        raise ValueError("Use the broker-guarded run(profile, device) for CUDA checks")
    return _numerical_suite(device)


@contextmanager
def native_trace(config, capture):
    """Observe actual native probe arguments/returns, without rerunning a probe."""
    original_random = native.random_probe
    original_direction = native.probe_direction
    original_perturb = native.perturb
    original_bce = F.binary_cross_entropy_with_logits

    def random_probe(config, embedding, epoch, step):
        raw, scale, unit = original_random(config, embedding, epoch, step)
        capture["delta0"] = config["xi"] * scale * unit
        return raw, scale, unit

    def probe_direction(model, teacher, config, embedding, masks, p_target, q_target, epoch, step):
        capture.update(p=p_target, embedding=embedding.detach())
        direction = original_direction(model, teacher, config, embedding, masks, p_target, q_target, epoch, step)
        capture["g"] = direction.gradient
        return direction

    def perturb(embedding, width, eps_rel, direction):
        perturbed, radius = original_perturb(embedding, width, eps_rel, direction)
        capture.update(perturbed=perturbed.detach(), r=radius)
        return perturbed, radius

    def bce(logits, target, *args, **kwargs):
        capture["last_bce_logits"] = logits.detach()
        return original_bce(logits, target, *args, **kwargs)

    with ExitStack() as stack:
        for name, wrapper in (("random_probe", random_probe), ("probe_direction", probe_direction),
                              ("perturb", perturb)):
            stack.enter_context(patch.object(native, name, wrapper))
        stack.enter_context(patch.object(F, "binary_cross_entropy_with_logits", bce))
        yield


def snapshot(student, optimizer, shadows, terms, device, trace, audit):
    return dict(
        state=student.state_dict(), gradients={name: param.grad for name, param in student.named_parameters()},
        adam=optimizer.state_dict(), fast=shadows.fast.model.state_dict(),
        teacher=shadows.teacher.model.state_dict(), rng=rng_state(device), trace=trace,
        supervised=terms.supervised.detach(), consistency=terms.consistency.detach(),
        total=terms.total.detach(), dose=terms.dose, audit=audit,
    )


def copy_clone(base, optimizer, shadows, config):
    student = copy.deepcopy(base)
    adam = native.baseline.make_optimizer(student, config)
    adam.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    ema = native.Shadows(student, config)
    ema.fast.model.load_state_dict(shadows.fast.model.state_dict())
    ema.teacher.model.load_state_dict(shadows.teacher.model.state_dict())
    return student, adam, ema


def one_step(base, optimizer, shadows, config, x, y, masks, rng, device, *, reference=False, altered=False):
    student, adam, ema = copy_clone(base, optimizer, shadows, config)
    teacher = ema.teacher.model
    if altered:
        with torch.no_grad():
            for param in teacher.parameters():
                param.mul_(1.2).add_(.01)
    teacher_before = tuple(param.detach().clone() for param in teacher.parameters())
    teacher_buffers_before = tuple(buffer.detach().clone() for buffer in teacher.buffers())
    fast_before = tuple(param.detach().clone() for param in ema.fast.model.parameters())
    restore_rng(rng, device)
    adam.zero_grad(set_to_none=True)
    capture = {}
    state = ResponseState(config, device)
    state.trace = {}
    state.begin_epoch()
    state.history.count.fill_(2)
    state.history.median.copy_(torch.tensor([[.01, .015], [.02, .03], [.05, .02], [.02, .02]], device=device))
    count_before = state.history.count.clone()
    median_before = state.history.median.clone()
    step = 3 * config["steps_per_epoch"] + 1
    with native_trace(config, capture):
        if reference:
            terms = native.loss_terms(student, teacher, config, x, y, masks, 4, step)
        else:
            terms = models.loss_terms(student, teacher, config, x, y, masks, 4, step, state)
    capture.update(state.trace)
    if "adv" not in capture:
        capture["adv"] = capture["last_bce_logits"]
    capture.pop("last_bce_logits")
    assert exact(count_before, state.history.count) and exact(median_before, state.history.median)
    assert exact(teacher_before, tuple(teacher.parameters()))
    assert exact(teacher_buffers_before, tuple(teacher.buffers()))
    assert not any(param.grad is not None for param in teacher.parameters())
    for key in ("p", "delta0", "g", "r", "adv", "perturbed", "embedding", "delta_s", "delta_h", "w", "q"):
        if key in capture:
            assert not capture[key].requires_grad and capture[key].grad_fn is None, key
    protected = config["non_domain_width"]
    assert exact(capture["perturbed"][:, protected:], capture["embedding"][:, protected:])
    if "delta_h" in capture:
        before_measure_rng = rng_state(device)
        with torch.no_grad():
            dh = native.forward_from_embedding(teacher, config["dataset"], capture["perturbed"], masks)
            dh -= native.forward_from_embedding(teacher, config["dataset"], capture["embedding"], masks)
        assert exact(dh, capture["delta_h"]), "Response must read pre-update teacher on student coordinates"
        assert exact(before_measure_rng, rng_state(device))
    terms.total.backward()
    adam.step()
    ema.update()
    state.commit()
    # Verify the exact post-success shadow update rule and copied buffers.
    with torch.no_grad():
        source = tuple(student.parameters())
        for before, shadow, rho in ((teacher_before, teacher, config["rho_teacher"]),
                                    (fast_before, ema.fast.model, config["rho_fast"])):
            torch._foreach_mul_(before, rho)
            torch._foreach_add_(before, source, alpha=1 - rho)
            assert exact(before, tuple(shadow.parameters())), "Post-update EMA parameter mismatch"
            assert exact(tuple(student.buffers()), tuple(shadow.buffers())), "Post-update EMA buffer mismatch"
    assert not any(param.grad is not None for param in teacher.parameters())
    audit = state.end_epoch()
    if not reference and config.get("t2_alpha", 0) != 0:
        assert audit["active_steps"] == 1
        assert int(state.history.count[3, 0]) == 3, "Successful update must commit exactly once"
    else:
        assert audit["active_steps"] == 0
        assert exact(count_before, state.history.count)
    return snapshot(student, adam, ema, terms, device, capture, audit)


def compare_steps(expected, observed, *, unit):
    geometry = {key: exact(expected["trace"][key], observed["trace"][key])
                for key in ("p", "delta0", "g", "r", "embedding", "perturbed", "adv")}
    compare_keys = ("supervised", "dose", "rng")
    if unit:
        compare_keys += ("consistency", "total", "gradients", "state", "adam", "fast", "teacher")
    parity = {key: exact(expected[key], observed[key]) for key in compare_keys}
    assert all(geometry.values()) and all(parity.values()), dict(geometry=geometry, parity=parity)
    return dict(geometry=geometry, exact=parity, post_update_ema_exact=True,
                gradient_detached=True, teacher_grad_absent=True)


def measurement_check(model, teacher, config, x, masks, device):
    dataset = config["dataset"]
    # Intentionally mixed modes check individual restoration, including Dropout.
    model.train()
    teacher.eval()
    child = next((m for m in model.modules() if isinstance(m, torch.nn.Dropout)), None)
    if child is not None:
        child.eval()
    modes_before = [m.training for net in (model, teacher) for m in net.modules()]
    states_before = [copy.deepcopy(net.state_dict()) for net in (model, teacher)]
    rng = rng_state(device)
    with torch.no_grad():
        embedding = native.embed(model, dataset, x).detach()
        clean = models.student_clean_logits(model, dataset, embedding, masks)
        zero_s, zero_h = models.measure_response(model, teacher, dataset, embedding, embedding, masks, clean)
        perturbed = embedding.clone()
        perturbed[:, :config["non_domain_width"]] += .001
        before_s, before_h = models.measure_response(model, teacher, dataset, embedding, perturbed, masks, clean)
    assert modes_before == [m.training for net in (model, teacher) for m in net.modules()]
    assert exact(states_before, [net.state_dict() for net in (model, teacher)])
    assert exact(rng, rng_state(device)), "Eval measurements changed RNG streams"
    raw_s, raw_h = float(zero_s.abs().max()), float(zero_h.abs().max())
    assert raw_s <= 1e-6 and raw_h <= 1e-6
    changed_teacher = copy.deepcopy(teacher)
    with torch.no_grad():
        for param in changed_teacher.embedding.parameters():
            param.add_(9.)
        after_s, after_h = models.measure_response(
            model, changed_teacher, dataset, embedding, perturbed, masks, clean)
    assert exact(before_s, after_s) and exact(before_h, after_h), "Teacher looked up its own embedding"
    assert not any(param.grad is not None for param in teacher.parameters())
    def fail_forward(*args, **kwargs):
        raise RuntimeError("Synthetic measurement exception")

    for measure in (
        lambda: models.student_clean_logits(model, dataset, embedding, masks),
        lambda: models.measure_response(model, teacher, dataset, embedding, perturbed, masks, clean),
    ):
        with patch.object(native, "forward_from_embedding", fail_forward):
            try:
                measure()
            except RuntimeError as exc:
                assert str(exc) == "Synthetic measurement exception"
            else:
                raise AssertionError("Measurement exception not propagated")
        assert modes_before == [m.training for net in (model, teacher) for m in net.modules()]
        assert exact(states_before, [net.state_dict() for net in (model, teacher)])
        assert exact(rng, rng_state(device))
    model.train()
    return dict(raw_max_r0_student=raw_s, raw_max_r0_teacher=raw_h,
                modes_equal=True, model_and_buffer_states_equal=True,
                rng_equal=True, exception_restoration=True, teacher_embedding_invariance_exact=True,
                teacher_noninitial=True)


def run(profile, device):
    """Cloned-step A2 equivalence on a small, fixed Train sample; runner-only."""
    device = torch.device(device)
    if device.type == "cuda":
        from .provenance import guard_lease
        guard_lease(profile)
    result = dict(passed=False, profile=profile, device=str(device))
    try:
        result["numerics"] = _numerical_suite(device)
        key = profile, "A2_LAM_UP" if profile == "ML_A00" else "A2_BASE", 2022
        config = native.p.config(key)
        bundle = native.p.load_inputs(config["dataset"])
        selected = np.concatenate([np.flatnonzero(bundle.train_x[:, -1] == d)[:48] for d in range(3)])
        x = torch.as_tensor(bundle.train_x[selected].copy(), device=device)
        y = torch.as_tensor(bundle.train_y[selected].copy(), device=device)
        masks = native.membership(x[:, -1])
        model = native.initialize(bundle, config, device)
        optimizer = native.baseline.make_optimizer(model, config)
        shadows = native.Shadows(model, config)
        initial_teacher = copy.deepcopy(shadows.teacher.model.state_dict())
        model.train()
        # One native warm-up clone step makes both Adam and teacher noninitial.
        optimizer.zero_grad(set_to_none=True)
        warmup = native.loss_terms(model, shadows.teacher.model, config, x, y, masks, 3, 1)
        warmup.total.backward()
        optimizer.step()
        shadows.update()
        optimizer.zero_grad(set_to_none=True)
        assert not exact(initial_teacher, shadows.teacher.model.state_dict())
        assert not exact(model.state_dict(), shadows.teacher.model.state_dict())
        del initial_teacher, warmup
        result["measurement"] = measurement_check(model, shadows.teacher.model, config, x, masks, device)
        result["raw_max_r0_student"] = result["measurement"]["raw_max_r0_student"]
        result["raw_max_r0_teacher"] = result["measurement"]["raw_max_r0_teacher"]
        rng = rng_state(device)
        reference_cfg = dict(config, **config_for())
        reference_cfg["dataset"] = config["dataset"]
        reference = one_step(model, optimizer, shadows, reference_cfg, x, y, masks, rng, device, reference=True)
        variants = {}
        for family in ("P", "C"):
            for variant in ("HIST", "CURRENT", "SHUFFLE", "POOL"):
                cfg = dict(config, t2_family=family, t2_variant=variant, t2_sign=1, t2_alpha=.5)
                name = f"{family}_{variant}"
                checks = variants[name] = {}
                off = one_step(model, optimizer, shadows, dict(cfg, t2_alpha=0.),
                               x, y, masks, rng, device)
                checks["alpha_zero"] = compare_steps(reference, off, unit=True)
                del off
                forced = one_step(model, optimizer, shadows, dict(cfg, t2_force_unit=True),
                                  x, y, masks, rng, device)
                checks["diagnostic_unit"] = compare_steps(reference, forced, unit=True)
                assert checks["diagnostic_unit"]["exact"]["state"] and forced["audit"]["unit_steps"] == 1
                del forced
                active = one_step(model, optimizer, shadows, cfg, x, y, masks, rng, device)
                checks["active"] = compare_steps(reference, active, unit=False)
                cell = active["audit"]["cells"][0]
                checks["active"].update(nonunit=int(cell["counts"]["weight_nonunit"]),
                                        valid=int(cell["counts"]["score_valid"]),
                                        max_kl_residual=active["audit"]["max_kl_residual"],
                                        max_kl_residual_over_tolerance=active["audit"]["max_kl_residual_over_tolerance"],
                                        weight_min=cell["metrics"]["w"]["min"], weight_max=cell["metrics"]["w"]["max"])
                assert checks["active"]["max_kl_residual_over_tolerance"] <= 1
                if variant == "CURRENT":
                    altered = one_step(model, optimizer, shadows, cfg, x, y, masks, rng, device, altered=True)
                    fields = ("state", "gradients", "adam", "fast", "rng", "total")
                    equality = {key: exact(active[key], altered[key]) for key in fields}
                    equality["score"] = exact(active["trace"]["q"], altered["trace"]["q"])
                    equality["weight"] = exact(active["trace"]["w"], altered["trace"]["w"])
                    assert all(equality.values()), equality
                    assert not exact(active["trace"]["delta_h"], altered["trace"]["delta_h"])
                    checks["teacher_independence"] = equality
                    del altered
                del active
        result["variants"] = variants
        result["exact_a2_recovery"] = True
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    return result
