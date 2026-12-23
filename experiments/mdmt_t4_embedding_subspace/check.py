"""Stage 2 numerical acceptance checks. Single-batch and short-prefix receipts only."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import random
import subprocess
import threading
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from .provenance import T, p, native, baseline, config, require_lease, atomic_json, stop_marker
from . import directions, history, models
from .diagnostics import Diagnostics

PROFILES = ("ML_A00", "KR_R5")
FAMILIES = ("P", "G", "R", "B", "BG", "BR")


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(f"{value.dtype}|{tuple(value.shape)}|".encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def value_digest(value):
    """Hash complete tensors, nested optimizer state and RNG state without disk copies."""
    if isinstance(value, torch.Tensor):
        return tensor_digest(value)
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(f"{value.dtype}|{value.shape}|".encode())
        digest.update(value.tobytes())
        return digest.hexdigest()
    if isinstance(value, dict):
        return p.digest([(str(key), value_digest(item)) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))])
    if isinstance(value, (tuple, list)):
        return p.digest([value_digest(item) for item in value])
    return p.digest(value)


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def rng_state(device):
    return dict(torch_cpu=torch.random.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                python=random.getstate(), numpy=np.random.get_state())


def restore_rng(state, device):
    torch.random.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def clone_history(state, cfg):
    cloned = copy.copy(state)
    for name, value in vars(state).items():
        if isinstance(value, torch.Tensor):
            setattr(cloned, name, value.clone())
    cloned.backup = cfg["t4_arm"].startswith("B") or (
        cfg["t4_arm"] == "L" and str(cfg.get("t4_source", "")).startswith("B"))
    return cloned


class Proof:
    def __init__(self):
        self.records = []

    def add(self, name, **details):
        self.records.append(dict(check=name, passed=True, **details))
        print(json.dumps(dict(check=name, passed=True), ensure_ascii=True), flush=True)


class ProcessMemory:
    """Sample the current leased process, including CUDA context and allocator cache."""
    def __init__(self, device):
        self.device = device
        self.enabled = device.type == "cuda"
        self.samples = []
        self.errors = []
        self.stop = threading.Event()
        self.thread = None

    def sample(self):
        if not self.enabled:
            return
        try:
            listing = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory,gpu_uuid", "--format=csv,noheader,nounits"],
                text=True, timeout=5)
            for line in listing.splitlines():
                fields = [part.strip() for part in line.split(",")]
                if len(fields) == 3 and fields[0] == str(os.getpid()):
                    self.samples.append((int(fields[1]), fields[2]))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.errors.append(str(exc))

    def _poll(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(.1)

    def __enter__(self):
        if self.enabled:
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self.stop.set()
            self.thread.join(timeout=6)

    def begin_case(self):
        if self.enabled:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        return len(self.samples)

    def end_case(self, start):
        if not self.enabled:
            return None
        torch.cuda.synchronize(self.device)
        self.sample()
        subset = self.samples[start:]
        require(subset, "No full-process NVIDIA memory observation for CUDA case")
        expected_uuid = "GPU-" + str(torch.cuda.get_device_properties(self.device).uuid).removeprefix("GPU-")
        require(all(uuid == expected_uuid for _, uuid in subset), "Parity process appeared on an unleased GPU")
        peak = max(mib for mib, _ in subset)
        require(peak <= 10240, "Parity process exceeded the study hard cap")
        return dict(process_peak_observed_mib=peak, process_sample_count=len(subset), gpu_uuid=expected_uuid,
                    allocator_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    allocator_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))

    def summary(self):
        return dict(process_peak_observed_mib=max((mib for mib, _ in self.samples), default=None),
                    process_sample_count=len(self.samples), sample_errors=self.errors)


def release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def close_tensor(actual, expected, *, rtol=1e-5, atol=1e-7, message):
    require(torch.allclose(actual, expected, rtol=rtol, atol=atol), message)


def source_check(device, proof):
    """Nontrivial coupled graph, absent domain, task flip, repeated input rows."""
    base = torch.arange(4 * 32, device=device, dtype=torch.float32).reshape(4, 32) / 128
    embedding = base[[0, 1, 0, 2]].clone().requires_grad_(True)
    logits = torch.stack((embedding[:, 0] + .6 * embedding[:, 1].mean(),
                          embedding[:, 16] - .4 * embedding[:, 17].mean()), dim=1)
    labels = torch.tensor([[1, 0], [0, 1], [0, 0], [1, 1]], dtype=torch.float32, device=device)
    masks = native.membership(torch.tensor([0, 0, 1, 1], device=device))
    grad_call = torch.autograd.grad
    observed = []

    def capture(*args, **kwargs):
        result = grad_call(*args, **kwargs)
        observed.append(result[0].detach().clone())
        return result

    with patch.object(torch.autograd, "grad", capture):
        X, support = history.source_vjp(logits, labels, embedding, masks, 32)
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    joint_loss = F.binary_cross_entropy_with_logits(logits, labels)
    joint, = grad_call(joint_loss, embedding, retain_graph=True)
    expected_grads, cell_losses = [], []
    for domain in range(3):
        for task in range(2):
            cell = (losses[:, task] * masks[domain]).sum() / (2 * len(labels))
            cell_losses.append(cell)
            grad, = grad_call(cell, embedding, retain_graph=True)
            expected_grads.append(grad.detach())
    joined = torch.stack(observed).sum(dim=0)
    require(len(observed) == 6, "Source observer did not use six ordered cell VJPs")
    expected = torch.stack(expected_grads)
    close_tensor(torch.stack(observed), expected, message="Individual cell VJPs differ")
    expected_X = -2 * len(labels) * expected.sum(dim=1).reshape(6, 2, 16)
    close_tensor(X, expected_X, message="Source numerator failed all-input-row aggregation")
    close_tensor(torch.stack(cell_losses).sum(), joint_loss, message="Cell losses do not sum to native BCE")
    norm = float(joint.norm())
    abs_error = float((joined - joint).abs().max())
    rel_error = float((joined - joint).norm()) / norm if norm else None
    require((rel_error <= 1e-5 if norm >= 1e-7 else abs_error <= 1e-7), "Cell VJP sum differs from joint BCE")
    require(support.tolist() == [2, 2, 2, 2, 0, 0] and not X[4:].any(), "Incorrect missing-cell support")
    require(observed[0][2:].abs().max() > 0, "Fixture lost cross-domain input coupling")
    swapped, swapped_support = history.source_vjp(logits.flip(1), labels.flip(1), embedding, masks, 32)
    close_tensor(swapped, X.reshape(3, 2, 2, 16).flip(1).reshape_as(X), message="Task exchange failed")
    require(torch.equal(swapped_support, support), "Task swap changed support")
    require(embedding.grad is None and not X.requires_grad and not X.grad_fn,
            "Source observation populated .grad or retained a graph")
    proof.add("source_vjp_sum_and_coupling", relative_l2_error=rel_error, max_abs_error=abs_error,
              support=support.tolist(), deliberately_repeated_rows=True, absent_domain=2, exchanged_tasks=True)


def balanced_batch(bundle, device):
    # Use small Train-only views for basic prefix checks; official batch shapes are used below on GPU.
    indexes = np.concatenate([np.flatnonzero(bundle.train_x[:, -1] == d)[:48] for d in range(3)])
    require(len(indexes) == 144, "Train-only balanced fixture lacks domain support")
    return (torch.as_tensor(bundle.train_x[indexes], device=device),
            torch.as_tensor(bundle.train_y[indexes], device=device))


def sparse_check(blank, x, cfg, proof):
    state = clone_history(blank, dict(cfg, t4_arm="P_PAR"))
    row = x[:1].clone()
    repeated = row.repeat(3, 1)
    repeated[:, -1] = torch.arange(3, device=x.device)
    repeated[:, state.columns[0]] = 0  # OOV in all three appearances.
    visit = state.lookup(repeated)
    require(not visit.mapped[:, 0].any() and visit.mapped[:, 1:].any(), "OOV or valid sparse mapping differs")
    require(not visit.counts.any(), "Initial sparse access counts are nonzero")
    state.commit(visit, step=1)
    old = state.lookup(repeated)
    require(torch.equal(old.counts, old.mapped.to(torch.uint8)), "Duplicate/cross-domain rows counted more than once")
    state.commit(old, step=2)
    two = state.lookup(repeated)
    require(torch.equal(two.counts, 2 * two.mapped.to(torch.uint8)), "Two-step sparse support did not saturate at two")
    state.commit(two, step=3)
    require(torch.equal(state.lookup(repeated).counts, two.counts), "Sparse visit count exceeds saturation")
    FIELDS = state.fields
    X = torch.ones((6, FIELDS, 16), dtype=torch.float32, device=x.device)
    N = torch.full((6,), 48., device=x.device)
    for j in range(4):
        require(not state.ready(), "All-cell history became ready before four samples")
        prior = state.digest()
        second = clone_history(state, dict(cfg, t4_arm="P_PAR"))
        state.commit(two, X, N, step=4 + j)
        second.commit(two, X, N, step=4 + j)
        require(state.digest() == second.digest() != prior, "Committed history could not be replayed")
    require(state.ready(), "Supported history failed common warmup gate")
    expected_N = (1 - history.BETA ** 4) * N
    close_tensor(state.N, expected_N, message="Support EMA mismatch")
    expected_M = (1 - history.BETA ** 4) * X
    close_tensor(state.M, expected_M, message="Source numerator EMA mismatch")
    before = state.M.clone()
    missing_N = N.clone()
    missing_N[0:2] = 0
    missing_X = X.clone()
    missing_X[0:2] = 0
    state.commit(two, missing_X, missing_N, step=8)
    close_tensor(state.M[:2], before[:2] * history.BETA, message="Zero-support proxy did not decay")
    require(state.last.tolist() == [4, 4, 5, 5, 5, 5], "Last nonempty sample clock differs")
    for j in range(10):
        state.commit(two, missing_X, missing_N, step=9 + j)
    require(not state.ready(), "Stale unsupported cell never shut off common warmup")
    proof.add("sparse_duplicate_cross_domain_oov_and_clocks", saturated_rows=int(two.mapped[0].sum()),
              oov_excluded=True, nonempty_gate=True, replayable_hash=state.digest(), sample_clock=state.clock)


def axis_check(cfg, device, proof):
    h = torch.zeros((3, 2, 16), device=device)
    h[..., 0] = 1
    source = torch.zeros((3, 2, 2, 16), device=device)
    source[0, 0, :, 0] = 1
    source[0, 0, :, 1] = 2
    source[0, 1, :, 0] = -1
    source[0, 1, :, 1] = -2
    source[1, :, :, 2] = 2
    source[2, :, :, 2] = -2  # exact global cancellation
    domains = torch.arange(3, device=device)
    u_source = directions.source_axis(h, source, domains)
    pooled = source.sum(dim=(0, 1))
    u_global = directions.global_axis(h, pooled)
    require(torch.equal(u_global, h), "Cancellation did not give pure displacement axis")
    require(torch.equal(u_global, directions.global_axis(h, source[[2, 0, 1]].sum(dim=(0, 1)))),
            "Global direction changed under source reassignment with fixed pooled information")
    require(not torch.equal(u_source, u_global), "Source fixture failed to produce distinct axes")
    flip = source.clone()
    flip[0, :, :, :] *= -1
    close_tensor(directions.source_axis(h, flip, domains)[0], u_source[0], message="Signed source axis invariance failed")
    close_tensor(directions.source_axis(h, source.flip(1), domains), u_source, message="Two-task average changed after task swap")
    # Explicit hemisphere convention including a zero dot product in domain 1.
    chosen = torch.nn.functional.normalize(source[domains], dim=-1)
    dots = (h[:, None] * chosen).sum(dim=-1, keepdim=True)
    oriented = chosen * torch.where(dots < 0, -1., 1.)
    expected = F.normalize(h + .5 * oriented.mean(dim=1), dim=-1)
    close_tensor(u_source, expected, message="P axis formula differs")
    old_rng = value_digest(rng_state(device))
    random_u = directions.random_axis(cfg, 5, 123, h)
    phrase = f"T4|{cfg['dataset']}|{cfg['seed']}|5|123|random_basis"
    seed = int.from_bytes(hashlib.sha256(phrase.encode()).digest()[:8], "little")
    generator = torch.Generator(device=device).manual_seed(seed)
    raw = torch.randn(h.shape, device=device, dtype=h.dtype, generator=generator)
    expected_random = raw / raw.norm(dim=-1, keepdim=True)
    close_tensor(random_u, expected_random, message="Random basis stream or shape differs")
    require(value_digest(rng_state(device)) == old_rng, "Random basis consumed ambient RNG")
    for axes in (u_source, u_global, random_u):
        close_tensor(axes.norm(dim=-1), torch.ones_like(axes[..., 0]), message="Nonunit geometric axis")
    proof.add("source_global_random_axes", rng_hash=old_rng, rank=1, task_swap=True, source_relabel=True,
              cancellation_to_history=True, private_seed=seed)


def verify_geometry(g, r0, gradient, proof_name):
    """Recompute length, row operator, projection and energy identities independently."""
    # Bound validation scratch tensors even while the actual full-batch graph is live.
    if len(r0) > 2048:
        pieces = []
        for start in range(0, len(r0), 2048):
            window = slice(start, start + 2048)
            sliced = type(g)(*(value[window] if value.ndim and value.shape[0] == len(r0) else value for value in g))
            pieces.append(verify_geometry(sliced, r0[window], gradient[window], proof_name))
        aggregate = {name: sum(piece[name] for piece in pieces) for name in (
            "rows", "valid_fields", "changed_rows", "fallback_rows", "zero_rows", "clamped_rows")}
        cosines = [piece["min_local_cosine"] for piece in pieces if piece["min_local_cosine"] is not None]
        aggregate.update(max_abs_length_error=max(piece["max_abs_length_error"] for piece in pieces),
                         min_local_cosine=min(cosines) if cosines else None)
        return aggregate
    actual = g.radius
    lengths = r0.norm(dim=1)
    require(not actual.requires_grad and actual.grad_fn is None and not g.axis.requires_grad,
            f"{proof_name}: direction retained a training graph")
    require(torch.isfinite(actual).all() and torch.isfinite(g.axis).all(), f"{proof_name}: nonfinite geometry")
    errors = (actual.norm(dim=1) - lengths).abs()
    require((errors <= 4e-6 * lengths + 1e-12).all(), f"{proof_name}: row actual-length mismatch")
    grad_norm = gradient.norm(dim=1)
    clamped = (grad_norm > 0) & (grad_norm < 1e-8)
    zero = ~gradient.ne(0).any(dim=1)
    require(torch.equal(g.clamped, clamped) and torch.equal(g.zero, zero), f"{proof_name}: clamp or zero support differs")
    require(tensor_digest(actual[zero | clamped]) == tensor_digest(r0[zero | clamped]),
            f"{proof_name}: zero or clamped rows are not bitwise native")
    require(tensor_digest(actual[g.row_fallback]) == tensor_digest(r0[g.row_fallback]),
            f"{proof_name}: fallback rows are not bitwise native")
    valid = g.valid
    fields = r0.reshape_as(g.axis)
    close_tensor(g.axis[valid].norm(dim=-1), torch.ones_like(g.gain_a[valid]), message=f"{proof_name}: unit axes")
    proj = (g.axis * fields).sum(dim=-1, keepdim=True) * g.axis
    residual = fields - proj
    close_tensor(g.parallel, proj, message=f"{proof_name}: parallel projection")
    close_tensor(g.orthogonal, residual, message=f"{proof_name}: orthogonal decomposition")
    projection_twice = (proj * g.axis).sum(dim=-1, keepdim=True) * g.axis
    close_tensor(projection_twice[valid], proj[valid], message=f"{proof_name}: projection idempotence")
    orth_dot = (proj * residual).sum(dim=-1).abs()
    field_energy = fields.square().sum(dim=-1)
    require((orth_dot[valid] <= 1e-5 * field_energy[valid] + 1e-18).all(),
            f"{proof_name}: projection and residual fail orthogonality")
    transformed = g.gain_a[..., None] * proj + g.gain_b[..., None] * residual
    applied = (g.gain_a != 1.) | (g.gain_b != 1.)
    unscaled = torch.where(applied[..., None], transformed, fields).reshape_as(r0)
    norm = unscaled.norm(dim=1)
    expected = unscaled * (lengths / torch.where(norm > 1e-12, norm, 1.))[:, None]
    expected = torch.where(g.row_fallback[:, None], r0, expected)
    close_tensor(actual, expected, message=f"{proof_name}: whole-row normalization operator")
    # Energy share is unchanged by the shared normalization, including mixed valid/invalid fields.
    if bool(applied.any()):
        r_fields = actual.reshape_as(g.axis)
        initial_parallel = proj.square().sum(dim=-1)
        initial_perp = residual.square().sum(dim=-1)
        expected_share = (g.gain_a.square() * initial_parallel) / (
            g.gain_a.square() * initial_parallel + g.gain_b.square() * initial_perp).clamp_min(1e-30)
        new_share = (r_fields * g.axis).sum(dim=-1).square() / r_fields.square().sum(dim=-1).clamp_min(1e-30)
        close_tensor(new_share[applied], expected_share[applied], rtol=1e-5, atol=1e-5,
                     message=f"{proof_name}: PAR/ORTH energy formula")
        invalid = ~applied & (field_energy > 0) & applied.any(dim=1)[:, None]
        expected_fields = expected.reshape_as(g.axis)
        close_tensor(r_fields[invalid], expected_fields[invalid], message=f"{proof_name}: invalid-field shared scaling")
    nonzero = lengths > 0
    cosine = F.cosine_similarity(actual[nonzero], r0[nonzero], dim=1, eps=1e-30)
    require((cosine >= 2 * 2 ** .5 / 3 - 1e-5).all(), f"{proof_name}: cosine lower bound")
    require(torch.isnan(g.cosine[~nonzero]).all(), f"{proof_name}: zero-row cosine must be undefined")
    return dict(rows=len(r0), valid_fields=int(valid.sum()), changed_rows=int(g.changed.sum()),
                fallback_rows=int(g.row_fallback.sum()), zero_rows=int(zero.sum()), clamped_rows=int(clamped.sum()),
                max_abs_length_error=float(errors.max()), min_local_cosine=float(cosine.min()) if len(cosine) else None)


def transform_fixture(blank, profile, seed, proof):
    device = blank.device
    cfg = config(profile, "B_PAR", seed)
    state = clone_history(blank, cfg)
    fields = blank.fields
    # Known support and persistence; all axes initially equal e_0 except random arms.
    state.clock = 4
    state.N.fill_(32.)
    state.nonempty.fill_(4)
    state.last.fill_(4)
    state.M[..., 0] = 2.
    state.A.fill_(4.)
    state.H[..., 0] = 3.
    state.J.fill_(4.)
    state.A_global.fill_(24.)
    require(state.ready(), "Synthetic history support fixture is not ready")
    rows = 9
    e = torch.zeros((rows, fields, 16), device=device)
    e[..., 0] = 1.
    h = .1 * e
    grad = torch.zeros_like(e)
    grad[..., 0] = 1e-5
    grad[..., 1] = 2e-5
    grad[1].zero_()  # exactly-zero row
    grad[2].mul_(1e-6)  # nonzero but below probe clamp
    grad[3, :, 1] = 0.  # parallel-only
    grad[4, :, 0] = 0.  # perpendicular-only
    grad[7, 0].zero_()  # an exact zero field in a nonzero row
    visits = torch.full((rows, fields), 2, dtype=torch.uint8, device=device)
    visits[5] = 1  # all fields sparse
    visits[6, 0] = 1  # one invalid field
    mapped = torch.ones_like(visits, dtype=torch.bool)
    mapped[6, 1] = False  # OOV/unmapped field
    h[8].mul_(1e-6)  # history too small
    domains = torch.arange(rows, device=device) % 3
    e, h, grad = [item.reshape(rows, -1) for item in (e, h, grad)]
    scale = e.norm(dim=1, keepdim=True).clamp_min(1e-6)
    r0 = (cfg["eps_rel"] * scale) * (grad / grad.norm(dim=1, keepdim=True).clamp_min(1e-8))
    require(0 < grad[2].norm() < 1e-8, "Clamp fixture does not actually clamp")
    before_rng = value_digest(rng_state(device))
    before = state.digest()
    for family in FAMILIES:
        for mode in ("PAR", "ORTH"):
            arm = f"{family}_{mode}"
            candidate_cfg = config(profile, arm, seed)
            g = directions.transform(candidate_cfg, 5, 101, r0, grad, e, h, visits, mapped, domains, state)
            metrics = verify_geometry(g, r0, grad, arm)
            require(metrics["changed_rows"] > 0, f"{arm}: synthetic nonzero history did not transform any row")
            require(g.row_fallback[[1, 2, 5, 8]].all(), f"{arm}: zero/clamp/sparse/history fallback failed")
            require(not g.valid[6, :2].any() and not g.valid[7, 0], f"{arm}: field-specific support failed")
            if family in ("P", "G", "B", "BG"):
                require(g.row_fallback[[3, 4]].all(), f"{arm}: pure parallel and orthogonal fallback failed")
            if family.startswith("B"):
                adjusted = g.gain_a if mode == "PAR" else g.gain_b
                # p_f=3/4 and p_c=p_*=1/2, independent of domain and shrinkage.
                close_tensor(adjusted[g.valid], torch.full_like(adjusted[g.valid], 1.375), message=f"{arm}: B gain")
            off = directions.transform(candidate_cfg, 5, 101, r0, grad, e, h, visits, mapped, domains, state, off=True)
            require(tensor_digest(off.radius) == tensor_digest(r0), f"{arm}: OFF modified source radius")
            cold = directions.transform(candidate_cfg, 5, 101, r0, grad, e, h, visits, mapped, domains, blank)
            require(tensor_digest(cold.radius) == tensor_digest(r0), f"{arm}: cold common gate modified source radius")
            proof.add(f"synthetic_geometry_{arm}", **metrics, off_exact=True, cold_exact=True)
    require(state.digest() == before, "Direction calculation mutated committed history")
    require(value_digest(rng_state(device)) == before_rng, "Direction calculation consumed ambient RNG")
    # Unequal support and cell persistence exercise shrinkage and the separate
    # norm of the pooled numerator. The global arm is invariant to relabeling.
    unequal = clone_history(state, cfg)
    unequal.N.copy_(torch.tensor([8., 16., 32., 48., 64., 96.], device=device))
    unequal.M[0, :, 1] = 1.
    unequal.M[1, :, 0] = -.5
    unequal.A.copy_(unequal.M.norm(dim=-1) * torch.tensor([2., 3., 4., 5., 6., 7.], device=device)[:, None])
    unequal.A_global.copy_(unequal.M.sum(dim=0).norm(dim=-1) * 3.)
    persistent = torch.full((fields,), .75, device=device)
    cell = (unequal.M.norm(dim=-1) / unequal.A).clamp(0., 1.)
    pooled = (unequal.M.sum(dim=0).norm(dim=-1) / unequal.A_global).clamp(0., 1.)
    omega = unequal.N / (unequal.N + 32.)
    combined = (omega[:, None] * cell + (1 - omega[:, None]) * pooled).reshape(3, 2, fields).mean(dim=1)
    expected_gain = 1 + persistent * combined[domains]
    for family in ("B", "BR"):
        close_tensor(directions.backup_gain(unequal, family, domains), expected_gain,
                     message=f"{family}: unequal cell persistence or support shrinkage")
    pooled_gain = (1 + persistent * pooled).expand(rows, -1)
    close_tensor(directions.backup_gain(unequal, "BG", domains), pooled_gain,
                 message="BG: pooled persistence differs")
    unequal.H.zero_()
    identity = directions.transform(cfg, 5, 101, r0, grad, e, h, visits, mapped, domains, unequal)
    require(tensor_digest(identity.radius) == tensor_digest(r0), "Zero displacement persistence not an exact identity")
    proof.add("backup_persistence_and_shrinkage", unequal_support=True, pooled_numerator_norm=True, zero_persistence_exact=True)
    length = r0.norm(dim=1) * 1.5
    length[0] = 0.  # externally prescribed zero
    length[1] = .5  # positive target with exact zero local direction
    l_cfg = config(profile, "L", seed, source="P_PAR")
    external = directions.transform(l_cfg, 5, 101, r0, grad, e, h, visits, mapped, domains, state, length=length)
    supported = (length > 0) & (r0.norm(dim=1) > 0)
    expected_length = torch.where(supported, length, 0.)
    require(((external.radius.norm(dim=1) - expected_length).abs() <= 4e-6 * expected_length + 1e-12).all(),
            "External length control changed prescribed length on shared support")
    require(external.length_mismatch.tolist() == [False, True] + [False] * (rows - 2), "External zero-direction gap mishandled")
    close_tensor(F.normalize(external.radius[supported]), F.normalize(r0[supported]), message="L changed local direction")
    proof.add("external_length_control", matched_rows=int(supported.sum()), missing_rows=int(external.length_mismatch.sum()),
              target_above_native=True, clamped_nonzero_row_matched=bool(supported[2]))
    if device.type == "cpu":
        nonfinite = r0.clone()
        nonfinite[0, 0] = float("nan")
        try:
            directions.transform(config(profile, "P_PAR", seed), 5, 101, nonfinite, grad, e, h, visits, mapped, domains, state)
        except (ValueError, RuntimeError, AssertionError):
            proof.add("nonfinite_geometry_rejected")
        else:
            raise AssertionError("Nonfinite geometry accepted")


def capture_native(model, shadows, cfg, x, y, masks, epoch, step):
    captured = {}
    target_fn, probe_fn, perturb_fn = native.clean_student_target, native.probe_direction, native.perturb

    def target(*args, **kwargs):
        result = target_fn(*args, **kwargs)
        captured["p"] = tensor_digest(result)
        return result

    def probe(*args, **kwargs):
        result = probe_fn(*args, **kwargs)
        captured["g"] = tensor_digest(result.gradient)
        return result

    def perturb(embedding, width, eps_rel, direction):
        perturbed, radius = perturb_fn(embedding, width, eps_rel, direction)
        require(embedding.requires_grad and perturbed.requires_grad, "Native representation graph lost")
        captured["embedding"] = tensor_digest(embedding)
        captured["perturbed"] = tensor_digest(perturbed)
        captured["r0"] = tensor_digest(radius)
        captured["r"] = tensor_digest(radius)
        protected = tensor_digest(embedding[:, width:])
        require(protected == tensor_digest(perturbed[:, width:]), "Native protected slice changed")
        captured["protected"] = protected
        return perturbed, radius

    with patch.object(native, "clean_student_target", target), patch.object(native, "probe_direction", probe), patch.object(native, "perturb", perturb):
        terms = native.loss_terms(model, shadows.teacher.model, cfg, x, y, masks, epoch, step)
    captured.update(supervised=tensor_digest(terms.supervised), consistency=tensor_digest(terms.consistency),
                    total=tensor_digest(terms.total), embedding_norm=tensor_digest(terms.embedding_norm),
                    lengths=tensor_digest(terms.dose.radius))
    require(set(captured) == {"p", "g", "embedding", "perturbed", "r0", "r", "protected", "supervised", "consistency", "total", "embedding_norm", "lengths"},
            "Native A2 parity instrument did not capture its complete path")
    return terms, captured


@contextmanager
def forced_probe_rows():
    """Controlled zero and clamp rows to exercise the complete native outer path."""
    original = native.probe_direction

    def fixture(*args, **kwargs):
        direction = original(*args, **kwargs)
        gradient = direction.gradient.clone()
        gradient[:2].zero_()
        gradient[1, 0] = 5e-9
        unit = gradient / gradient.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return direction._replace(gradient=gradient, unit=unit)

    with patch.object(native, "probe_direction", fixture):
        yield


def capture_candidate(model, shadows, cfg, x, y, masks, epoch, step, batch, state, diagnostics, off, pending_change):
    width = cfg["non_domain_width"]
    if pending_change:
        original = history.source_vjp

        def changed(*args, **kwargs):
            X, N = original(*args, **kwargs)
            return X + 7., N + 5.

        with patch.object(history, "source_vjp", changed):
            terms = models.prepare(model, shadows, cfg, x, y, masks, epoch, step, batch, state, diagnostics, off=off)
    else:
        terms = models.prepare(model, shadows, cfg, x, y, masks, epoch, step, batch, state, diagnostics, off=off)
    require(terms.embedding.requires_grad and terms.perturbed.requires_grad and terms.logits.requires_grad and terms.adv.requires_grad,
            "T4 train branch representation graph lost")
    for detached in (terms.p_target, terms.gradient, terms.r0, terms.radius, terms.pending_x, terms.pending_n):
        if detached is not None:
            require(not detached.requires_grad and detached.grad_fn is None, "Observer retained a graph")
    protected = tensor_digest(terms.embedding[:, width:])
    require(protected == tensor_digest(terms.perturbed[:, width:]), "T4 protected slice changed")
    captured = dict(p=tensor_digest(terms.p_target), g=tensor_digest(terms.gradient),
                    embedding=tensor_digest(terms.embedding), perturbed=tensor_digest(terms.perturbed),
                    r0=tensor_digest(terms.r0), r=tensor_digest(terms.radius), protected=protected,
                    supervised=tensor_digest(terms.supervised), consistency=tensor_digest(terms.consistency),
                    total=tensor_digest(terms.total), embedding_norm=tensor_digest(terms.embedding_norm),
                    lengths=tensor_digest(terms.lengths))
    return terms, captured


@contextmanager
def inspect_actual_source(receipt):
    """Check the real supervised graph on a small batch, retaining one VJP sum only."""
    original = history.source_vjp

    def checked(logits, labels, embedding, masks, width):
        grad_fn = torch.autograd.grad
        joined = torch.zeros_like(embedding)
        numerators = []

        def observe(*args, **kwargs):
            result = grad_fn(*args, **kwargs)
            derivative = result[0].detach()
            joined.add_(derivative)
            numerators.append((-2 * len(labels) * derivative[:, :width].sum(dim=0)).reshape(-1, 16))
            return result

        with patch.object(torch.autograd, "grad", observe):
            X, N = original(logits, labels, embedding, masks, width)
        joint, = grad_fn(F.binary_cross_entropy_with_logits(logits, labels), embedding, retain_graph=True)
        error = joined - joint.detach()
        norm = float(joint.norm())
        rel_error = float(error.norm()) / norm if norm else None
        max_abs_error = float(error.abs().max())
        require((rel_error <= 1e-5 if norm >= 1e-7 else max_abs_error <= 1e-7),
                "Real supervised source VJP sum differs from joint BCE")
        require(len(numerators) == 6, "Actual supervised graph did not observe six ordered cell VJPs")
        close_tensor(torch.stack(numerators), X, message="Actual source proxy differs from all-row cell numerator")
        cell_bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        source_losses = [(cell_bce[:, t] * masks[d]).sum() / (2 * len(labels)) for d in range(3) for t in range(2)]
        close_tensor(torch.stack(source_losses).sum(), F.binary_cross_entropy_with_logits(logits, labels),
                     message="Actual six-cell BCE does not sum to native BCE")
        receipt.update(real_vjp_relative_l2_error=rel_error, real_vjp_max_abs_error=max_abs_error, source_cells=6)
        return X, N

    with patch.object(history, "source_vjp", checked):
        yield


def model_state(model, optimizer, shadows, device):
    return dict(student=cpu_copy(model.state_dict()), fast=cpu_copy(shadows.fast.model.state_dict()),
                slow=cpu_copy(shadows.teacher.model.state_dict()), adam=cpu_copy(optimizer.state_dict()), rng=rng_state(device))


def restore_model(bundle, cfg, state, device):
    model = native.initialize(bundle, cfg, device)
    optimizer = baseline.make_optimizer(model, cfg)
    shadows = native.Shadows(model, cfg)
    model.load_state_dict(state["student"])
    shadows.fast.model.load_state_dict(state["fast"])
    shadows.teacher.model.load_state_dict(state["slow"])
    # On CPU load_state_dict can reuse same-device state tensors. Each branch
    # must start from an immutable RAM snapshot even when executed sequentially.
    optimizer.load_state_dict(cpu_copy(state["adam"]))
    restore_rng(state["rng"], device)
    return model, optimizer, shadows


def step_case(model, optimizer, shadows, cfg, x, y, epoch, step, batch,
              *, state=None, diagnostics=None, off=False, discard=False, pending_change=False, abort=False,
              inspect_outer=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    masks = native.membership(x[:, -1])
    device = x.device
    before = state.digest() if state is not None else None
    start_rng = value_digest(rng_state(device))
    if state is None:
        terms, prepared = capture_native(model, shadows, cfg, x, y, masks, epoch, step)
        geometry, pending = None, None
    else:
        actual_source_receipt = {}
        with inspect_actual_source(actual_source_receipt) if inspect_outer else nullcontext():
            terms, prepared = capture_candidate(model, shadows, cfg, x, y, masks, epoch, step, batch, state,
                                                diagnostics, off, pending_change)
        require(state.digest() == before, "Pending source observation mutated old history before optimizer/EMA update")
        expected_sample = state.sampled(batch)
        require((terms.pending_x is not None) == expected_sample and (terms.pending_n is not None) == expected_sample,
                "Unexpected source observation sampling cadence")
        pending = None if not expected_sample else dict(X=tensor_digest(terms.pending_x), N=tensor_digest(terms.pending_n))
        geometry = verify_geometry(terms.geometry, terms.r0, terms.gradient, f"actual_{cfg['t4_arm']}")
        if inspect_outer:
            require(actual_source_receipt, "Actual source VJP acceptance fixture was not sampled")
            geometry.update(actual_source_receipt)
            for loss in (terms.supervised, terms.consistency):
                derivative, = torch.autograd.grad(loss, terms.embedding, retain_graph=True)
                require(torch.isfinite(derivative).all() and derivative.ne(0).any(),
                        "A training branch no longer differentiates to the student representation")
        if expected_sample and not pending_change:
            require(torch.equal(terms.pending_n, masks.sum(dim=1).repeat_interleave(2).to(dtype=terms.pending_n.dtype)),
                    "Real-batch pending support differs from output-cell masks")
    require(all(param.grad is None for param in model.parameters()), "Prepare/probe/observer wrote parameter gradients")
    prepared["rng_before"] = start_rng
    prepared["rng_after_prepare"] = value_digest(rng_state(device))
    receipt = dict(prepared=prepared, geometry=geometry, pending=pending, history_before=before)
    if abort:
        require(state.digest() == before, "Failed/uncommitted step advanced history")
        receipt["history_after"] = state.digest()
        return receipt
    terms.total.backward()
    gradients = value_digest({name: parameter.grad for name, parameter in model.named_parameters()})
    optimizer.step()
    shadows.update()
    if state is not None and not discard:
        require(state.digest() == before, "History changed before explicit post-update commit")
        clock = state.clock
        terms.commit()
        require(state.clock == clock + int(state.sampled(batch)), "Commit did not advance sample clock exactly once")
        for value in vars(state).values():
            if isinstance(value, torch.Tensor):
                require(not value.requires_grad and value.grad_fn is None, "Committed history retained a gradient graph")
    elif state is not None:
        require(state.digest() == before, "Discarding observation altered history")
    receipt["updated"] = dict(gradients=gradients, student=baseline.state_digest(model.state_dict()),
                             fast=baseline.state_digest(shadows.fast.model.state_dict()),
                             slow=baseline.state_digest(shadows.teacher.model.state_dict()),
                             adam=value_digest(optimizer.state_dict()), rng=value_digest(rng_state(device)),
                             training_modes=value_digest([module.training for module in model.modules()]))
    receipt["history_after"] = state.digest() if state is not None else None
    return receipt


def compare_steps(native_receipt, candidate_receipt, *, active=False):
    left, right = native_receipt["prepared"], candidate_receipt["prepared"]
    identity = ("p", "g", "r0", "embedding", "protected", "supervised", "embedding_norm", "rng_before", "rng_after_prepare")
    differences = [name for name in identity if left[name] != right[name]]
    require(not differences, f"Native inputs or RNG changed: {differences}")
    if not active:
        differences = [name for name in left if left[name] != right[name]]
        require(not differences, f"OFF native loss/representation parity failed: {differences}")
        differences = [name for name in native_receipt["updated"] if native_receipt["updated"][name] != candidate_receipt["updated"][name]]
        require(not differences, f"OFF native update parity failed: {differences}")
    elif "updated" in candidate_receipt:
        require(native_receipt["updated"]["rng"] == candidate_receipt["updated"]["rng"],
                "Active direction changed the ambient post-update RNG")


def diag_proof(diagnostics, rows, sample):
    if diagnostics.device.type == "cuda":
        torch.cuda.synchronize(diagnostics.device)
    records = diagnostics.records()
    def detached(value):
        if isinstance(value, torch.Tensor):
            require(not value.requires_grad and value.grad_fn is None, "Diagnostics retained a gradient graph")
        elif isinstance(value, dict):
            for item in value.values():
                detached(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                detached(item)
    detached(vars(diagnostics))
    for bank in (diagnostics.dose, diagnostics.geometry, diagnostics.cells):
        detached(vars(bank))
    work = records["work"]
    require(work["updates"] == work["backward_calls"] == work["ema_fast_updates"] == work["ema_teacher_updates"] == 1,
            "Diagnostic update counts differ")
    require(work["rows"] == rows and work["source_vjps"] == (6 if sample else 0), "Diagnostic row/sample counts differ")
    require(records["dose"][0]["rows"] == rows and sum(row["rows"] for row in records["dose"][1:]) == rows,
            "Diagnostic rows not covered exactly once")
    # Require every record to serialize without discarding NaN, with undefined quantities represented as null.
    json.dumps(records, allow_nan=False)
    return dict(rows=rows, work=work, history_sample_count=len(records["sources"]["samples"]),
                geometry_rows=len(records["geometry"]), cells_rows=len(records["cells"]))


def prefix(bundle, blank, profile, seed, x, y, memory, proof):
    """Four real optimizer/EMA operations on a tiny diagnostic Train batch.

    Sample times are the first four E4 schedule points. This is a parity prefix
    from initialization, not a full epoch or a formal training trajectory.
    """
    cfg = config(profile, "B_PAR", seed)
    model = native.initialize(bundle, cfg, x.device)
    key = profile, cfg["arm_variant"], seed
    init_hash = baseline.state_digest(model.state_dict())
    require(init_hash == p.expected_init(key), "Initial state differs from frozen A2")
    optimizer = baseline.make_optimizer(model, cfg)
    shadows = native.Shadows(model, cfg)
    require(init_hash == baseline.state_digest(shadows.fast.model.state_dict()) == baseline.state_digest(shadows.teacher.model.state_dict()),
            "Initial shadows differ from student")
    initial = model_state(model, optimizer, shadows, x.device)
    state = clone_history(blank, cfg)
    started = memory.begin_case()
    candidate_steps = []
    for batch in history.SAMPLE_BATCHES[profile][:4]:
        require(not stop_marker(), "T4 stop marker is active")
        step = 3 * cfg["steps_per_epoch"] + batch
        require(not state.ready(), "Prefix became ready before fourth observed step")
        candidate_steps.append(step_case(model, optimizer, shadows, cfg, x, y, 4, step, batch, state=state, off=True))
    warm = model_state(model, optimizer, shadows, x.device)
    require(state.ready() and state.clock == 4, "Actual post-update history failed to become ready")
    with torch.no_grad():
        diff = float((native.embed(model, cfg["dataset"], x) - native.embed(shadows.fast.model, cfg["dataset"], x)).norm())
    require(diff > 0 and bool((state.visits >= 2).any()) and bool(state.H.ne(0).any()),
            "Actual prefix produced no student/Fast movement, usable rows or backup displacement")
    peak = memory.end_case(started)
    del model, optimizer, shadows
    release(x.device)
    model, optimizer, shadows = restore_model(bundle, cfg, initial, x.device)
    started = memory.begin_case()
    for batch, receipt in zip(history.SAMPLE_BATCHES[profile][:4], candidate_steps, strict=True):
        step = 3 * cfg["steps_per_epoch"] + batch
        expected = step_case(model, optimizer, shadows, cfg, x, y, 4, step, batch)
        compare_steps(expected, receipt)
        proof.add("short_prefix_native_off_parity", profile=profile, epoch=4, batch=batch, step=step,
                  rows=len(x), native=expected, candidate=receipt)
    peak_native = memory.end_case(started)
    del model, optimizer, shadows
    release(x.device)
    proof.add("actual_nonzero_history_prefix", profile=profile, init_hash=init_hash, rows_per_step=len(x),
              sample_clock=state.clock, history_digest=state.digest(), student_fast_embedding_difference=diff,
              candidate_memory=peak, native_memory=peak_native)
    return warm, state


def run_branch(bundle, cfg, model_snapshot, old_history, x, y, epoch, step, batch, memory,
               *, native_path=False, off=False, observe=False, discard=False, pending_change=False, abort=False,
               forced_probe=False, inspect_outer=False):
    require(not stop_marker(), "T4 stop marker is active")
    model, optimizer, shadows = restore_model(bundle, cfg, model_snapshot, x.device)
    state = None if native_path else clone_history(old_history, cfg)
    diagnostics = Diagnostics(cfg, x.device) if observe else None
    started = memory.begin_case()
    with forced_probe_rows() if forced_probe else nullcontext():
        receipt = step_case(model, optimizer, shadows, cfg, x, y, epoch, step, batch, state=state,
                            diagnostics=diagnostics, off=off, discard=discard, pending_change=pending_change, abort=abort,
                            inspect_outer=inspect_outer)
    receipt["memory"] = memory.end_case(started)
    if diagnostics is not None:
        require(not abort and not discard, "Observer proof expects a committed step")
        receipt["diagnostics"] = diag_proof(diagnostics, len(x), state.sampled(batch))
    del model, optimizer, shadows, diagnostics, state
    release(x.device)
    return receipt


def real_order_cases(bundle, cfg, device, prefix_x, prefix_y):
    epoch = 5
    steps = cfg["steps_per_epoch"]
    key = cfg["profile"], cfg["arm_variant"], cfg["seed"]
    if device.type == "cpu":
        # CPU executes numerics with small Train-only examples. CUDA probes the untouched registered full/tail sizes.
        short = torch.tensor([0, 1, 2, 48, 49, 50, 96, 97, 98], device=device)
        return (("cpu_small_sample", epoch, 1, 4 * steps + 1, prefix_x, prefix_y, None),
                ("cpu_small_tail", epoch, steps, 5 * steps, prefix_x[short], prefix_y[short], None))
    generator = p.order_generator(key)
    for number in range(1, epoch + 1):
        order = p.epoch_order(key, number, bundle, generator)
    require(len(order) == cfg["train_rows"], "Natural order coverage differs")
    windows = (order[:cfg["batch_size"]], order[(steps - 1) * cfg["batch_size"]:])
    require(len(windows[0]) == cfg["batch_size"] and len(windows[1]) == cfg["tail_rows"], "Actual full/tail batch shapes differ")
    cases = []
    for label, batch, window in zip(("registered_full_batch", "registered_short_tail"), (1, steps), windows, strict=True):
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        row_hash = value_digest(bundle.train_row_ids[window])
        cases.append((label, epoch, batch, 4 * steps + batch, x, y, row_hash))
    return cases


def run_profile(profile, seed, device, memory, proof):
    cfg = config(profile, "B_PAR", seed)
    bundle = p.load_inputs(cfg["dataset"])
    require(len(bundle.train_x) == len(bundle.train_y) == cfg["train_rows"] and not bundle.train_x.flags.writeable
            and not bundle.train_y.flags.writeable, "Unexpected mutable Train inputs")
    blank = history.History(cfg, device, bundle)
    x, y = balanced_batch(bundle, device)
    sparse_check(blank, x, cfg, proof)
    axis_check(cfg, device, proof)
    transform_fixture(blank, profile, seed, proof)
    warm, old_history = prefix(bundle, blank, profile, seed, x, y, memory, proof)
    sample_step = 4 * cfg["steps_per_epoch"] + 1
    anchor = config(profile, "P_PAR", seed)
    fixture_reference = run_branch(bundle, anchor, warm, old_history, x, y, 5, sample_step, 1, memory,
                                   native_path=True, forced_probe=True)
    fixture_off = run_branch(bundle, anchor, warm, old_history, x, y, 5, sample_step, 1, memory,
                             off=True, observe=True, forced_probe=True, inspect_outer=True)
    compare_steps(fixture_reference, fixture_off)
    require(fixture_off["geometry"]["zero_rows"] >= 1 and fixture_off["geometry"]["clamped_rows"] >= 1,
            "Forced zero/clamp end-to-end parity fixture lost its controlled rows")
    proof.add("controlled_zero_and_clamp_native_outer_parity", profile=profile, native=fixture_reference,
              candidate=fixture_off, both_outer_embedding_gradients=True)
    if device.type == "cuda":
        # Check a real nonzero-history state with a small batch as well as the
        # untouched full batch. Large-B native clamps may legitimately gate all
        # rows; genuine geometry activation is checked on the smaller batch.
        for family in FAMILIES:
            arm = f"{family}_PAR"
            small = run_branch(bundle, config(profile, arm, seed), warm, old_history, x, y, 5, sample_step, 1, memory,
                               observe=True)
            require(small["geometry"]["changed_rows"] > 0, f"{arm}: nonzero-history active CUDA fixture never transformed")
            proof.add("active_small_train_batch_cuda", profile=profile, arm=arm, receipt=small)
    for label, epoch, batch, step, batch_x, batch_y, row_hash in real_order_cases(bundle, cfg, device, x, y):
        sampled = old_history.sampled(batch)
        expected = run_branch(bundle, cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory, native_path=True)
        proof.add("native_a2_reference_step", profile=profile, batch_case=label, step=step, rows=len(batch_x),
                  row_hash=row_hash, sampled=sampled, receipt=expected)
        for family in FAMILIES:
            arm = f"{family}_PAR"
            candidate_cfg = config(profile, arm, seed)
            got = run_branch(bundle, candidate_cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory,
                             off=True, observe=True)
            compare_steps(expected, got)
            proof.add("native_a2_off_parity", profile=profile, arm=arm, batch_case=label, step=step,
                      rows=len(batch_x), row_hash=row_hash, sampled=sampled, receipt=got)
        # Explicit VJP-and-discard observer check, no state commit and no diagnostics.
        candidate_cfg = config(profile, "P_PAR", seed)
        got = run_branch(bundle, candidate_cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory,
                         off=True, discard=True)
        compare_steps(expected, got)
        require(got["history_before"] == got["history_after"], "VJP-and-discard advanced history")
        proof.add("vjp_discard_observer_parity", profile=profile, batch_case=label, sampled=sampled, receipt=got)
        # Active candidates retain the same local probe even when history transforms the final perturbation.
        active = {}
        for family in FAMILIES:
            arm = f"{family}_PAR"
            candidate_cfg = config(profile, arm, seed)
            got = run_branch(bundle, candidate_cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory,
                             observe=True)
            compare_steps(expected, got, active=True)
            if sampled and device.type == "cpu":
                require(got["geometry"]["valid_fields"] > 0 and got["geometry"]["changed_rows"] > 0,
                        f"{profile} {arm} small active Train batch did not use actual history")
            active[arm] = got
            proof.add("active_same_state_geometry", profile=profile, arm=arm, batch_case=label, step=step,
                      rows=len(batch_x), row_hash=row_hash, sampled=sampled, receipt=got)
        # Diagnostics can be disabled without changing any update or committed history.
        candidate_cfg = config(profile, "P_PAR", seed)
        no_diag = run_branch(bundle, candidate_cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory)
        reference = active["P_PAR"]
        require(no_diag["prepared"] == reference["prepared"] and no_diag["updated"] == reference["updated"]
                and no_diag["history_after"] == reference["history_after"], "Diagnostics changed active update or history")
        proof.add("active_diagnostics_observer_parity", profile=profile, batch_case=label, receipt=no_diag)
        if sampled:
            # Deliberately alter the current sampled VJP. Current perturbation must use only the prior state.
            altered = run_branch(bundle, candidate_cfg, warm, old_history, batch_x, batch_y, epoch, step, batch, memory,
                                 pending_change=True, abort=True)
            require(altered["pending"] != reference["pending"] and altered["prepared"] == reference["prepared"],
                    "Changing the current pending proxy altered this step's fixed-old-history perturbation")
            require(altered["history_before"] == altered["history_after"] == reference["history_before"],
                    "Uncommitted/aborted observation advanced history")
            proof.add("pending_change_and_abort_causality", profile=profile, batch_case=label, receipt=altered)
    del warm, old_history, blank, x, y
    release(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--seed", type=int, choices=(2022,), default=2022)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.cpu_only and args.profile is None:
        parser.error("CUDA checks require --profile")
    output_dir = T / "output"
    output = (args.output or output_dir / ("check_cpu.json" if args.cpu_only else f"check_{args.profile}.json")).resolve()
    if not output.is_relative_to(output_dir.resolve()) or output.suffix != ".json":
        parser.error("--output must be a JSON path within T/output")
    profiles = (args.profile,) if args.profile else PROFILES
    report = dict(study_id="mdmt_4track_20261221", track_id="T4", seed=args.seed, profiles=list(profiles),
                  cpu_only=args.cpu_only, status="FAIL", diagnostic_only=True, formal_trajectories=0,
                  test_access_count=0, raw_csv_access_count=0, saved_weights=0)
    proof = Proof()
    report["checks"] = proof.records
    memory = None
    try:
        from .provenance import runtime_identity, verify_sources, verify_device
        require(not stop_marker(), "T4 stop marker is active")
        if args.cpu_only:
            require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only acceptance needs CUDA_VISIBLE_DEVICES='' before startup")
            device = torch.device("cpu")
        else:
            lease = require_lease(args.profile)  # No CUDA initialization before strict broker credential verification.
            device = verify_device(lease)
            report["lease_id"] = lease["lease_id"]
            report["gpu_uuid"] = lease["gpu_uuid"]
        report["runtime"] = runtime_identity()
        report["source_hash"] = p.digest(verify_sources())
        report["check_sha256"] = p.sha_file(Path(__file__))
        torch.set_num_threads(1)
        with ProcessMemory(device) as memory:
            source_check(device, proof)
            for profile in profiles:
                require(not stop_marker(), "T4 stop marker is active")
                run_profile(profile, args.seed, device, memory, proof)
        report["status"] = "PASS"
    except Exception as exc:
        report.update(error=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc())
    finally:
        if memory is not None:
            report["memory"] = memory.summary()
        atomic_json(output, report)
    if report["status"] != "PASS":
        print(report.get("traceback", report.get("reason", "Parity failed")), flush=True)
        return 1
    print(json.dumps(dict(status=report["status"], output=str(output), checks=len(proof.records)), ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
