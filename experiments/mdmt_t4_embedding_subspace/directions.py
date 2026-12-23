"""Detached field-axis perturbations, with one actual-length scaling per row."""
from hashlib import sha256
from typing import NamedTuple

import torch

TINY = 1e-12


def unit(vector, threshold=TINY):
    norm = vector.norm(dim=-1, keepdim=True)
    valid = norm > threshold
    return torch.where(valid, vector / torch.where(valid, norm, 1.), 0.)


def aligned(h_unit, source_unit):
    inner = (h_unit * source_unit).sum(dim=-1, keepdim=True)
    return torch.where(inner < 0, -source_unit, source_unit)


def source_axis(h_unit, source, domains):
    """Current domain, two separately normalized task axes, equal task weights."""
    source_unit = unit(source)
    a = aligned(h_unit, source_unit[:, 0][domains])
    b = aligned(h_unit, source_unit[:, 1][domains])
    return unit(h_unit + .5 * (.5 * (a + b)))


def global_axis(h_unit, pooled):
    """A global axis receives no domain identity or individual source vector."""
    return unit(h_unit + .5 * aligned(h_unit, unit(pooled)))


def random_axis(config, epoch, step, h):
    key = f"T4|{config['dataset']}|{config['seed']}|{epoch}|{step}|random_basis"
    seed = int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "little", signed=False)
    generator = torch.Generator(device=h.device).manual_seed(seed)
    return unit(torch.randn(h.shape, dtype=h.dtype, device=h.device, generator=generator), threshold=0.)


def persistence(numerator, denominator):
    return torch.where(denominator > TINY, numerator / (denominator + TINY), 0.).clamp(0., 1.)


def backup_persistence(history):
    global_persistence = persistence(history.M.sum(dim=0).norm(dim=-1), history.A_global)
    displacement_persistence = persistence(history.H.norm(dim=-1), history.J)
    source_persistence = persistence(history.M.norm(dim=-1), history.A)
    weight = history.N / (history.N + 32.)
    return displacement_persistence, source_persistence, global_persistence, weight


def backup_gain(history, family, domains):
    if family == "BG":
        # This gain uses only pooled persistence and shared displacement.
        pooled = persistence(history.M.sum(dim=0).norm(dim=-1), history.A_global)
        displacement = persistence(history.H.norm(dim=-1), history.J)
        return (1. + displacement * pooled).expand(len(domains), -1)
    displacement, source, pooled, weight = backup_persistence(history)
    combined = weight[:, None] * source + (1. - weight[:, None]) * pooled
    combined = combined.reshape(3, 2, -1).mean(dim=1)
    return 1. + displacement * combined[domains]


class Geometry(NamedTuple):
    radius: torch.Tensor
    axis: torch.Tensor
    valid: torch.Tensor
    available: torch.Tensor
    history_ok: torch.Tensor
    field_nonzero: torch.Tensor
    degenerate: torch.Tensor
    gain_a: torch.Tensor
    gain_b: torch.Tensor
    ready: torch.Tensor
    warmup: torch.Tensor
    clamped: torch.Tensor
    zero: torch.Tensor
    row_fallback: torch.Tensor
    target_length: torch.Tensor
    length_mismatch: torch.Tensor
    native_length: torch.Tensor
    actual_length: torch.Tensor
    history_norm: torch.Tensor
    native_field_norm: torch.Tensor
    parallel: torch.Tensor
    orthogonal: torch.Tensor
    source_zero: torch.Tensor
    axis_zero: torch.Tensor
    cosine: torch.Tensor
    changed: torch.Tensor


@torch.no_grad()
def transform(config, epoch, step, r0, gradient, e, h, visits, mapped, domains, history,
              *, length=None, off=False):
    """Transform r0 with old history. This routine never writes history."""
    fields = r0.reshape(len(r0), -1, 16)
    h = h.reshape_as(fields)
    e = e.reshape_as(fields)
    lengths = r0.norm(dim=1)
    grad_norm = gradient.norm(dim=1)
    zero = ~gradient.ne(0).any(dim=1)
    clamped = (grad_norm > 0.) & (grad_norm < 1e-8)
    ready = history.ready()
    h_norm = h.norm(dim=-1)
    f_norm = fields.norm(dim=-1)
    history_ok = h_norm >= (1e-4 * e.norm(dim=-1)).clamp_min(1e-8)
    field_nonzero = f_norm > TINY
    available = ready & mapped & (visits >= 2) & history_ok & field_nonzero
    h_unit = unit(h, threshold=0.)
    arm = config["t4_arm"]
    family = arm.split("_")[0]
    gain = torch.ones_like(f_norm)
    source_zero = torch.zeros_like(f_norm)
    if family in ("R", "BR"):
        axis = random_axis(config, epoch, step, fields)
    elif family == "P":
        source = history.M / history.N.clamp_min(TINY)[:, None, None]
        source = source.reshape(3, 2, *fields.shape[1:])
        axis = source_axis(h_unit, source, domains)
        source_zero = (source.norm(dim=-1) <= TINY).sum(dim=1)[domains].to(f_norm.dtype)
    elif family == "G":
        pooled = history.M.sum(dim=0) / history.N.sum().clamp_min(TINY)
        axis = global_axis(h_unit, pooled)
        source_zero = (pooled.norm(dim=-1) <= TINY).to(f_norm.dtype).expand_as(f_norm)
    else:
        axis = h_unit

    if family.startswith("B"):
        gain = backup_gain(history, family, domains)
    elif family != "L":
        gain = torch.full_like(f_norm, 2.)

    gain_a = gain if arm.endswith("_PAR") and not off else torch.ones_like(gain)
    gain_b = gain if arm.endswith("_ORTH") and not off else torch.ones_like(gain)
    parallel = axis * (axis * fields).sum(dim=-1, keepdim=True)
    orthogonal = fields - parallel
    axis_zero = ~(axis.ne(0).any(dim=-1))
    degenerate = (parallel.norm(dim=-1) <= 1e-6 * f_norm) | (orthogonal.norm(dim=-1) <= 1e-6 * f_norm)
    valid = available & ~axis_zero & ~degenerate & (grad_norm >= 1e-8)[:, None] & ~zero[:, None]
    gain_a = torch.where(valid, gain_a, 1.)
    gain_b = torch.where(valid, gain_b, 1.)
    applied = (gain_a != 1.) | (gain_b != 1.)
    length_mismatch = torch.zeros_like(zero)
    if family == "L":
        if length is None or length.shape != lengths.shape or length.dtype != torch.float32:
            raise ValueError("L requires a FP32 external length for each row")
        length = length.detach()
        torch._assert_async((torch.isfinite(length) & (length >= 0)).all(), "Invalid T4 length source")
        matched = (length > 0.) & (lengths > 0.)
        length_mismatch = (length > 0.) & (lengths == 0.)
        target = torch.where(matched, length, 0.)
        denominator = torch.where(lengths > 0., lengths, 1.)
        radius = torch.where(matched[:, None], (r0 / denominator[:, None]) * length[:, None], 0.)
        row_fallback = ~matched
        valid = torch.zeros_like(valid)
    elif off:
        target = lengths
        radius = r0
        row_fallback = torch.ones_like(zero)
    else:
        target = lengths
        mixed = gain_a[..., None] * parallel + gain_b[..., None] * orthogonal
        mixed = torch.where(applied[..., None], mixed, fields).reshape_as(r0)
        mixed_norm = mixed.norm(dim=1)
        row_fallback = ~applied.any(dim=1) | (mixed_norm <= TINY)
        factor = lengths / torch.where(mixed_norm > TINY, mixed_norm, 1.)
        radius = torch.where(row_fallback[:, None], r0, mixed * factor[:, None])

    actual = radius.norm(dim=1)
    denominator0 = torch.where(lengths > 0., lengths, 1.)
    denominator1 = torch.where(actual > 0., actual, 1.)
    cosine = ((r0 / denominator0[:, None]) * (radius / denominator1[:, None])).sum(dim=1).clamp(-1., 1.)
    defined = (lengths > 0.) & (actual > 0.)
    cosine = torch.where(defined, cosine, torch.nan)
    changed = (radius - r0).norm(dim=1) > 1e-6 * lengths
    torch._assert_async(torch.isfinite(e).all() & torch.isfinite(h).all() & torch.isfinite(gradient).all()
                        & torch.isfinite(r0).all() & torch.isfinite(axis).all() & torch.isfinite(radius).all()
                        & torch.isfinite(gain_a).all() & torch.isfinite(gain_b).all()
                        & torch.isfinite(h_norm).all() & torch.isfinite(f_norm).all()
                        & torch.isfinite(lengths).all() & torch.isfinite(grad_norm).all()
                        & torch.isfinite(actual).all(), "Non-finite T4 geometry")
    torch._assert_async(((actual - target).abs() <= 4e-6 * target + 1e-12).all(), "T4 row length mismatch")
    if family != "L":
        torch._assert_async((~defined | row_fallback | (cosine >= 2 * (2 ** .5) / 3 - 1e-5)).all(),
                            "T4 local-direction cosine bound violated")
    return Geometry(radius, axis, valid, available, history_ok, field_nonzero, degenerate, gain_a, gain_b,
                    ready, ~ready, clamped, zero, row_fallback, length if family == "L" else target,
                    length_mismatch, lengths, actual, h_norm, f_norm, parallel, orthogonal, source_zero,
                    axis_zero, cosine, changed)
