"""Training-graph observations and same-state native Adam counterfactuals."""
import copy
import time
from collections import Counter
from itertools import combinations

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from experiments.conditional_information_momentum_20261102_v3.optimizers import shared_name
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.protocol import state_digest, update_ema
from experiments.three_directions_20261128.a_step import forward_logits

from .controls import build_history_term
from .pairs import keyed_rng, ordered_ids_hash
from .projection import digest

ANCHORS = (1, 5, 10, 20, 35, 50)


def parameter_registry(model, features):
    domain_name = f"embedding.embed_dict.{features.columns.index('domain_indicator')}.weight"
    records, counts = [], Counter()
    for name, p in model.named_parameters():
        root, *tail = name.split(".")
        if name == domain_name:
            if tuple(p.shape) != (3, 16):
                raise ValueError("Fixed1 domain embedding shape changed")
            parts = [(f"D{d}", 16) for d in range(3)]
        elif shared_name(name):
            parts = [("EXPERT" if root == "expert" else "STAR_SKIP", p.numel())]
        elif root == "embedding":
            parts = [("EMBED", p.numel())]
        elif root in ("slot_weight", "slot_bias", "domain_expert"):
            parts = [("D" + tail[0], p.numel())]
        elif root == "task_expert":
            parts = [("T" + tail[0], p.numel())]
        elif root in ("gate", "tower"):
            i = int(tail[0])
            parts = [(f"DT{i % 3}{i // 3}", p.numel())]
        else:
            parts = [("OTHER", p.numel())]
        offset = 0
        for group, numel in parts:
            records.append(dict(name=name, shape=list(p.shape), dtype=str(p.dtype), group=group,
                                start=offset, stop=offset + numel))
            counts[group] += numel
            offset += numel
    if hasattr(model, "perturb_slices") and ("OTHER" in counts or domain_name not in {r["name"] for r in records}):
        raise ValueError("Incomplete fixed1 parameter coordinate registry")
    return dict(records=records, counts=dict(counts), group_hash=digest(records))


def parameter_masks(model, features, scope):
    records = parameter_registry(model, features)["records"]
    allowed = set(scope)
    if "ALL_DT" in allowed:
        allowed.update(r["group"] for r in records if r["group"].startswith("DT"))
    ranges = {}
    for record in records:
        if record["group"] in allowed:
            ranges.setdefault(record["name"], []).append(slice(record["start"], record["stop"]))
    return tuple(ranges.get(name, []) for name, p in model.named_parameters() if p.requires_grad)


def mask_value(value, region):
    if value is None or not region:
        return None
    if len(region) == 1 and region[0] == slice(0, value.numel()):
        return value
    out = torch.zeros_like(value, memory_format=torch.contiguous_format)
    for part in region:
        out.view(-1)[part] = value.reshape(-1)[part]
    return out


@torch.no_grad()
def add_masked_gradients(params, gradients, mask, strength):
    for p, g, region in zip(params, gradients, mask, strict=True):
        addition = mask_value(g, region)
        if addition is not None:
            if p.grad is None:
                p.grad = strength * addition
            else:
                p.grad.add_(addition, alpha=strength)


def gradients(loss, params):
    return (torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            if loss.requires_grad else (None,) * len(params))


def _apply_mask(values, mask):
    return tuple(mask_value(g, part) for g, part in zip(values, mask, strict=True)) if mask else values


def _linear(a, b, scale=1.):
    return tuple((None if y is None else scale * y) if x is None else
                 (x if y is None else x + scale * y) for x, y in zip(a, b, strict=True))


def _scale(values, scale):
    return tuple(g * scale if g is not None else None for g in values)


def _norm(values):
    norms = [torch.linalg.vector_norm(v, dtype=torch.float64) for v in values if v is not None]
    return float(torch.stack(norms).norm()) if norms else 0.


def _cos(a, b):
    den = _norm(a) * _norm(b)
    if not den:
        return None
    dots = [(x.double() * y.double()).sum() for x, y in zip(a, b) if x is not None and y is not None]
    return float(torch.stack(dots).sum()) / den if dots else 0.


def _group_values(registry, params, values):
    by_name = {name: value for (name, _), value in zip(params, values, strict=True)}
    parts = {}
    for row in registry["records"]:
        v = by_name.get(row["name"])
        parts.setdefault(row["group"], []).append(
            None if v is None else v.flatten()[row["start"]:row["stop"]])
    return parts


def _distribution(values):
    data = values.detach().double().cpu().numpy()
    return dict(mean=float(data.mean()), sum=float(data.sum()), std=float(data.std()),
                rms=float(np.sqrt(np.mean(data * data))), min=float(data.min()), max=float(data.max()),
                positive_fraction=float(np.mean(data > 0)), negative_fraction=float(np.mean(data < 0)),
                zero_fraction=float(np.mean(data == 0)),
                abs_quantiles=np.quantile(np.abs(data), [.5, .9, .99, 1.]).tolist())


def _correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else None


def _prequential(psi, q, mean_psi, mean_q, slope):
    raw = mean_q + 1 + (psi - mean_psi) @ slope
    p = q + 1
    prediction, target = raw.cpu().numpy(), p.cpu().numpy()
    raw_sq = float((p - raw).square().sum())
    clipped_sq = float((p - raw.clamp(0, 1)).square().sum())
    mean_sq = float((q - mean_q).square().sum())
    return dict(count=len(q), squared_error_raw=raw_sq, squared_error_clip=clipped_sq,
                squared_error_history_mean=mean_sq, mse_raw=raw_sq / len(q), mse_clip=clipped_sq / len(q),
                r2_vs_history_mean=1 - raw_sq / mean_sq if mean_sq else None,
                centered_corr=_correlation(prediction, target),
                spearman=_correlation(rankdata(prediction), rankdata(target)),
                mean_shift=float(q.mean() - mean_q), slope_signal=float((raw - raw.mean()).square().mean().sqrt()),
                clipping_rate=float(((raw < 0) | (raw > 1)).double().mean()), raw_prediction=_distribution(raw))


def _spectrum(fit, rho):
    if not fit.count:
        return None
    eig = torch.linalg.eigvalsh((fit.covariance + fit.covariance.T) * .5)
    if float(eig[0]) < -1e-10 * max(1., abs(float(eig.sum())) / len(eig)):
        raise FloatingPointError("Sampled history covariance materially violates positive semidefiniteness")
    effective = fit.status.get("rho_effective", rho)
    return dict(eigenvalues=eig.tolist(), condition=float((eig[-1] + effective) / (eig[0] + effective)),
                effective_degrees_of_freedom=float((eig / (eig + effective)).sum()))


def _propensity_bins(q, a, derivative):
    p = q + 1
    boundaries = (0., .5, .75, .9, .99, 1.000000000000001)
    result = []
    for low, high in zip(boundaries, boundaries[1:]):
        mask = (p >= low) & (p < high)
        if bool(mask.any()):
            result.append(dict(low=low, high=min(high, 1.), count=int(mask.sum()),
                               a_rms=float(a[mask].square().mean().sqrt()),
                               derivative_mean=float(derivative[mask].mean())))
    return result


def _l0(adapter, pairs, margins, old, mapping, psi, q, terms, context, level, denominator):
    cells = {}
    reversal_mass = 0.
    for cell, pair in pairs.items():
        group = mapping[cell]
        fit = old.get(group)
        m = margins[cell].detach()
        qc = q[cell]
        values = {**pair.support(), "margin": _distribution(m), "probability": _distribution(qc + 1)}
        if fit is not None:
            values.update(history_group=group, old_clock=fit.count, **fit.status,
                          **adapter.history.support(group, context["global_step"], adapter.epoch_position(context)))
            values["nominal_pair_ess"] = pair.M * values["event_ess"]
            if fit.count and adapter.projector is not None and fit.status["solve_status"] in ("OK", "JITTER"):
                values["prequential"] = _prequential(psi[cell], qc, fit.moments.psi, fit.moments.q, fit.slope)
            if level:
                values["spectrum"] = _spectrum(fit, adapter.config["rho_ridge"])
            if level == 2 and fit.count and adapter.projector is not None:
                values["slope"] = fit.slope.tolist()
        lagged = adapter.lagged.get(group)
        if lagged is not None and psi and context["epoch"] == lagged["epoch"] + 1:
            values["lagged_prequential"] = _prequential(psi[cell], qc, lagged["psi"], lagged["q"], lagged["slope"])
        if level == 2 and fit is not None and fit.count and lagged is not None:
            values["relative_previous_slope_distance"] = (float((fit.slope - lagged["slope"]).norm())
                                                           / float(lagged["slope"].norm())
                                                           if bool(lagged["slope"].norm()) else None)
            values["previous_slope_cosine"] = _cos((fit.slope,), (lagged["slope"],))
        if psi and adapter.projector is not None:
            values["projection_contrast_norm"] = _distribution(psi[cell].norm(dim=1))
        active = terms.get(cell)
        a = active.a if active is not None and active.a is not None else torch.zeros_like(qc)
        coefficient = _distribution(a)
        values.update(a=coefficient, mean_a=coefficient["mean"], rms_a=coefficient["rms"],
                      min_a=coefficient["min"], max_a=coefficient["max"],
                      positive_fraction=coefficient["positive_fraction"])
        derivative = adapter.alpha * qc + adapter.strength * a
        if active is not None and active.details:
            values.update(active.details)
            if "weights" in active.details:
                derivative = adapter.alpha * qc * values.pop("weights")
        applies = adapter.alpha > 0 and adapter.control != "AGE_REPLAY"
        reverse = float((derivative > 0).double().mean()) if applies else None
        values["aux_direction_reversal_fraction"] = reverse
        values["aux_zero_derivative_fraction"] = float((derivative == 0).double().mean())
        if reverse is not None:
            reversal_mass += denominator[cell] * reverse
        if level:
            values["confidence_bins"] = _propensity_bins(qc, a, derivative)
            rng = keyed_rng("CCT-DIAGNOSTIC-v1", context, cell, "positions")
            positions = np.sort(rng.choice(pair.M, min(64, pair.M), replace=False))
            selected = torch.as_tensor(positions, device=m.device)
            values["sample"] = dict(positions=positions.tolist(), hash=ordered_ids_hash(pair.row_pairs[positions]),
                                    margin=m[selected].tolist(), a=a[selected].tolist(), p=(qc[selected] + 1).tolist(),
                                    derivative=derivative[selected].tolist())
        cells[cell] = values
    return dict(cells=cells, aux_direction_reversal_mass=reversal_mass if adapter.alpha else None)


def _component_statistics(registry, params, components):
    report = dict(norms={name: _norm(gs) for name, gs in components.items()},
                  cosine={f"{a}/{b}": _cos(components[a], components[b]) for a, b in combinations(components, 2)})
    groups = {key: _group_values(registry, params, gs) for key, gs in components.items()}
    report["parameter_groups"] = {
        group: dict(norms={key: _norm(value[group]) for key, value in groups.items()},
                    cosine={f"{a}/{b}": _cos(groups[a][group], groups[b][group])
                            for a, b in combinations(groups, 2)}) for group in registry["counts"]}
    return report


def _branch(model, optimizer, grad):
    branch, adam = copy.deepcopy((model, optimizer))
    for p, g in zip((p for p in branch.parameters() if p.requires_grad), grad, strict=True):
        p.grad = None if g is None else g.detach().clone()
    adam.step()
    return branch, adam


def _adam_receipt(model, optimizer, parameters, before):
    named = dict(model.named_parameters())
    groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    steps, m, v, numerator, denominator = {}, [], [], [], []
    for name, _ in parameters:
        p = named[name]
        state = optimizer.state.get(p, {})
        step = int(state["step"]) if "step" in state else None
        steps[name] = step
        m.append(state.get("exp_avg"))
        v.append(state.get("exp_avg_sq"))
        if step:
            beta1, beta2 = groups[id(p)]["betas"]
            numerator.append(state["exp_avg"] / (1 - beta1 ** step))
            denominator.append((state["exp_avg_sq"] / (1 - beta2 ** step)).sqrt() + groups[id(p)]["eps"])
    displacement = tuple(named[n].detach() - old for (n, _), old in zip(parameters, before, strict=True))
    theta_norm = _norm(before)
    return dict(update_norm=_norm(displacement), update_relative_to_params=_norm(displacement) / theta_norm
                if theta_norm else None, exp_avg_norm=_norm(m), exp_avg_sq_norm=_norm(v), steps=steps,
                corrected_numerator_norm=_norm(numerator), corrected_denominator_norm=_norm(denominator))


def observe_pre_step(model, optimizer, features, x, y, pairs, margins, old, mapping, psi, q, terms,
                     base, ordinary, ordinary_pair, base_pair, historical, history_loss, denominator,
                     adapter, config, context, mask, level, *, dose_fit=None):
    started = time.perf_counter()
    result = _l0(adapter, pairs, margins, old, mapping, psi, q, terms, context, level, denominator)
    result["observer_seconds"] = time.perf_counter() - started
    if not level or not pairs:
        if level == 2:
            result["L2"] = {"status": "NO_VALID_PAIRS"}
        return result, None
    named = tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)
    params = tuple(p for _, p in named)
    registry = parameter_registry(model, features)
    component_loss = {cell: loss * adapter.strength for cell, loss in historical.items()}
    for cell, term in terms.items():
        if term.pair_loss is not None:
            component_loss[cell] = adapter.alpha * (term.pair_loss - ordinary[cell])
    if adapter.control == "NONNEG_PAIR":
        history = _weighted_losses(component_loss, denominator, base)
        hist_grad = gradients(history, params)
    else:
        hist_grad = _scale(gradients(history_loss, params), adapter.strength)
    hist_grad = _apply_mask(hist_grad, mask)
    components = dict(BCE=gradients(base, params), PAIR=_scale(gradients(ordinary_pair, params), adapter.alpha),
                      HISTORY=hist_grad)
    result["L1"] = _component_statistics(registry, named, components)
    result["L1"]["component_absent"] = [name for name, values in components.items() if all(v is None for v in values)]
    if context["epoch"] == 1 and adapter.projector is not None:
        result["L1"]["projection_fidelity"] = projection_fidelity(adapter, x.device)
    if level == 2:
        result["L1"]["organization"] = _organization(adapter, pairs, old, psi, mapping)
    before = tuple(p.detach().clone() for p in params)
    plan = dict(named=named, before=before, registry=registry)
    if level == 2 and isinstance(optimizer, torch.optim.Adam):
        off_grad = gradients(base_pair, params)
        off, off_opt = _branch(model, optimizer, off_grad)
        mask_scopes = {g: parameter_masks(model, features, [g]) for g in registry["counts"]}
        mask_scopes.update(ALL=None, S_DENSE=parameter_masks(model, features, ["STAR_SKIP", "EXPERT"]),
                           PRIVATE=parameter_masks(model, features,
                                                   [g for g in registry["counts"] if g.startswith(("D", "T"))]))
        source = {str(cell): _apply_mask(gradients(loss * denominator[cell], params), mask)
                  for cell, loss in component_loss.items()}
        source["ALL"] = hist_grad
        alternatives = {}
        inputs = ((pairs, margins, old, mapping, psi, q, denominator) if dose_fit is None else
                  tuple(dose_fit[key] for key in ("pairs", "margins", "old", "mapping", "psi", "q", "weights")))
        for c in ("SIGNED", "SHUFFLE", "REVERSE", "VAR_MARGIN", "CURRENT_CONF"):
            alternatives[c] = _alternative(c, *inputs, params, mask, adapter,
                                           config if dose_fit is None else dose_fit["config"], context, base)
        plan.update(off=off, off_opt=off_opt, off_grad=off_grad, source=source, masks=mask_scopes,
                    alternatives=alternatives, x=x, pairs=pairs, adapter=adapter, context=context,
                    margin_view=bool(config["augmented_margin"]), config=config, q=q, terms=terms,
                    dose_reference=dose_fit["receipt"] if dose_fit is not None else None)
    result["observer_seconds"] = time.perf_counter() - started
    return result, plan


def _weighted_losses(loss_by_cell, weights, reference):
    if not loss_by_cell:
        return reference.new_zeros(())
    return torch.stack([weights[cell] * loss for cell, loss in loss_by_cell.items()]).sum()


def _alternative(control, pairs, margins, old, mapping, psi, q, weights, params, mask,
                 adapter, config, context, base):
    effects = {}
    receipt = {}
    for cell, margin in margins.items():
        fit = old.get(mapping[cell])
        if fit is not None and fit.count and psi:
            term = build_history_term(control, margin, q[cell], psi[cell], fit, None, config, context, cell)
            effects[cell] = term.loss
            receipt[cell] = {"rms_a": float(term.a.square().mean().sqrt())}
    objective = _weighted_losses(effects, weights, base)
    return _apply_mask(gradients(objective, params), mask), receipt


def _organization(adapter, pairs, old, psi, mapping):
    report = {}
    if adapter.projector is None:
        return report
    if adapter.halves is not None:
        for group, fit in old.items():
            if not fit.count or not adapter.halves.counts[2 * group]:
                continue
            even, odd = (adapter.halves.read(2 * group + side, adapter.config["rho_ridge"]) for side in range(2))
            report[group] = dict(half_slope_cosine=_cos((even.slope,), (odd.slope,)),
                                 half_slope_distance=float((even.slope - odd.slope).norm()),
                                 even_clock=even.count, odd_clock=odd.count)
    populated = sorted(g for g, v in old.items() if v.count)
    if len(populated) > 1:
        draws = _relation_draws(adapter.bundle)
        device = next(iter(psi.values())).device
        probe = []
        for sampled in draws.values():
            positions, inv = np.unique(sampled, return_inverse=True)
            values = adapter.projector.project_rows(torch.as_tensor(adapter.bundle.train_x[positions], device=device))
            index = torch.as_tensor(inv.reshape(sampled.shape), device=device)
            contrast = values[index[:, 0]] - values[index[:, 1]]
            probe.append(contrast - contrast.mean(0))
        if not probe:
            return report
        equal_mass = torch.cat(probe)
        report["fixed_train_projection_group_distance"] = {
            f"{a}/{b}": float(((equal_mass @ (old[a].slope - old[b].slope)).square()).mean())
            for a, b in combinations(populated, 2)}
    return report


@torch.no_grad()
def _paired_logits(model, x, pairs):
    if not pairs:
        return {}
    endpoints = torch.cat([torch.stack((pair.pos_idx, pair.neg_idx)) for pair in pairs.values()])
    rows, inverse = torch.unique(endpoints, return_inverse=True)
    _, logits = forward_logits(model, x[:, rows])
    return {cell: (logits[pos, pair.t], logits[neg, pair.t])
            for (cell, pair), (pos, neg) in zip(pairs.items(), inverse.reshape(len(pairs), 2, -1), strict=True)}


def _training_jvp(model, x, pairs, delta):
    class MarginModel(torch.nn.Module):
        def __init__(self, trained):
            super().__init__()
            self.trained = trained

        def forward(self, features, pos, neg, tasks):
            _, logits = forward_logits(self.trained, features)
            return logits[pos, tasks] - logits[neg, tasks]

    endpoints = torch.cat([torch.stack((p.pos_idx, p.neg_idx)) for p in pairs.values()])
    rows, inverse = torch.unique(endpoints, return_inverse=True)
    indices = inverse.reshape(len(pairs), 2, -1)
    tasks = torch.as_tensor([p.t for p in pairs.values()], device=x.device)[:, None]
    wrapper = MarginModel(model)
    args = (x[:, rows], indices[:, 0], indices[:, 1], tasks)
    named = tuple((n, p) for n, p in wrapper.named_parameters() if p.requires_grad)

    def call(*values):
        return torch.func.functional_call(wrapper, dict(zip((n for n, _ in named), values)), args)

    _, jvp = torch.autograd.functional.jvp(call, tuple(p for _, p in named), delta)
    return dict(zip(pairs, jvp.detach(), strict=True))


def _effect(on, off, jvp=None, q=None, terms=None, *, samples=None):
    report = {}
    for cell in on:
        pos, neg = (a - b for a, b in zip(on[cell], off[cell], strict=True))
        margin = pos - neg
        report[cell] = dict(positive_logit_change=_distribution(pos),
                            negative_logit_change=_distribution(neg), actual_margin_change=_distribution(margin))
        if jvp is not None:
            report[cell]["jvp_training_graph"] = _distribution(jvp[cell])
            report[cell]["jvp_residual"] = _distribution(margin - jvp[cell])
        if samples is not None:
            sample = samples[cell]
            idx = torch.tensor(sample["positions"], device=margin.device)
            values = dict(positive_logit_change=pos[idx].tolist(), negative_logit_change=neg[idx].tolist(),
                          actual_margin_change=margin[idx].tolist())
            if jvp is not None:
                values.update(jvp_training_graph=jvp[cell][idx].tolist(),
                              jvp_residual=(margin - jvp[cell])[idx].tolist())
            report[cell]["sample"] = dict(positions=sample["positions"], hash=sample["hash"], **values)
        if q is not None:
            p = q[cell] + 1
            bins = torch.bucketize(p, p.new_tensor([.5, .75, .9, .99]), right=True)
            report[cell]["confidence_bin_margin_changes"] = {
                idx: _distribution(margin[bins == idx]) for idx in range(5) if bool((bins == idx).any())}
            if terms and cell in terms and terms[cell].a is not None:
                a = terms[cell].a
                report[cell]["coefficient_sign_margin_changes"] = {
                    sign: _distribution(margin[a.sign() == sign]) for sign in (-1, 0, 1)
                    if bool((a.sign() == sign).any())}
    return report


def _effect_means(on, off):
    return {c: float(((on[c][0] - off[c][0]) - (on[c][1] - off[c][1])).mean()) for c in on}


def _panel_logloss(p, labels):
    with np.errstate(divide="ignore"):
        return -float(np.mean(np.where(labels == 1, np.maximum(np.log(p), -100.),
                                       np.maximum(np.log1p(-p), -100.))))


def _relation_draws(bundle):
    x, y = bundle.train_x, bundle.train_y
    ctx = dict(dataset=bundle.dataset, seed=91031, epoch=0, global_step=0)
    domains = x[:, -1]
    draws = {}
    for d in range(3):
        selected = np.flatnonzero(domains == d)
        for t in range(2):
            positive = selected[y[selected, t] == 1]
            negative = selected[y[selected, t] == 0]
            cell = 2 * d + t
            if not len(positive) or not len(negative):
                continue
            rng = keyed_rng("CCT-RELATION-PROBE-v1", ctx, cell, "positive")
            pos = rng.choice(positive, 2048, replace=True)
            rng = keyed_rng("CCT-RELATION-PROBE-v1", ctx, cell, "negative")
            neg = rng.choice(negative, 2048, replace=True)
            draws[cell] = np.column_stack((pos, neg))
    return draws


@torch.no_grad()
def relationship_probe(model, bundle, device):
    """Compute fixed Train-only relationship margins at registered epoch readouts."""
    x, rows = bundle.train_x, bundle.train_row_ids
    draws = _relation_draws(bundle)
    if not draws:
        return {}
    positions, inverse = np.unique(np.stack(list(draws.values())), return_inverse=True)
    panel = torch.as_tensor(x[positions], device=device)
    modes = [(part, part.training) for part in model.modules()]
    model.eval()
    try:
        if hasattr(model, "forward_with_logits"):
            logits, _ = model.forward_with_logits(panel)
        else:
            _, logits = forward_logits(model, panel.T, track_logits=False)
    finally:
        for part, state in modes:
            part.training = state
    result = {}
    for (cell, sampled), inv in zip(draws.items(), inverse.reshape(len(draws), 2048, 2), strict=True):
        inv = torch.as_tensor(inv, device=device)
        logits_pair = logits[inv, cell % 2]
        ids = rows[sampled]
        result[cell] = dict(pair_hash=ordered_ids_hash(ids), unique_pairs=len(np.unique(ids, axis=0)),
                            unique_endpoints=len(np.unique(ids)), margins=(logits_pair[:, 0] - logits_pair[:, 1]).tolist())
    return result


@torch.no_grad()
def projection_fidelity(adapter, device):
    """Compare current projected contrasts with their sparse raw-space oracle."""
    projector = adapter.projector
    draws = _relation_draws(adapter.bundle)
    if projector is None or not draws:
        return {}
    report = {}
    for cell, pairs in draws.items():
        positions, inv = np.unique(pairs, return_inverse=True)
        values = torch.as_tensor(adapter.bundle.train_x[positions], device=device)
        inverse = torch.as_tensor(inv.reshape(pairs.shape), device=device)
        pos, neg = values[inverse[:, 0]], values[inverse[:, 1]]
        signed = projector.project_rows(values)
        contrast = signed[inverse[:, 0]] - signed[inverse[:, 1]]
        others = torch.roll(torch.arange(len(pos), device=device), -1)
        raw_norm = torch.zeros(len(pos), dtype=torch.float64, device=device)
        raw_inner = torch.zeros_like(raw_norm)
        for j, (_, _, size) in enumerate(projector.schema.fields):
            a, b = pos[:, j], neg[:, j]
            if size is None:
                delta = a.double() - b.double()
                raw_norm.add_(delta.square())
                raw_inner.add_(delta * delta[others])
            else:
                raw_norm.add_((a != b).double(), alpha=2.)
                inner = (a == a[others]).double() + (b == b[others]).double()
                raw_inner.add_(inner - (a == b[others]).double() - (b == a[others]).double())
        projected_norm = contrast.square().sum(1)
        projected_inner = (contrast * contrast[others]).sum(1)
        valid = raw_norm > 0
        report[cell] = dict(pair_hash=ordered_ids_hash(adapter.bundle.train_row_ids[pairs]),
                            pair_count=len(pairs), zero_raw_contrasts=int((~valid).sum()),
                            squared_length_ratio=(_distribution(projected_norm[valid] / raw_norm[valid])
                                                  if bool(valid.any()) else None),
                            raw_inner=_distribution(raw_inner), projected_inner=_distribution(projected_inner),
                            inner_error=_distribution(projected_inner - raw_inner))
    return report


@torch.no_grad()
def _panel(model, bundle, device):
    result = {}
    for split, x, y, rows in (("train", bundle.train_x, bundle.train_y, bundle.train_row_ids),
                              ("validation", bundle.val_x, bundle.val_y, bundle.val_row_ids)):
        split_report = {}
        for d in range(3):
            eligible = np.flatnonzero(x[:, -1] == d)
            if not len(eligible):
                continue
            ctx = dict(dataset=bundle.dataset, seed=91031, epoch=0, global_step=0)
            rng = keyed_rng("CCT-PANEL-v1", ctx, d, split)
            idx = eligible[rng.choice(len(eligible), min(4096, len(eligible)), replace=False)]
            prob, logits = forward_logits(model, torch.as_tensor(x[idx], device=device).T)
            values = prob.detach().double().cpu().numpy()
            logits = logits.detach().cpu().numpy()
            cells = {}
            for t in range(2):
                label = y[idx, t]
                p = values[:, t]
                logit = logits[:, t]
                pos, neg = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
                ll = _panel_logloss(p, label)
                cell = dict(auc=None, logloss=ll, n_pos=len(pos), n_neg=len(neg))
                if len(pos) and len(neg):
                    cell["auc"] = float(roc_auc_score(label, p))
                    pair_rng = keyed_rng("CCT-PANEL-PAIR-v1", ctx, 2*d+t, split)
                    pi, ni = pair_rng.choice(pos, 2048), pair_rng.choice(neg, 2048)
                    margin = logit[pi] - logit[ni]
                    cell.update(correctness=float((margin > 0).mean()), margin_quantiles=np.quantile(
                        margin, [.01, .25, .5, .75, .99]).tolist(),
                        pair_hash=ordered_ids_hash(np.column_stack((rows[idx[pi]], rows[idx[ni]]))))
                cells[t] = cell
            split_report[d] = dict(row_hash=ordered_ids_hash(rows[idx]), cells=cells)
        result[split] = split_report
    return result


def prepare_shadow(model, optimizer, ema, monitor, config):
    result, plan = monitor
    if plan is None or "off" not in plan:
        return
    started = time.perf_counter()
    params = plan["named"]
    on_grad = tuple(p.grad.detach().clone() if p.grad is not None else None for _, p in params)
    on, on_opt = _branch(model, optimizer, on_grad)
    plan["on"], plan["on_opt"] = on, on_opt
    x, pairs, off = plan["x"], plan["pairs"], plan["off"]
    on_p, off_p = _paired_logits(on, x, pairs), _paired_logits(off, x, pairs)
    off_named = dict(off.named_parameters())
    on_named = dict(on.named_parameters())
    delta = tuple(on_named[name].detach() - off_named[name].detach() for name, _ in params)
    jvp = _training_jvp(model, x, pairs, delta)
    l2 = dict(status="COMPLETE", on=_adam_receipt(on, on_opt, params, plan["before"]),
              off=_adam_receipt(off, plan["off_opt"], params, plan["before"]),
              on_none_mask=[n for (n, _), g in zip(params, on_grad) if g is None],
              off_none_mask=[n for (n, _), g in zip(params, plan["off_grad"]) if g is None],
              marginal_update_norm=_norm(delta),
              receiver=_effect(on_p, off_p, jvp, plan["q"], plan["terms"],
                               samples={cell: row["sample"] for cell, row in result["cells"].items()}),
              receiver_view="clean_panel" if plan["margin_view"] else "clean",
              displacement_by_group={name: _norm(parts) for name, parts in
                                     _group_values(plan["registry"], params, delta).items()})
    l2["panel"] = {k: _panel(branch, plan["adapter"].bundle, x.device) for k, branch in
                   (("online_on", on), ("online_off", off))}
    if ema is not None:
        ema_on, ema_off = copy.deepcopy(ema), copy.deepcopy(ema)
        update_ema(ema_on, on, config["r_ema"])
        update_ema(ema_off, off, config["r_ema"])
        plan["ema_on_hash"] = state_digest(ema_on.state_dict())
        ema_difference = tuple(a.detach() - b.detach() for a, b in zip(ema_on.parameters(), ema_off.parameters()))
        l2["ema_identity_error"] = max(float((a - (1 - config["r_ema"]) * b).abs().max())
                                        for a, b in zip(ema_difference, delta, strict=True))
        l2["panel"].update(ema_on=_panel(ema_on, plan["adapter"].bundle, x.device),
                           ema_off=_panel(ema_off, plan["adapter"].bundle, x.device))
    target = _effect_means(on_p, off_p)
    l2["source_to_receiver"] = {}
    for group, scope in plan["masks"].items():
        entries = {}
        for source, values in plan["source"].items():
            remove = _apply_mask(values, scope)
            if _norm(remove):
                branch, _ = _branch(model, optimizer, _linear(on_grad, remove, -1.))
                entries[source] = _effect_means(on_p, _paired_logits(branch, x, pairs))
            else:
                entries[source] = dict.fromkeys(pairs, 0.)
        l2["source_to_receiver"][group] = entries
    l2["closure_residual"] = {c: target[c] - sum(values[c] for src, values in
                              l2["source_to_receiver"]["ALL"].items() if src != "ALL") for c in target}
    alternatives = plan["alternatives"]
    raw_norms = {key: _norm(values) for key, (values, _) in alternatives.items()}
    positive = [n for n in raw_norms.values() if n > 1e-14]
    reference = plan["dose_reference"]
    raw_strength = reference["config"]["lambda_cct"] if reference is not None else plan["adapter"].strength
    l2["dose_reference"] = reference
    dose = min(positive) * (raw_strength or 1.) if positive else None
    l2["counterfactual_dose"] = dose
    l2["alternatives"] = {}
    for key, (values, coeff) in alternatives.items():
        norm = raw_norms[key]
        if not dose or norm <= 1e-14:
            l2["alternatives"][key] = {"status": "UNINFORMATIVE_DOSE", "gradient_norm": norm}
            continue
        equal, _ = _branch(model, optimizer, _linear(plan["off_grad"], values, dose / norm))
        l2["alternatives"][key] = dict(status="COMPLETE", gradient_norm=norm, coefficients=coeff,
                                      equal_gradient_norm_margin=_effect_means(_paired_logits(equal, x, pairs), off_p))
        if raw_strength:
            raw, _ = _branch(model, optimizer, _linear(plan["off_grad"], values, raw_strength))
            l2["alternatives"][key].update(
                raw_strength=raw_strength, raw_update_norm=_norm(tuple(a.detach() - b.detach() for a, b in
                                                                      zip(raw.parameters(), off.parameters()))),
                raw_margin=_effect_means(_paired_logits(raw, x, pairs), off_p))
    result["L2"] = l2
    result["observer_seconds"] += time.perf_counter() - started


def observe_post_step(model, monitor, optimizer=None, ema=None):
    result, plan = monitor
    if plan is None:
        return result
    named, before = plan["named"], plan["before"]
    actual = tuple(p.detach() - old for (_, p), old in zip(named, before, strict=True))
    result["L1"]["actual_update_norm"] = _norm(actual)
    result["L1"]["actual_update_by_group"] = {g: _norm(p) for g, p in
                                             _group_values(plan["registry"], named, actual).items()}
    if "on" in plan:
        hashes = dict(model=state_digest(model.state_dict()), optimizer=state_digest(optimizer.state_dict()),
                      ema=state_digest(ema.state_dict()) if ema is not None else None)
        expected = dict(model=state_digest(plan["on"].state_dict()),
                        optimizer=state_digest(plan["on_opt"].state_dict()), ema=plan.get("ema_on_hash"))
        if hashes != expected:
            raise ValueError("Native Adam ON clone differs from the actual model, optimizer or EMA")
        result["L2"]["on_matches_actual"] = True
        result["L2"]["on_state_hashes"] = hashes
    return result
