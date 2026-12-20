"""Fixed Validation panel diagnostics at the current Online and Teacher states."""

from hashlib import sha256
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

DIRECTIONS = ("random", "VAT", "T-VAT", "hist", "HA")
COMPONENTS = ("local", "hist", "HA")
DOSES = ("native", "equal_radius")
PANELS = {}


def panel(dataset, bundle):
    """The panel is immutable for a given verified Validation population."""
    ids = np.asarray(bundle.val_row_ids, dtype=np.int64)
    identity = dataset, sha256(ids.tobytes()).hexdigest()
    if identity not in PANELS:
        domains = bundle.val_x[:, -1]
        indices = []
        prefix = f"va_hat_20261220|diagnostic_panel|{dataset}|"
        for d in range(3):
            candidates = np.flatnonzero(domains == d)
            indices.extend(sorted(candidates, key=lambda i: sha256(
                (prefix + str(ids[i])).encode()).digest())[:128])
        indices = np.asarray(indices, dtype=np.int64)
        selected_ids = ids[indices].tolist()
        PANELS[identity] = (indices, dict(
            dataset=dataset, row_ids=selected_ids,
            row_id_hash=sha256(np.asarray(selected_ids, dtype="<i8").tobytes()).hexdigest(),
            validation_row_id_hash=identity[1],
            rule='per-domain first 128 by SHA256("va_hat_20261220|diagnostic_panel|dataset|row_id")',
            n=len(indices), domain_counts=[int((domains[indices] == d).sum()) for d in range(3)],
        ))
    return PANELS[identity]


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    quantiles = np.quantile(valid, [.05, .50, .95]).tolist() if valid.size else [None] * 3
    return dict(n=int(valid.size), undefined=int(values.size - valid.size),
                zeros=int((valid == 0).sum()),
                mean=float(valid.mean()) if valid.size else None,
                sd=float(valid.std(ddof=1)) if valid.size > 1 else None,
                p05=quantiles[0], p50=quantiles[1], p95=quantiles[2])


def norm(vector):
    return torch.linalg.vector_norm(vector, dim=1)


def ratio(num, den):
    return torch.where(den > 0, num / den, torch.full_like(num, float("nan")))


def cosine(a, b):
    return ratio((a * b).sum(dim=1), norm(a) * norm(b)).clamp(-1, 1)


def kl(logits, target):
    entropy = -(torch.special.xlogy(target, target)
                + torch.special.xlogy(1 - target, 1 - target))
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none") - entropy


def component_residual(actual, expected):
    residual = actual - expected
    absolute = torch.linalg.vector_norm(residual.double())
    denominator = torch.linalg.vector_norm(actual.double())
    return dict(max_abs=float(residual.abs().max()), absolute_l2=float(absolute),
                relative_l2=float(absolute / denominator) if denominator > 0 else None,
                nonzero_count=int(torch.count_nonzero(norm(actual))),
                expected_nonzero_count=int(torch.count_nonzero(norm(expected))),
                residual_nonzero_count=int(torch.count_nonzero(norm(residual))),
                n=len(actual))


def metrics_by_domain(metrics, domains, **labels):
    """Pack all scalar columns into one CPU transfer, then summarize by domain."""
    names = list(metrics)
    values = torch.column_stack([metrics[name] for name in names]).detach().cpu().numpy()
    rows = []
    for d in range(3):
        selected = values[domains == d]
        rows.append(dict(d=d, n=len(selected), **labels,
                         metrics={name: summary(selected[:, i]) for i, name in enumerate(names)}))
    return rows


def measure(model, teacher, config, bundle, epoch, device):
    from . import models

    dataset = config["dataset"]
    width = config["non_domain_width"]
    indices, panel_info = panel(dataset, bundle)
    x = torch.as_tensor(bundle.val_x[indices].copy(), device=device)
    y = torch.as_tensor(bundle.val_y[indices].copy(), device=device)
    domains = bundle.val_x[indices, -1]
    masks = models.membership(x[:, -1])
    b = len(x)
    modes = {m: m.training for net in (model, teacher) for m in net.modules()}
    gen = torch.Generator(device=device)
    key = f"va_hat_20261220|{dataset}|{config['seed']}|{epoch}|diagnostic_probe"
    gen.manual_seed(int.from_bytes(sha256(key.encode()).digest()[:8], "little"))
    model.eval()
    teacher.eval()
    try:
        with torch.no_grad():
            embedding = models.embed(model, dataset, x).detach()
            clean_logits = models.forward_from_embedding(model, dataset, embedding, masks)
            p = clean_logits.sigmoid()
            teacher_embedding = models.embed(teacher, dataset, x).detach()
            teacher_logits = models.forward_from_embedding(teacher, dataset, teacher_embedding, masks)
            q = teacher_logits.sigmoid()
            q_base = models.forward_from_embedding(teacher, dataset, embedding, masks).sigmoid()
            e, protected = embedding[:, :width], embedding[:, width:]
            scale = norm(e).clamp_min(1e-6)
            random = torch.randn(e.shape, dtype=e.dtype, device=device, generator=gen)
            random = random / norm(random).clamp_min(1e-8)[:, None]
            delta0 = config["xi"] * scale[:, None] * random

        with torch.enable_grad():
            delta = delta0.detach().requires_grad_(True)
            probe = torch.cat((e + delta, protected), dim=1)
            z = models.forward_from_embedding(model, dataset, probe, masks)
            pr = z.detach().sigmoid()
            weights = {"local": pr - p, "hist": p - q, "HA": pr - q}
            gradients = {}
            for component, weight in weights.items():
                for t in ("joint", 0, 1):
                    output = weight / (2 * b)
                    if t != "joint":
                        output = output.clone()
                        output[:, 1 - t] = 0
                    gradients[component, t] = torch.autograd.grad(
                        z, delta, grad_outputs=output,
                        retain_graph=(component, t) != ("HA", 1))[0].detach()
            delta_t = delta0.detach().requires_grad_(True)
            teacher_probe = models.forward_from_embedding(
                teacher, dataset, torch.cat((e + delta_t, protected), dim=1), masks)
            g_teacher = torch.autograd.grad(
                F.binary_cross_entropy_with_logits(teacher_probe, q_base), delta_t, retain_graph=True)[0].detach()
            t_weight = (teacher_probe.detach().sigmoid() - q_base) / (2 * b)
            teacher_tasks = {}
            for t in (0, 1):
                output = t_weight.clone()
                output[:, 1-t] = 0
                teacher_tasks[t] = torch.autograd.grad(
                    teacher_probe, delta_t, grad_outputs=output, retain_graph=t == 0)[0].detach()

        # Rescale the panel-mean VJP to the summed two-task per-row gradient.
        with torch.no_grad():
            scaled = {name: g * (2 * b) for name, g in gradients.items()}
            components, quality, task_direction, pairwise = [], [], [], []
            residuals = {
                f"HA_local_hist_{t}": component_residual(
                    scaled["HA", t], scaled["local", t] + scaled["hist", t])
                for t in ("joint", 0, 1)}
            residuals.update({
                f"{c}_joint_tasks": component_residual(
                    scaled[c, "joint"], scaled[c, 0] + scaled[c, 1])
                for c in COMPONENTS})

            clean_bce = F.binary_cross_entropy_with_logits(clean_logits, y, reduction="none")
            teacher_bce = F.binary_cross_entropy_with_logits(teacher_logits, y, reduction="none")
            clean_kl = kl(clean_logits, q)
            for t in (0, 1):
                # The joint direction is shared across both tasks.
                for scope in ("joint", t):
                    local, hist, ha = (scaled[c, scope] for c in COMPONENTS)
                    nl, nh, na = map(norm, (local, hist, ha))
                    fields = dict(norm_local=nl, norm_hist=nh, norm_HA=na,
                                  R_hist=nh / (nl + nh + 1e-12),
                                  cos_local_hist=cosine(local, hist),
                                  cos_HA_local=cosine(ha, local), cos_HA_hist=cosine(ha, hist),
                                  decomposition_residual_norm=norm(ha - local - hist))
                    if scope == "joint":
                        fields.update(clean_abs_p_q=(p[:, t] - q[:, t]).abs(),
                                      clean_square_p_q=(p[:, t] - q[:, t]).square(),
                                      clean_KL_q_p=clean_kl[:, t],
                                      probe_abs_pr_p=(pr[:, t] - p[:, t]).abs(),
                                      probe_KL_p_pr=kl(z.detach(), p)[:, t],
                                      clean_label_BCE=clean_bce[:, t],
                                      teacher_label_BCE=teacher_bce[:, t])
                    else:
                        task_vectors = dict(zip(DIRECTIONS,
                                                (random, local, teacher_tasks[t]*(2*b), hist, ha)))
                        fields.update({f"task_cos_{a}_{b}": cosine(task_vectors[a],task_vectors[b])
                                       for a,b in combinations(DIRECTIONS,2)})
                    components.extend(metrics_by_domain(fields, domains, t=t, scope=scope))
            for c in COMPONENTS:
                a, v = scaled[c, 0], scaled[c, 1]
                task_direction.extend(metrics_by_domain(
                    dict(cos_t0_t1=cosine(a, v), norm0=norm(a), norm1=norm(v),
                         norm0_over_norm1=ratio(norm(a), norm(v)),
                         task_sum_residual_norm=norm(scaled[c, "joint"] - a - v)),
                    domains, component=c, t="joint"))

            # Use train batch scale in the native clamp, including the small-gradient dose loss.
            vectors = {"random": random,
                       "VAT": scaled["local", "joint"] / (2 * config["batch_size"]),
                       "T-VAT": g_teacher * (2 * b) / (2 * config["batch_size"]),
                       "hist": scaled["hist", "joint"] / (2 * config["batch_size"]),
                       "HA": scaled["HA", "joint"] / (2 * config["batch_size"])}
            radius = config["eps_rel"] * scale
            norms64 = {name: norm(vector.double()) for name, vector in vectors.items()}
            common = torch.stack([v > 0 for v in norms64.values()]).all(dim=0)
            common_np = common.cpu().numpy()
            support = [dict(d=d, n=int((domains == d).sum()),
                            common_n=int(((domains == d) & common_np).sum()),
                            excluded={name: int(((domains == d) & (n.cpu().numpy() == 0)).sum())
                                      for name, n in norms64.items()}) for d in range(3)]
            for dose in DOSES:
                rows = torch.ones_like(common) if dose == "native" else common
                selected_domains = domains[rows.cpu().numpy()]
                perturbations = {}
                for name, vector in vectors.items():
                    if dose == "native":
                        unit = vector if name == "random" else vector / norm(vector).clamp_min(1e-8)[:, None]
                    else:
                        n = norms64[name]
                        unit = (vector.double() / torch.where(n > 0, n, torch.ones_like(n))[:, None]).to(e.dtype)
                    r = radius[:, None] * unit
                    if dose == "equal_radius":
                        assert torch.allclose(norm(r[common].double()), radius[common].double(),
                                              rtol=2e-6, atol=1e-9), "Equal-radius dose mismatch"
                    perturbations[name] = r[rows]
                    adv_logits = models.forward_from_embedding(
                        model, dataset, torch.cat((e + r, protected), dim=1), masks)
                    adv = adv_logits.sigmoid()
                    adv_q = (adv - q).abs()
                    adv_q_kl = kl(adv_logits, q)
                    adv_p_kl = kl(adv_logits, p)
                    adv_bce = F.binary_cross_entropy_with_logits(adv_logits, y, reduction="none")
                    for t in (0, 1):
                        fields = dict(clean_abs_p_q=(p[:, t] - q[:, t]).abs(),
                                      clean_KL_q_p=clean_kl[:, t],
                                      abs_adv_p=(adv[:, t] - p[:, t]).abs(),
                                      KL_p_adv=adv_p_kl[:, t], abs_adv_q=adv_q[:, t],
                                      KL_q_adv=adv_q_kl[:, t],
                                      delta_abs_q=adv_q[:, t] - (p[:, t] - q[:, t]).abs(),
                                      delta_KL_q=adv_q_kl[:, t] - clean_kl[:, t],
                                      delta_label_BCE=adv_bce[:, t] - clean_bce[:, t],
                                      actual_radius=norm(r), nominal_radius=radius,
                                      relative_radius=ratio(norm(r), radius),
                                      native_direction_norm=norm(vector),
                                      native_clamped=((norm(vector) > 0)&(norm(vector)<1e-8)).float()
                                      if name != "random" else torch.full_like(radius, float("nan")),
                                      native_zero=(norm(vector)==0).float())
                        quality.extend(metrics_by_domain(
                            {k: v[rows] for k, v in fields.items()}, selected_domains,
                            t=t, direction=name, dose_kind=dose))
                for first, second in combinations(DIRECTIONS, 2):
                    a, v = perturbations[first], perturbations[second]
                    pairwise.extend(metrics_by_domain(
                        dict(cos=cosine(a, v), norm_first=norm(a), norm_second=norm(v),
                             norm_ratio=ratio(norm(a), norm(v))),
                        selected_domains, t="joint", direction=first,
                        reference_direction=second, dose_kind=dose))
        return dict(panel=panel_info, probe_key=key, decomposition=residuals,
                    equal_radius_support=support, components=components, quality=quality,
                    task_direction=task_direction, pairwise=pairwise)
    finally:
        for module, mode in modes.items():
            module.training = mode
