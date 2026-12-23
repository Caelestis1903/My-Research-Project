"""Train-only cross-cell candidate selection. Real optimizer state is read only."""
from contextlib import contextmanager
from itertools import permutations

import numpy as np
import torch
from torch.nn import functional as F

from .provenance import V

ARMS = ("HIST", "RANDOM", "SELF", "CURRENT", "SHUFFLE")
VARIANTS = ("A0.5", "B0.5", "A0.25", "B0.25")
GROUPS = ("J", "O", "F", "H", "Q")
LAG_GROUPS = ("J", "O", "F", "H", "cross")
BIASES = ("star_mlp.domain_specific.0", "skip_conn.domain_specific.0")
DERANGEMENTS = tuple(perm for perm in permutations(range(5))
                     if all(i != j for i, j in enumerate(perm)))
OTHER_TARGETS = tuple(
    (2*d + 1-t, *(2*q+t for q in range(3) if q != d),
     *(2*q+1-t for q in range(3) if q != d))
    for d in range(3) for t in range(2)
)


@contextmanager
def eval_mode(model):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def finite(*values):
    """Fail immediately on invalid numerics, with one host read per set."""
    valid = torch.stack([torch.isfinite(value).all() for value in values]).all()
    if not bool(valid):
        raise FloatingPointError("Non-finite T3 selector input, gradient or score")


def private_generator(config, epoch, step, purpose, index):
    key = f"T3-v1|{config['profile']}|{config['seed']}|{epoch}|{step}|{purpose}|{index}"
    return torch.Generator(device="cpu").manual_seed(V.r7.derive_seed(key))


def vat_probe(model, config, embedding, masks, p_target, epoch, step):
    """Native A2 probe in its original operation order, exposing its Gaussian axis.

    The only addition to V.probe_direction's A2 branch is returning the
    original probe axis alongside Direction. There is exactly one RNG draw.
    """
    width = config["non_domain_width"]
    raw_norm, scale, u = V.random_probe(config, embedding, epoch, step)
    base = embedding[:, :width].detach()
    protected = embedding[:, width:].detach()
    delta = (config["xi"] * scale * u).requires_grad_(True)
    with eval_mode(model):
        logits = V.forward_from_embedding(model, config["dataset"],
                                          torch.cat((base + delta, protected), dim=1), masks)
        probe = F.binary_cross_entropy_with_logits(logits, p_target)
        (gradient,) = torch.autograd.grad(probe, (delta,), only_inputs=True)
    gradient = gradient.detach()
    unit = gradient / gradient.norm(dim=1, keepdim=True).clamp_min(1e-8)
    direction = V.Direction(raw_norm, scale, unit, gradient)
    # V.perturb computes exactly this radius before adding it to the live embedding.
    r0 = ((config["eps_rel"] * direction.scale) * direction.unit).detach()
    return r0, direction, u.detach()


def candidate_scales(r0, u):
    """Compute row lengths on the full batch before gathering candidate rows."""
    return r0.norm(dim=1, keepdim=True), u.norm(dim=1, keepdim=True)


def alternatives(r0, u, *, scales=None):
    """Construct candidates using row lengths gathered from the full batch."""
    radius, u_norm = candidate_scales(r0, u) if scales is None else scales
    degenerate = (u_norm == 0) & (radius > 0)
    native = degenerate | (radius == 0)
    denominator = torch.where(u_norm == 0, 1., u_norm)
    plus = radius * (u / denominator)
    # Both alternatives copy VAT in the specified zero-axis degeneracy.
    return (torch.where(native, r0, plus).detach(),
            torch.where(native, r0, -plus).detach(),
            degenerate.flatten())


def apply_actions(r0, u, masks, chosen, full_indices=None, *, scales=None):
    """Return native VAT for unselected rows and the selected radius elsewhere."""
    if not any(chosen):
        return r0, [0, 0, 0]
    radius, u_norm = candidate_scales(r0, u) if scales is None else scales
    selected = r0.clone()
    if full_indices is None:
        full_indices = [domain.nonzero(as_tuple=True)[0] for domain in masks.cpu()]
    changed_counts = torch.zeros(3, device=r0.device, dtype=torch.int64)
    for d, choice in enumerate(chosen):
        if choice:
            domain_rows = full_indices[d].to(r0.device)
            original = r0.index_select(0, domain_rows)
            a, b, _ = alternatives(
                original, u.index_select(0, domain_rows),
                scales=(radius.index_select(0, domain_rows),
                        u_norm.index_select(0, domain_rows)))
            candidate = a if choice == 1 else b
            selected.index_copy_(0, domain_rows, candidate)
            changed_counts[d] = (candidate != original).any(dim=1).sum()
    return selected.detach(), changed_counts.cpu().tolist()


def select_panel(config, masks, epoch, step, *, include_full_indices=False):
    """Choose up to 32 positions per domain, then sort by domain and position."""
    host_masks = masks.detach().cpu()
    counts = host_masks.sum(dim=1).tolist()
    indices = []
    full_indices = []
    support = []
    for d in range(3):
        rows = host_masks[d].nonzero(as_tuple=True)[0]
        full_indices.append(rows)
        permutation = torch.randperm(
            len(rows), generator=private_generator(config, epoch, step, "panel", d))
        selected = rows[permutation[:32]].sort().values
        support.append(len(selected))
        indices.append(selected)
    index = torch.cat(indices).to(masks.device)
    if include_full_indices:
        return index, counts, support, full_indices
    return index, counts, support


def bias_layers(model):
    layers = tuple(model.get_submodule(name) for name in BIASES)
    if any(not isinstance(layer, torch.nn.Linear) or layer.bias.shape != (256,)
           for layer in layers):
        raise ValueError("Unexpected shared bias layout")
    return layers


def panel_vjp(model, dataset, embedding, masks, target, support, *, direct_check=False,
              direct_sum_check=False):
    """One forward and two VJPs give the six per-cell means on S."""
    outputs = {}
    layers = bias_layers(model)
    handles = [layer.register_forward_hook(
        lambda _, args, output, i=i: outputs.__setitem__(i, output))
        for i, layer in enumerate(layers)]
    try:
        logits = V.forward_from_embedding(model, dataset, embedding.detach(), masks)
    finally:
        for handle in handles:
            handle.remove()
    z = tuple(outputs[i] for i in range(2))
    loss = F.binary_cross_entropy_with_logits(logits, target.detach(), reduction="none")
    # Panel rows are sorted into contiguous domain segments. Use slices
    # so each reduction does not require CUDA boolean-index synchronization.
    bounds = np.cumsum([0, *support]).tolist()
    segments = [slice(bounds[d], bounds[d+1]) for d in range(3)]
    direct = None
    if direct_check:
        direct = torch.stack([
            torch.cat(torch.autograd.grad(loss[segments[d], t].mean(),
                                         tuple(layer.bias for layer in layers),
                                         retain_graph=True))
            if support[d] else loss.new_zeros(512)
            for d in range(3) for t in range(2)])
    direct_sum = None
    if direct_sum_check:
        direct_sum = torch.stack([
            torch.cat(torch.autograd.grad(loss[segments[d], t].sum(),
                                         tuple(layer.bias for layer in layers),
                                         retain_graph=True)) / support[d]
            if support[d] else loss.new_zeros(512)
            for d in range(3) for t in range(2)])
    groups = []
    for t in range(2):
        gradients = torch.autograd.grad(loss[:, t].sum(), z,
                                        retain_graph=(t == 0), create_graph=False)
        groups.append(torch.stack([
            torch.cat([g[segments[d]].sum(dim=0) / support[d] for g in gradients])
            if support[d] else loss.new_zeros(512)
            for d in range(3)]))
    result = torch.stack(groups, dim=1).reshape(6, 512).detach()
    if direct_sum_check:
        return result, direct.detach(), direct_sum.detach()
    if direct_check:
        return result, direct.detach()
    return result


def unit(vector):
    return vector / vector.norm(dim=-1, keepdim=True)


def adam_state(model, optimizer):
    """Detached pre-step copies of the two native coupled Adam bias states."""
    parameters = tuple(layer.bias for layer in bias_layers(model))
    groups = {id(parameter): group for group in optimizer.param_groups
              for parameter in group["params"]}
    theta, mu, nu, factors, variance_factors, rates, eps, decay, b1, b2, c1, c2 = (
        [] for _ in range(12))
    for parameter in parameters:
        group = groups[id(parameter)]
        if group.get("amsgrad") or group.get("maximize") or group.get("decoupled_weight_decay"):
            raise ValueError("Expected native coupled Adam")
        state = optimizer.state.get(parameter, {})
        step = int(state["step"].item()) if state else 0
        beta1, beta2 = group["betas"]
        shape = parameter.shape
        theta.append(parameter.detach())
        mu.append(state["exp_avg"].detach() if state else torch.zeros_like(parameter))
        nu.append(state["exp_avg_sq"].detach() if state else torch.zeros_like(parameter))
        factors.append(torch.full(shape, 1 - beta1 ** (step + 1)))
        variance_factors.append(torch.full(shape, 1 - beta2 ** (step + 1)))
        rates.append(torch.full(shape, group["lr"]))
        eps.append(torch.full(shape, group["eps"]))
        decay.append(torch.full(shape, group["weight_decay"]))
        b1.append(torch.full(shape, beta1))
        b2.append(torch.full(shape, beta2))
        c1.append(torch.full(shape, 1-beta1))
        c2.append(torch.full(shape, 1-beta2))
    # Copy the small device-resident state in one transfer; all arithmetic
    # from this point uses the same detached CPU pre-step snapshot.
    state_vectors = torch.stack(tuple(map(torch.cat, (theta, mu, nu)))).cpu()
    state = (*state_vectors.unbind(0),
             *map(torch.cat, (factors, variance_factors, rates, eps, decay, b1, b2, c1, c2)))
    finite(*state)
    return state


def adam_change(gradient, state):
    theta, mu, nu, factor1, factor2, lr, eps, decay, b1, b2, c1, c2 = state
    g = gradient + decay * theta
    updated_mu = b1 * mu + c1 * g
    updated_nu = b2 * nu + c2 * g.square()
    return -lr * (updated_mu / factor1) / ((updated_nu / factor2).sqrt() + eps)


def shadow_vectors(clean, gradients, counts, weight, state):
    """B's negative signed Shapley-like two-task update differences [k,a,P]."""
    weights = clean.new_tensor(counts).repeat_interleave(2) / (2 * sum(counts))
    base = (weights[:, None] * (clean + weight * gradients[0])).sum(dim=0)
    additions = weight * weights[None, :, None] * (gradients[1:] - gradients[0])
    additions = additions.reshape(2, 3, 2, -1)
    first, second = additions.unbind(dim=2)
    a0 = adam_change(base, state)
    a_first = adam_change(base + first, state)
    a_second = adam_change(base + second, state)
    a_both = adam_change(base + first + second, state)
    d0 = .5 * (a_first - a0 + a_both - a_second)
    d1 = .5 * (a_second - a0 + a_both - a_first)
    vectors = -torch.stack((d0, d1), dim=2).reshape(2, 6, -1)
    return torch.cat((torch.zeros_like(gradients[:1]), vectors), dim=0)


def direction_vectors(gradients):
    normalized = unit(gradients)
    return normalized - normalized[0]


def scores(vectors, targets, prototype):
    """One-hop evaluation on real next-batch identities."""
    return vectors @ (unit(targets) if prototype == "A" else targets).T


def immediate_scores(gradients, vectors, targets, prototype):
    """A computes the candidate cosines before taking the VAT-relative difference."""
    if prototype == "A":
        cosine = unit(gradients) @ unit(targets).T
        return cosine - cosine[0]
    return scores(vectors, targets, prototype)


def shuffled_edges(edges, shuffle_ids):
    result = edges.clone()
    for source, targets in enumerate(OTHER_TARGETS):
        permutation = DERANGEMENTS[shuffle_ids[source]]
        result[:, source, list(targets)] = edges[:, source, [targets[i] for i in permutation]]
    return result


def group_scores(edges, *, lag=False):
    """Reduce [candidate,source,target] to [domain,candidate,group]."""
    result = []
    for d in range(3):
        a, b = 2*d, 2*d+1
        other = [q for q in range(3) if q != d]
        j = (edges[:, a, a] + edges[:, b, b]) * .5
        o = (edges[:, a, b] + edges[:, b, a]) * .5
        f = (edges[:, a, 2*other[0]] + edges[:, a, 2*other[1]] +
             edges[:, b, 2*other[0]+1] + edges[:, b, 2*other[1]+1]) * .25
        h = (edges[:, a, 2*other[0]+1] + edges[:, a, 2*other[1]+1] +
             edges[:, b, 2*other[0]] + edges[:, b, 2*other[1]]) * .25
        groups = torch.stack((j, o, f, h), dim=-1)
        last = (f + h) * .5 if lag else groups.min(dim=-1).values
        result.append(torch.cat((groups, last[:, None]), dim=-1))
    return torch.stack(result)


def choose(groups, own_only=False):
    # torch.argmax returns the first maximum, including an exact zero tie.
    return groups[:, :, 0 if own_only else 4].argmax(dim=1).tolist()


class History:
    def __init__(self, half_life, updates):
        self.half_life = half_life
        self.updates = updates
        self.values = torch.zeros((6, 512), dtype=torch.float32)
        self.q = [0] * 6
        self.w = [0] * 6
        self.last = [None] * 6

    def inspect(self, step):
        ages = [step - last if last is not None else None for last in self.last]
        norm_tensor = self.values.norm(dim=1)
        finite(self.values, norm_tensor)
        norms = norm_tensor.tolist()
        reasons = []
        for b, (age, norm) in enumerate(zip(ages, norms, strict=True)):
            if age is None:
                reasons.append(f"history_missing:{b}")
            elif not 1 <= age <= self.updates:
                reasons.append(f"history_age:{b}")
            if self.q[b] < 2:
                reasons.append(f"history_count:{b}")
            if self.w[b] < 16:
                reasons.append(f"history_rows:{b}")
            if norm <= 1e-12:
                reasons.append(f"history_zero:{b}")
        return dict(age=ages, q=self.q.copy(), w=self.w.copy(), norm=norms), reasons

    def commit(self, clean, support, valid, step):
        for b in range(6):
            if not valid[b]:
                continue
            last = self.last[b]
            n = support[b//2]
            if last is None or step-last > self.updates:
                self.values[b].copy_(clean[b])
                self.q[b], self.w[b] = 1, n
            else:
                alpha = 2. ** (-(step-last) / (self.half_life * self.updates))
                self.values[b] = alpha * self.values[b] + (1-alpha) * clean[b]
                self.q[b] += 1
                self.w[b] += n
            self.last[b] = step


class EdgeStats:
    """Per candidate, source, target sufficient statistics with two weights."""
    FIELDS = ("count", "sum", "sum_sq", "positive", "zero", "negative",
              "rows", "row_sum", "row_sum_sq", "row_positive", "row_zero", "row_negative")

    def __init__(self):
        self.arrays = np.zeros((12, 3, 6, 6), dtype=np.float64)

    def add(self, edges, counts, selected=None, *, invert=False):
        value = edges.detach().numpy().astype(np.float64)
        if selected is None:
            mask = np.ones((3, 6, 1), dtype=bool)
        else:
            mask = np.arange(3)[:, None, None] == np.repeat(selected, 2)[None, :, None]
            if invert:
                mask = ~mask
        rows = np.repeat(counts, 2)[None, :, None]
        squared = value * value
        terms = np.stack(np.broadcast_arrays(mask, value*mask, squared*mask,
                                             (value > 0)*mask, (value == 0)*mask,
                                             (value < 0)*mask))
        self.arrays[:6] += terms
        self.arrays[6:] += terms * rows

    def report(self):
        return {field: self.arrays[i].tolist() for i, field in enumerate(self.FIELDS)}


def domain_summary(d):
    return dict(domain=d, eligible_decisions=0, eligible_rows=0, vat_decisions=0,
                switched_decisions=0, switched_rows=0, hist_switch=0, hist_vs_self=0,
                hist_vs_current=0, hist_vs_shuffle=0, hist_vs_random=0)


def group_statistics(values, counts, mask):
    """JSON scalar/squared/signed sufficient statistics in [domain,group] order."""
    weights = mask[:, :, None]
    row_weights = weights * counts[:, :, None]
    def summarize(weight):
        return dict(count=np.broadcast_to(weight.sum(axis=0), values.shape[1:]).tolist(),
                    sum=(weight * values).sum(axis=0).tolist(),
                    sum_sq=(weight * np.square(values)).sum(axis=0).tolist(),
                    positive=(weight * (values > 0)).sum(axis=0).tolist(),
                    zero=(weight * (values == 0)).sum(axis=0).tolist(),
                    negative=(weight * (values < 0)).sum(axis=0).tolist())
    return dict(decision=summarize(weights), rows=summarize(row_weights))


def summarize_lag(events):
    """Paired raw sufficient statistics across lag events, globally and by domain.

    Counts provide the denominators for equally weighted decisions or rows.
    Sign matrices use negative, zero, positive in that order, with an explicit
    nonzero denominator for same-sign continuation.
    """
    if not events:
        return dict(arms={}, paired_hist_minus={})
    counts = np.asarray([event["counts"] for event in events], dtype=np.float64)
    actions = {arm: np.asarray([event["actions"][arm] for event in events]) for arm in (*ARMS, "ACTUAL")}
    lagged = {arm: np.asarray([event["scores"][arm] for event in events], dtype=np.float64)
              for arm in actions}
    immediate = {arm: np.asarray([event["immediate"][arm] for event in events], dtype=np.float64)
                 for arm in actions}
    arms = {}
    for arm in actions:
        arms[arm] = {}
        for scope, mask in (("all", np.ones_like(actions[arm], dtype=bool)),
                            ("switched", actions[arm] != 0)):
            entry = group_statistics(lagged[arm], counts, mask)
            transitions = np.zeros((3, len(LAG_GROUPS), 3, 3), dtype=np.int64)
            weighted = np.zeros_like(transitions)
            for i, a in enumerate((-1, 0, 1)):
                for j, b in enumerate((-1, 0, 1)):
                    match = ((np.sign(immediate[arm]) == a) & (np.sign(lagged[arm]) == b)
                             & mask[:, :, None])
                    transitions[:, :, i, j] = match.sum(axis=0)
                    weighted[:, :, i, j] = (counts[:, :, None] * match).sum(axis=0)
            nonzero = (transitions[:, :, 0, 0] + transitions[:, :, 0, 2]
                       + transitions[:, :, 2, 0] + transitions[:, :, 2, 2])
            same = transitions[:, :, 0, 0] + transitions[:, :, 2, 2]
            entry.update(sign_transitions=transitions.tolist(), row_sign_transitions=weighted.tolist(),
                         nonzero_pairs=nonzero.tolist(), same_sign_pairs=same.tolist(),
                         same_sign_rate=[[float(n/d) if d else None for n, d in zip(a, b, strict=True)]
                                         for a, b in zip(same, nonzero, strict=True)])
            arms[arm][scope] = entry
    paired = {}
    for arm in ARMS[1:]:
        difference = lagged["HIST"] - lagged[arm]
        paired[arm] = {scope: group_statistics(difference, counts, mask)
                       for scope, mask in (("all", np.ones_like(actions["HIST"], dtype=bool)),
                                           ("hist_switched", actions["HIST"] != 0))}
    return dict(arms=arms, paired_hist_minus=paired)


class VariantEpoch:
    def __init__(self):
        self.eligible_steps = 0
        self.domains = [domain_summary(d) for d in range(3)]
        self.reasons = {}
        self.transfer = {}
        self.lag_transfer = {}
        self.lag_events = []
        self.lag_missing = 0
        self.lag_eligible_pairs = 0
        self.lag_possible_pairs = 0

    @staticmethod
    def add_edges(storage, name, edges, counts, selected=None, invert=False):
        if name not in storage:
            storage[name] = EdgeStats()
        storage[name].add(edges, counts, selected, invert=invert)

    def record_transfer(self, name, edges, counts, selected):
        for status, choice, invert in (("all", None, False), ("selected", selected, False),
                                       ("unselected", selected, True)):
            self.add_edges(self.transfer, f"{name}/{status}", edges, counts, choice, invert)

    def record_lag(self, previous, clean, step, prototype):
        edges = scores(previous["vectors"], clean, prototype)
        finite(edges)
        groups = group_scores(edges, lag=True)
        actions = previous["actions"]
        immediate = previous["immediate"]
        counts = previous["counts"]
        selected_scores = {}
        for arm, choice in actions.items():
            for status, selected, invert in (("all", None, False), ("selected", choice, False),
                                              ("unselected", choice, True)):
                # Common candidate arrays are identical across shadow rules; retain one all.
                if status == "all" and arm != "HIST":
                    continue
                self.add_edges(self.lag_transfer, f"{arm}/{status}", edges, counts, selected, invert)
            selected_scores[arm] = groups[range(3), choice].tolist()
        self.lag_eligible_pairs += 1
        self.lag_events.append(dict(
            source_step=previous["step"], target_step=step, counts=counts, actions=actions,
            scores=selected_scores, immediate=immediate))

    def report(self):
        return dict(eligible_steps=self.eligible_steps, domains=self.domains,
                    fallback_reasons=self.reasons,
                    transfer={key: value.report() for key, value in self.transfer.items()},
                    lag=dict(events=self.lag_events, missing_pairs=self.lag_missing,
                             possible_pairs=self.lag_possible_pairs, eligible_pairs=self.lag_eligible_pairs,
                             summary=summarize_lag(self.lag_events), transfer={key: value.report() for key, value in self.lag_transfer.items()}))


class Selector:
    """Schedules candidates and commits history only after a successful real step."""
    def __init__(self, config, arm, variant, force_vat=False):
        if arm not in ARMS or variant not in VARIANTS or config["mechanism"] != "A2":
            raise ValueError("Unregistered T3 selector configuration")
        self.config = config
        self.arm = arm
        self.variant = variant
        self.force_vat = force_vat
        self.variants = VARIANTS if force_vat else (variant,)
        self.histories = {
            name: History(float(name[1:]), config["steps_per_epoch"])
            for name in self.variants
        }
        self.previous = {name: None for name in self.variants}
        self.last_scheduled_step = None
        self.pending = None
        self.reset_epoch()

    def reset_epoch(self):
        self.active_steps = self.scheduled_steps = 0
        self.panel_forwards = self.panel_vjps = 0
        self.active_rows = None
        self.scheduled_rows = [0, 0, 0]
        self.nonvat_rows = [0, 0, 0]
        self.changed_rows = [0, 0, 0]
        self.degenerate_rows = [0, 0, 0]
        self.decisions = []
        self.stats = {name: VariantEpoch() for name in self.variants}

    def select(self, model, optimizer, embedding, masks, y, p_target, epoch, step):
        if self.pending is not None:
            raise RuntimeError("Uncommitted T3 observation")
        if epoch < 4 or (step-1)//self.config["steps_per_epoch"] + 1 != epoch:
            raise ValueError("Expected active epoch and one-based global step")
        if p_target.requires_grad:
            raise ValueError("Consistency target must be detached")
        r0, direction, u = vat_probe(model, self.config, embedding, masks, p_target, epoch, step)
        finite(embedding.detach(), p_target, y, direction.gradient, r0)
        counts_device = masks.sum(dim=1)
        self.active_rows = counts_device.clone() if self.active_rows is None else self.active_rows + counts_device
        self.active_steps += 1
        self.pending = {}
        if ((step-1) % self.config["steps_per_epoch"]) % 4:
            return r0, direction

        self.scheduled_steps += 1
        index, counts, support, full_indices = select_panel(
            self.config, masks, epoch, step, include_full_indices=True)
        self.scheduled_rows = [a+b for a, b in zip(self.scheduled_rows, counts, strict=True)]
        width = self.config["non_domain_width"]
        panel_e = embedding.detach().index_select(0, index)
        panel_y = y.detach().index_select(0, index)
        panel_target = p_target.index_select(0, index)
        panel_masks = masks.index_select(1, index)
        panel_r0 = r0.index_select(0, index)
        panel_u = u.index_select(0, index)
        # Reuse full-batch row norms: subset sizes can change the FP32 norm
        # reduction on CUDA, even for the same row.
        radius, u_norm = candidate_scales(r0, u)
        panel_radius = radius.index_select(0, index)
        plus, minus, _ = alternatives(
            panel_r0, panel_u, scales=(panel_radius, u_norm.index_select(0, index)))
        # No full alternate tensor is materialized for an unselected candidate.
        # Derivative gradients and all candidate score vectors stay in memory.
        degenerate = ((radius > 0) & (u_norm == 0)).flatten()
        full_degeneracy = (masks & degenerate[None]).sum(dim=1).cpu().tolist()
        self.degenerate_rows = [a+b for a, b in zip(self.degenerate_rows, full_degeneracy, strict=True)]
        with eval_mode(model):
            clean = panel_vjp(model, self.config["dataset"], panel_e, panel_masks, panel_y, support)
            gradients = []
            for r in (panel_r0, plus, minus):
                perturbed = torch.cat((panel_e[:, :width] + r, panel_e[:, width:]), dim=1)
                gradients.append(panel_vjp(model, self.config["dataset"], perturbed,
                                           panel_masks, panel_target, support))
        self.panel_forwards += 4
        self.panel_vjps += 8
        packed = torch.stack((clean, *gradients)).cpu()
        clean, gradients = packed[0], packed[1:]
        finite(packed)
        clean_norm_tensor = clean.norm(dim=1)
        gradient_norms = gradients.norm(dim=-1)
        finite(clean_norm_tensor, gradient_norms)
        clean_norms = clean_norm_tensor.tolist()
        current_valid = [support[b//2] >= 8 and clean_norms[b] > 1e-12 for b in range(6)]
        reasons = []
        for b in range(6):
            if support[b//2] < 8:
                reasons.append(f"clean_support:{b}")
            if clean_norms[b] <= 1e-12:
                reasons.append(f"clean_zero:{b}")
        radius_support = (panel_masks & (panel_radius.flatten() > 0)[None]).sum(dim=1).cpu().tolist()
        for d in range(3):
            if radius_support[d] == 0:
                reasons.append(f"radius_zero:{d}")
        for k, b in (gradient_norms <= 1e-12).nonzero().tolist():
            reasons.append(f"candidate_zero:{k}:{b}")
        random_action = [int(torch.randint(3, (), generator=private_generator(
            self.config, epoch, step, "choice", d))) for d in range(3)]
        shuffle_ids = [int(torch.randint(len(DERANGEMENTS), (), generator=private_generator(
            self.config, epoch, step, "shuffle", b))) for b in range(6)]
        event = dict(step=step, epoch=epoch, counts=counts, panel_counts=support,
                     radius_support=radius_support, degeneracy=full_degeneracy,
                     clean_norm=clean_norms, candidate_norm=gradient_norms.tolist(),
                     shuffle_ids=shuffle_ids, variants={})
        vectors_by_prototype = {}
        chosen = [0, 0, 0]
        for name in self.variants:
            history, stat = self.histories[name], self.stats[name]
            snapshot, invalid = history.inspect(step)
            invalid = reasons + invalid
            eligible = not invalid
            actions = {arm: [0, 0, 0] for arm in (*ARMS, "ACTUAL")}
            groups_by_rule = None
            previous = self.previous[name]
            next_previous = None
            lag_status = "no_preceding_schedule"
            if self.last_scheduled_step is not None and self.last_scheduled_step + 4 == step:
                lag_status = "missing_support"
                stat.lag_possible_pairs += 1
                if not eligible or previous is None or previous["step"] + 4 != step:
                    stat.lag_missing += 1
            if eligible:
                prototype = name[0]
                if prototype not in vectors_by_prototype:
                    vectors_by_prototype[prototype] = (
                        direction_vectors(gradients) if prototype == "A"
                        else shadow_vectors(clean, gradients, counts,
                                            V.consistency_weight(self.config, epoch),
                                            adam_state(model, optimizer)))
                vectors = vectors_by_prototype[prototype]
                hist_edges = immediate_scores(gradients, vectors, history.values, prototype)
                current_edges = immediate_scores(gradients, vectors, clean, prototype)
                shuffle_edges = shuffled_edges(hist_edges, shuffle_ids)
                finite(vectors, hist_edges, current_edges, shuffle_edges)
                hist_groups = group_scores(hist_edges)
                current_groups = group_scores(current_edges)
                shuffle_groups = group_scores(shuffle_edges)
                actions.update(HIST=choose(hist_groups), RANDOM=random_action,
                               SELF=choose(hist_groups, own_only=True),
                               CURRENT=choose(current_groups), SHUFFLE=choose(shuffle_groups))
                actions["ACTUAL"] = [0, 0, 0] if self.force_vat else actions[self.arm]
                groups_by_rule = dict(HIST=hist_groups.tolist(), CURRENT=current_groups.tolist(),
                                      SHUFFLE=shuffle_groups.tolist())
                stat.eligible_steps += 1
                for d, domain in enumerate(stat.domains):
                    actual = actions["ACTUAL"][d]
                    hist = actions["HIST"][d]
                    domain["eligible_decisions"] += 1
                    domain["eligible_rows"] += counts[d]
                    domain["vat_decisions"] += int(actual == 0)
                    domain["switched_decisions"] += int(actual != 0)
                    domain["switched_rows"] += counts[d] * int(actual != 0)
                    domain["hist_switch"] += int(hist != 0)
                    for arm in ARMS[1:]:
                        domain[f"hist_vs_{arm.lower()}"] += int(hist != actions[arm][d])
                for label, edges in (("hist", hist_edges), ("current", current_edges),
                                     ("shuffle", shuffle_edges)):
                    stat.record_transfer(label, edges, counts, actions["ACTUAL"])
                # Lag scores use the true target identities for every arm.
                # CURRENT uses its own current targets for the immediate sign comparison.
                groups_true = group_scores(hist_edges, lag=True)
                groups_current = group_scores(current_edges, lag=True)
                immediate = {arm: (groups_current if arm == "CURRENT" else groups_true)
                             [range(3), actions[arm]].tolist() for arm in actions}
                if previous is not None and previous["step"]+4 == step:
                    stat.record_lag(previous, clean, step, prototype)
                    lag_status = "evaluated"
                next_previous = dict(step=step, counts=counts, vectors=vectors.detach(),
                                     actions=actions, immediate=immediate)
            else:
                for reason in invalid:
                    stat.reasons[reason] = stat.reasons.get(reason, 0) + 1
            event["variants"][name] = dict(eligible=eligible, reason=invalid, history=snapshot,
                                            scores=groups_by_rule, actions=actions, lag_status=lag_status)
            self.pending[name] = (clean, support, current_valid, step, next_previous)
            if name == self.variant:
                chosen = actions["ACTUAL"]
        self.decisions.append(event)
        self.pending["step"] = step
        selected, changed = apply_actions(r0, u, masks, chosen, full_indices,
                                          scales=(radius, u_norm))
        for d, choice in enumerate(chosen):
            if choice:
                self.nonvat_rows[d] += counts[d]
                self.changed_rows[d] += changed[d]
        return selected, direction

    def commit(self):
        if self.pending is None:
            raise RuntimeError("No T3 selection available to commit")
        step = self.pending.pop("step", None)
        if step is not None:
            self.last_scheduled_step = step
        for name, (clean, support, valid, step, previous) in self.pending.items():
            self.histories[name].commit(clean, support, valid, step)
            self.previous[name] = previous
        self.pending = None

    def end_epoch(self):
        if self.pending is not None:
            raise RuntimeError("Cannot finalize epoch with uncommitted observations")
        rows = self.active_rows.cpu().tolist() if self.active_rows is not None else [0, 0, 0]
        domains = [dict(domain=d, active_rows=rows[d], scheduled_rows=self.scheduled_rows[d],
                        actual_vat_rows=rows[d]-self.nonvat_rows[d],
                        actual_nonvat_rows=self.nonvat_rows[d], changed_radius_rows=self.changed_rows[d],
                        degenerate_rows=self.degenerate_rows[d])
                   for d in range(3)]
        result = dict(active_steps=self.active_steps, scheduled_steps=self.scheduled_steps,
                      panel_forwards=self.panel_forwards, panel_vjps=self.panel_vjps,
                      domains=domains, variants={name: stat.report() for name, stat in self.stats.items()},
                      decisions=self.decisions)
        for variant, previous in self.previous.items():
            lag = result["variants"][variant]["lag"]
            lag["unpaired_source_step"] = previous["step"] if previous is not None else None
            lag["terminal_no_next"] = (previous is not None and
                                       previous["step"] + 4 > self.config["expected_updates"])
        self.reset_epoch()
        return result
