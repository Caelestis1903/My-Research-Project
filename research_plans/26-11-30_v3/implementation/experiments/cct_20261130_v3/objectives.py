"""Current-batch strict PAIR and registered CCT variants."""
import hashlib
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.objectives import counts, source_config
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.protocol import make_optimizer, update_ema
from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import objectives as ga31
from experiments.three_directions_20261128.a_step import forward_logits

from .controls import NO_PROJECTION, ReplayBank, build_history_term
from .history import CCTHistory, group_map, make_event, merge_events
from .legacy_adapters import CollapsedMatchedOptimizer, LegacyA21Adapter, LegacyPAIRAdapter
from .pairs import ordered_ids_hash, project_pair_contrasts, sample_cell_pairs
from .projection import FixedSignProjector, ProjectionSchema

CONTROL_ALIASES = {"CONF": "SCALAR_HIST", "REPLAY": "AGE_REPLAY", "NONNEG": "NONNEG_PAIR"}
NO_HISTORICAL_FIT = NO_PROJECTION | {"CURRENT_FIT"}


def _grad_norm(values):
    norms = [torch.linalg.vector_norm(v, dtype=torch.float64) for v in values if v is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def _probe_gradients(value, params):
    if value is None or not value.requires_grad:
        return (None,) * len(params)
    gradients = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
    return tuple(g.to_dense() if g is not None and g.is_sparse else g for g in gradients)


def _probe_norms(actual, reference):
    actual_sq = reference_sq = dot = 0.0
    for left, right in zip(actual, reference, strict=True):
        if left is not None:
            left = left.detach().to(dtype=torch.float64)
            actual_sq += float(left.square().sum())
        if right is not None:
            right = right.detach().to(dtype=torch.float64)
            reference_sq += float(right.square().sum())
        if left is not None and right is not None:
            dot += float((left * right).sum())
    actual_l2, reference_l2 = math.sqrt(actual_sq), math.sqrt(reference_sq)
    return (actual_l2, reference_l2,
            actual_l2 / reference_l2 if reference_l2 else None,
            dot / (actual_l2 * reference_l2) if actual_l2 and reference_l2 else None)


def _gradient_probe(actual_loss, reference_loss, params, *, method, context, cells, pair_hashes):
    anchors = []
    if context["global_step"] == 2:
        anchors.append("global_step_2")
    if context.get("last_batch") and context["epoch"] in (1, 10, 25, 50):
        anchors.append(f"epoch_{context['epoch']}_tail")
    if not cells:
        return dict(status="NO_ACTIVE_HISTORY", anchor_kind="+".join(anchors), actual_loss=None,
                    reference_loss=None, actual_l2=None, reference_l2=None,
                    actual_over_reference_l2=None, cosine=None, active_cells=[], pair_hashes={})
    if actual_loss is None or not actual_loss.requires_grad:
        return dict(status="NO_GRADIENT_GRAPH", anchor_kind="+".join(anchors),
                    actual_loss=float(actual_loss.detach()) if actual_loss is not None else None,
                    reference_loss=float(reference_loss.detach()) if reference_loss is not None else None,
                    actual_l2=None, reference_l2=None, actual_over_reference_l2=None,
                    cosine=None, active_cells=list(cells), pair_hashes=pair_hashes)
    actual = _probe_gradients(actual_loss, params)
    reference_valid = reference_loss is not None and reference_loss.requires_grad
    reference = _probe_gradients(reference_loss, params) if reference_valid else (None,) * len(params)
    actual_l2, reference_l2, ratio, cosine = _probe_norms(actual, reference)
    if method == "C05":
        reference_l2, ratio, cosine = None, None, None
    status = "ACTUAL_ONLY" if method == "C05" else "COMPLETE" if reference_valid else "REFERENCE_NO_GRADIENT_GRAPH"
    if not reference_valid:
        reference_l2, ratio, cosine = None, None, None
    return dict(status=status, anchor_kind="+".join(anchors), actual_loss=float(actual_loss.detach()),
                reference_loss=float(reference_loss.detach()) if reference_loss is not None else None,
                actual_l2=actual_l2, reference_l2=reference_l2, actual_over_reference_l2=ratio,
                cosine=cosine, active_cells=list(cells), pair_hashes=pair_hashes)


def forward_with_logits(model, x, **kwargs):
    if hasattr(model, "forward_with_logits"):
        logits, _ = model.forward_with_logits(x.T, **kwargs)
        return logits.sigmoid(), logits
    return forward_logits(model, x, **kwargs)


def cell_losses(logits, pairs):
    return {cell: logits[pair.pos_idx, pair.t] - logits[pair.neg_idx, pair.t] for cell, pair in pairs.items()}


def aggregate(losses, weights, reference):
    if not losses:
        return reference.new_zeros(())
    if weights is None:
        return torch.stack(list(losses.values())).mean()
    return torch.stack([loss * weights[cell] for cell, loss in losses.items()]).sum()


def add_loss(base, coefficient, component):
    return base + coefficient * component if coefficient and component.requires_grad else base


def _pointwise(model, x, y, config, context, track_logits):
    gaussian, kappa = config["gaussian"], config["gaussian_kappa"]
    augmented_margin = config["augmented_margin"]
    external = hasattr(model, "forward_with_logits")
    if external:
        logits, aux = model.forward_with_logits(x.T, y)
        pred = logits.sigmoid()
        clean = model.native_loss(logits, y, aux)["loss"]
        augmented, view = None, None
        mask = x[-1] == 0
        if gaussian and kappa > 0 and bool(mask.any()):
            augmented, mask, view = model.gaussian_logits(
                x.T, dataset=context["dataset"], seed=context["seed"],
                global_step=context["global_step"], kappa=kappa, trace=True)
            if augmented is None or mask.shape != (len(y),):
                raise ValueError("External Gaussian adapter did not preserve target rows")
        base = (model.native_loss(logits, y, aux, augmented_logits=augmented, augmented_rows=mask)["loss"]
                if augmented is not None else clean)
        if augmented_margin and augmented is not None:
            logits = logits.index_copy(0, mask.nonzero().flatten(), augmented)
        view_rows = int(mask.sum()) if augmented is not None else 0
        return base, clean, pred, logits, view, int(mask.sum()), view_rows

    if not track_logits:
        logits_forward = None
    else:
        captured = {}

        def logits_forward(batch, **kwargs):
            if kwargs and not augmented_margin:
                return model(batch, **kwargs)
            pred, logits = forward_with_logits(model, batch, **kwargs)
            captured["augmented" if kwargs else "clean"] = logits
            return pred

    base, source = ga31.losses(model, x, y, 0, source_config(gaussian), context["dataset"],
                               context["seed"], context["global_step"],
                               mix_lambda=.5, kappa=kappa, forward=logits_forward)
    logits = captured["clean"] if track_logits else None
    if track_logits and augmented_margin and "augmented" in captured:
        logits = logits.index_copy(0, source["mask"].nonzero().flatten(), captured["augmented"])
    view = None
    if source["views"]:
        view = {k: source["views"][0][k] for k in ("key", "seed", "hash")}
        view["rows"] = source["extra_views"]
    return (base, source["real"].mean(1).mean(), source["pred"], logits, view,
            int(source["mask"].sum()), source["extra_views"])


class CCTAdapter:
    def __init__(self, bundle, config, *, device=None):
        self.bundle, self.config, self.device = bundle, config.copy(), device
        self.method = self.config["method_id"]
        self.control = CONTROL_ALIASES.get(self.config["control"], self.config["control"])
        self.alpha = self.config["alpha_pair"]
        self.strength = self.config["eta_var"] if self.control == "VAR_MARGIN" else self.config["lambda_cct"]
        self.history_active = bool(self.strength or (self.control == "NONNEG_PAIR" and self.alpha
                                                      and self.config["gamma"]))
        self.mapping = group_map(self.config["history_group"])
        self.projection_schema = ProjectionSchema.from_features(bundle.features)
        self.history = self.projector = self.seed = None
        self.replay = ReplayBank(bundle, self.config["beta_h"]) if (self.history_active
                                                                    and self.control == "AGE_REPLAY") else None
        if self.config.get("seed") is not None and device is not None:
            self._initialize(self.config["seed"], device)

    def _initialize(self, seed, device):
        if self.seed is not None:
            if self.seed != seed or self.device != device:
                raise ValueError("CCT adapter seed or device changed")
            return
        self.seed, self.device = seed, device
        if not self.history_active:
            return
        projected = self.control not in NO_PROJECTION
        K = self.config["K"] if projected else 1
        if projected:
            self.projector = FixedSignProjector(self.projection_schema, self.bundle.dataset, seed, K,
                                                self.config["projection_salt"])
        projection_hash = self.projector.state_dict()["projection_hash"] if projected else None
        self.history = CCTHistory(max(self.mapping) + 1, K, self.config["beta_h"],
                                  projection_hash=projection_hash, mapping=self.mapping, device=device)

    def state_dict(self):
        return dict(method=self.method, seed=self.seed, config=self.config.copy(),
                    projection=self.projector.state_dict() if self.projector else None,
                    history=self.history.state_dict() if self.history else None,
                    replay=self.replay.state_dict() if self.replay else None)

    def load_state_dict(self, state):
        if state["method"] != self.method or state["config"] != self.config:
            raise ValueError("CCT adapter configuration changed")
        if state["seed"] is not None:
            self._initialize(state["seed"], self.device or torch.device("cpu"))
        projection = self.projector.state_dict() if self.projector else None
        if projection != state["projection"]:
            raise ValueError("CCT adapter projection identity mismatch")
        for instance, key in ((self.history, "history"), (self.replay, "replay")):
            if instance is not None:
                instance.load_state_dict(state[key])
            elif state[key] is not None:
                raise ValueError(f"Unexpected CCT adapter state: {key}")

    def _read_old(self, pairs):
        if self.history is None:
            return {}
        rho = self.config["rho_ridge"]
        solve = self.control not in NO_HISTORICAL_FIT and self.history_active
        return {group: self.history.read(group, rho, solve=solve)
                for group in sorted({self.mapping[cell] for cell in pairs})}

    def _events(self, pairs, psi, q):
        if self.history is None:
            return {}, {}, {}
        obs = {cell: make_event(psi[cell], q[cell]) for cell in pairs}
        pending, support = {}, {}
        for group in sorted({self.mapping[cell] for cell in pairs}):
            members = [cell for cell in pairs if self.mapping[cell] == group]
            pending[group] = obs[members[0]] if len(members) == 1 else merge_events([obs[c] for c in members])
            support[group] = dict(cells=members, pair_count=sum(pairs[c].M for c in members),
                                  unique_endpoints=len(np.unique(np.concatenate([pairs[c].row_pairs for c in members]))))
        return obs, pending, support

    def epoch_position(self, context):
        if "batch" not in context or "batch_size" not in self.config:
            return context["epoch"]
        batch_size = self.config["batch_size"]
        steps = (len(self.bundle.train_row_ids) + batch_size - 1) // batch_size
        return context["epoch"] - 1 + context["batch"] / steps

    def step(self, model, optimizer, ema, x, y, row_ids, config, context):
        start = time.perf_counter()
        self._initialize(context["seed"], x.device)
        if context["dataset"] != self.bundle.dataset or not bool(((y == 0) | (y == 1)).all()):
            raise ValueError("CCT requires its frozen data identity and complete binary labels")
        optimizer.zero_grad(set_to_none=True)
        track_pairs = bool(self.alpha or self.history_active)
        base, real, pred, logits, view, target_rows, view_rows = _pointwise(model, x, y, config, context, track_pairs)
        pairs = sample_cell_pairs(x, y, row_ids, context, config["M"]) if track_pairs else {}
        margins = cell_losses(logits, pairs)
        if logits is not None and not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite CCT raw logits")
        q = {cell: m.detach().double().sigmoid() - 1 for cell, m in margins.items()}
        history_start = time.perf_counter()
        psi = (project_pair_contrasts(self.projector, x, pairs) if self.projector
               else {cell: torch.zeros((len(qc), 1), device=x.device, dtype=torch.float64)
                     for cell, qc in q.items()} if self.history else {})
        old = self._read_old(pairs)
        events, pending, support = self._events(pairs, psi, q)
        history_seconds = time.perf_counter() - history_start
        replay_margins, replay_trace = {}, {}
        replay_start = time.perf_counter()
        if self.replay:
            draws, replay_trace = self.replay.sample(pairs, context, x.device)
            for cell, (old_x, indices) in draws.items():
                if hasattr(model, "forward_with_logits"):
                    key = (f"CCT-DROPOUT-REPLAY-v1|{config['backbone']}|{context['dataset']}|"
                           f"{context['seed']}|{context['global_step']}|{cell}")
                    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
                    devices = [x.device.index] if x.is_cuda else []
                    with torch.random.fork_rng(devices=devices):
                        torch.random.default_generator.manual_seed(seed)
                        if x.is_cuda:
                            torch.cuda.default_generators[x.device.index].manual_seed(seed)
                        _, old_logits = forward_with_logits(model, old_x)
                else:
                    _, old_logits = forward_with_logits(model, old_x)
                task = cell % 2
                replay_margins[cell] = old_logits[indices[:, 0], task] - old_logits[indices[:, 1], task]
        replay_seconds = time.perf_counter() - replay_start if self.replay else 0.0
        ordinary = {cell: F.softplus(-margin).mean() for cell, margin in margins.items()}
        terms = {cell: build_history_term(
            self.control, m, q[cell], psi.get(cell), old.get(self.mapping[cell]), events.get(cell),
            config, context, cell, replay_margin=replay_margins.get(cell))
            for cell, m in margins.items()} if self.history_active else {}
        weighted = {cell: terms[cell].pair_loss if cell in terms and terms[cell].pair_loss is not None else loss
                    for cell, loss in ordinary.items()}
        historical = {cell: term.loss for cell, term in terms.items() if term.loss is not None}
        if config["aggregation"] == "natural" and pairs:
            support_mass = sum(pair.n_cell for pair in pairs.values())
            weights = {cell: pair.n_cell / support_mass for cell, pair in pairs.items()}
        else:
            weights = None
        denominator = weights if weights is not None else ({cell: 1 / len(pairs) for cell in pairs} if pairs else {})
        ordinary_pair = aggregate(ordinary, weights, base)
        pair_loss = aggregate(weighted, weights, base)
        history_loss = aggregate(historical, denominator, base)
        if weights is None and len(historical) == len(pairs):
            history_loss = aggregate(historical, None, base)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        history_gradient_probe = None
        probe_anchor = (context["global_step"] == 2 or
                        context.get("last_batch") and context["epoch"] in (1, 10, 25, 50))
        if (self.method in ("C05", "M02") and self.history_active and self.strength
                and context.get("phase", "train") == "train" and probe_anchor):
            actual_component = self.strength * history_loss
            reference_component = None
            active_cells = sorted(historical)
            if self.method == "M02":
                reference_terms = {cell: build_history_term(
                    "SIGNED", margins[cell], q[cell], psi.get(cell), old.get(self.mapping[cell]),
                    events.get(cell), config, context, cell)
                    for cell in margins}
                reference_losses = {cell: term.loss for cell, term in reference_terms.items()
                                    if term.loss is not None}
                reference_history = aggregate(reference_losses, denominator, base)
                if weights is None and len(reference_losses) == len(pairs):
                    reference_history = aggregate(reference_losses, None, base)
                reference_component = self.strength * reference_history
                active_cells = sorted(set(active_cells) & set(reference_losses))
            history_gradient_probe = _gradient_probe(
                actual_component, reference_component, params, method=self.method, context=context,
                cells=active_cells,
                pair_hashes={cell: pairs[cell].pair_hash for cell in active_cells})
        train_base = add_loss(base, self.alpha, pair_loss)
        loss = add_loss(train_base, self.strength, history_loss)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite combined CCT loss")
        strict_a21 = isinstance(optimizer, CollapsedMatchedOptimizer)
        a21_pair = strict_a21 and bool(ordinary)
        raw = (torch.autograd.grad(ordinary_pair, [p for _, p in optimizer.shared], retain_graph=True)
               if a21_pair else None)
        loss.backward()
        gradients = [p.grad for p in params if p.grad is not None]
        gradient_norm = _grad_norm(gradients)
        if not gradients or not math.isfinite(gradient_norm):
            raise FloatingPointError("Nonfinite or absent CCT training gradients")
        if strict_a21:
            optimizer.step(raw_pair_grad=raw, has_pairs=a21_pair)
        else:
            optimizer.step()
        if ema is not None:
            update_ema(ema, model, config["r_ema"])
        history_events = {}
        epoch_position = self.epoch_position(context)
        for group, event in pending.items():
            old_count = self.history.counts[group]
            self.history.write(group, event, step=context["global_step"], epoch=epoch_position,
                               pairs=support[group]["pair_count"], endpoints=support[group]["unique_endpoints"])
            history_events[group] = dict(old_clock=old_count, new_clock=self.history.counts[group])
        if self.replay:
            self.replay.write(pairs, context)
        cells = {}
        for cell, pair in pairs.items():
            active = terms.get(cell)
            a = active.a if active is not None and active.a is not None else None
            cells[cell] = dict(
                pair_hash=pair.pair_hash,
                rms_a=float(a.square().mean().sqrt()) if a is not None else 0.0,
                mean_a=float(a.mean()) if a is not None else 0.0,
            )
        reported_loss = float(loss.detach())
        trace = dict(context=dict(context), method=self.method, total_loss=reported_loss, bce_loss=float(base.detach()),
                     pair_loss=float(pair_loss.detach()), unweighted_pair_loss=float(ordinary_pair.detach()),
                     cct_loss=float(history_loss.detach()), effective_cells=list(pairs), cells=cells,
                     batch_row_hash=ordered_ids_hash(row_ids), gaussian_bce=view,
                     history_events=history_events, total_gradient_norm=gradient_norm,
                     projection_solve_seconds=history_seconds, replay_seconds=replay_seconds,
                     step_seconds=time.perf_counter() - start)
        if history_gradient_probe is not None:
            trace["history_gradient_probe"] = history_gradient_probe
        if strict_a21:
            trace.update(mechanism_channel="OPTIMIZER_HISTORY", pair_clock=optimizer.pair_clock,
                         raw_pair_grad_hash=_tensor_hash(raw) if raw is not None else None)
        work = counts(len(y), target_rows)
        replay_rows = sum(d["unique_rows"] for d in replay_trace.values())
        work.update(training_forwards=1 + int(bool(view_rows)) + len(replay_trace),
                    training_forward_rows=len(y) + view_rows + replay_rows, extra_view_rows=view_rows,
                    pair_draws=sum(pair.M for pair in pairs.values()),
                    replay_rows=replay_rows, replay_draws=sum(d["samples"] for d in replay_trace.values()))
        return dict(loss=reported_loss, real_loss=float(real.detach()), pred=pred.detach(),
                    diagnostics=trace, counts=work)


def _tensor_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_training_parts(model, config, bundle):
    method = config["method_id"]
    if method in ("C03", "C04"):
        adapter = (LegacyA21Adapter if method == "C03" else LegacyPAIRAdapter)(bundle.dataset, bundle.features)
        return adapter.make_optimizer(model), adapter
    optimizer = CollapsedMatchedOptimizer(model, config) if method == "C07" else make_optimizer(model, config)
    device = next(model.parameters()).device
    return optimizer, CCTAdapter(bundle, config, device=device)
