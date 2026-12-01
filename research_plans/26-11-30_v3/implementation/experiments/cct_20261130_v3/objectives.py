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

from . import diagnostics as diag
from .controls import NO_PROJECTION, ReplayBank, balanced_events, build_history_term
from .history import CCTHistory, group_map, make_event, merge_events
from .legacy_adapters import CollapsedMatchedOptimizer, LegacyA21Adapter, LegacyPAIRAdapter
from .pairs import ordered_ids_hash, project_pair_contrasts, sample_cell_pairs
from .projection import FixedSignProjector, ProjectionSchema

CONTROL_ALIASES = {"CONF": "SCALAR_HIST", "REPLAY": "AGE_REPLAY", "NONNEG": "NONNEG_PAIR"}
NO_HISTORICAL_FIT = NO_PROJECTION | {"CURRENT_FIT"}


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
        self.reference_history = ((self.method == "C02" and bool(self.alpha))
                                  or (self.method == "M05" and self.history_active))
        self.pool = self.config.get("source_pool")
        self.within = self.config.get("within_source", False)
        self.mapping = group_map("CELL" if self.pool else self.config["history_group"])
        self.projection_schema = ProjectionSchema.from_features(bundle.features)
        self.history = self.sides = self.projector = self.halves = self.seed = None
        self.replay = ReplayBank(bundle, self.config["beta_h"]) if (self.history_active
                                                                    and self.control == "AGE_REPLAY") else None
        self.lagged = {}
        self.dose_reference = self.config.get("dose_reference")
        self.dose_adapter = None
        if self.dose_reference is not None and (self.method != "C02" or any(
                self.config[key] != value for key, value in self.dose_reference.items() if key != "lambda_cct")):
            reference_config = dict(self.config, **self.dose_reference)
            reference_config.update(method_id="C02", lambda_cct=0.0, gamma=0.0, control="SIGNED",
                                    history_group="CELL", scope=[], aggregation="equal")
            for key in ("dose_reference", "source_pool", "within_source"):
                reference_config.pop(key, None)
            self.dose_adapter = CCTAdapter(bundle, reference_config, device=device)
        if self.config.get("seed") is not None and device is not None:
            self._initialize(self.config["seed"], device)

    def _initialize(self, seed, device):
        if self.seed is not None:
            if self.seed != seed or self.device != device:
                raise ValueError("CCT adapter seed or device changed")
            return
        self.seed, self.device = seed, device
        if self.dose_adapter is not None:
            self.dose_adapter._initialize(seed, device)
        if not (self.history_active or self.reference_history):
            return
        projected = self.control not in NO_PROJECTION or self.reference_history
        K = self.config["K"] if projected else 1
        if projected:
            self.projector = FixedSignProjector(self.projection_schema, self.bundle.dataset, seed, K,
                                                self.config["projection_salt"])
        projection_hash = self.projector.state_dict()["projection_hash"] if projected else None
        beta = self.config["beta_h"]
        self.history = CCTHistory(max(self.mapping) + 1, K, beta, projection_hash=projection_hash,
                                  mapping=self.mapping, device=device)
        if self.within:
            self.sides = CCTHistory(36, K, beta, projection_hash=projection_hash,
                                    mapping=(self.mapping, self.pool, "within"), device=device)
        if self.method in ("C05", "H01", "H02", "H03") and projected:
            self.halves = CCTHistory(2 * (max(self.mapping) + 1), K, beta, projection_hash=projection_hash,
                                     mapping=(self.mapping, "even_odd"), device=device)

    def state_dict(self):
        return dict(method=self.method, seed=self.seed, config=self.config.copy(),
                    projection=self.projector.state_dict() if self.projector else None,
                    history=self.history.state_dict() if self.history else None,
                    within_source=self.sides.state_dict() if self.sides else None,
                    halves=self.halves.state_dict() if self.halves else None,
                    replay=self.replay.state_dict() if self.replay else None,
                    dose_state=self.dose_adapter.state_dict() if self.dose_adapter else None,
                    lagged={k: {n: t.detach().clone() for n, t in fit.items()} for k, fit in self.lagged.items()})

    def load_state_dict(self, state):
        if state["method"] != self.method or state["config"] != self.config:
            raise ValueError("CCT adapter configuration changed")
        if state["seed"] is not None:
            self._initialize(state["seed"], self.device or torch.device("cpu"))
        projection = self.projector.state_dict() if self.projector else None
        if projection != state["projection"]:
            raise ValueError("CCT adapter projection identity mismatch")
        for instance, key in ((self.history, "history"), (self.sides, "within_source"),
                              (self.halves, "halves"), (self.replay, "replay"), (self.dose_adapter, "dose_state")):
            if instance is not None:
                instance.load_state_dict(state[key])
            elif state[key] is not None:
                raise ValueError(f"Unexpected CCT adapter state: {key}")
        self.lagged = {k: {n: t.detach().to(self.device).clone() for n, t in fit.items()}
                       for k, fit in state["lagged"].items()}

    def _read_old(self, pairs, level, *, freeze_fit=False):
        groups = {self.mapping[cell] for cell in pairs}
        if self.history is None:
            return {}
        old = {}
        rho = self.config["rho_ridge"]
        solve = (self.control not in NO_HISTORICAL_FIT and self.history_active) or level >= 1 or freeze_fit
        for group in sorted(groups):
            within = None
            if self.sides and self.history.counts[group]:
                C, b = zip(*(self.sides.read(6 * group + cell, rho, solve=False).moments.covariance()
                             for cell in range(6)))
                within = torch.stack(C).mean(0), torch.stack(b).mean(0)
            old[group] = self.history.read(group, rho, solve=solve, within=within)
        return old

    def _events(self, pairs, psi, q, context):
        if self.history is None:
            return {}, {}, {}, {}
        obs = {cell: make_event(psi[cell], q[cell]) for cell in pairs}
        if self.pool:
            pending, sides, support = balanced_events(self.pool, pairs, psi, q, context, within=self.within)
            return obs, pending, sides, support
        pending, support = {}, {}
        for group in sorted({self.mapping[cell] for cell in pairs}):
            members = [cell for cell in pairs if self.mapping[cell] == group]
            pending[group] = obs[members[0]] if len(members) == 1 else merge_events([obs[c] for c in members])
            support[group] = dict(cells=members, pair_count=sum(pairs[c].M for c in members),
                                  unique_endpoints=len(np.unique(np.concatenate([pairs[c].row_pairs for c in members]))))
        return obs, pending, {}, support

    def epoch_position(self, context):
        if "batch" not in context or "batch_size" not in self.config:
            return context["epoch"]
        batch_size = self.config["batch_size"]
        steps = (len(self.bundle.train_row_ids) + batch_size - 1) // batch_size
        return context["epoch"] - 1 + context["batch"] / steps

    def _half_events(self, psi, q):
        pending = {}
        if self.halves and psi and len(next(iter(q.values()))) > 1:
            for group in sorted({self.mapping[cell] for cell in psi}):
                members = [cell for cell in psi if self.mapping[cell] == group]
                for half in range(2):
                    events = [make_event(psi[c][half::2], q[c][half::2]) for c in members]
                    pending[2 * group + half] = events[0] if len(events) == 1 else merge_events(events)
        return pending

    def step(self, model, optimizer, ema, x, y, row_ids, config, context, *, diagnostics_level=0):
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
        freeze_fit = context.get("last_batch", False) and context["epoch"] in diag.ANCHORS and self.projector is not None
        psi = (project_pair_contrasts(self.projector, x, pairs) if self.projector
               else {cell: torch.zeros((len(qc), 1), device=x.device, dtype=torch.float64)
                     for cell, qc in q.items()} if self.history else {})
        old = self._read_old(pairs, diagnostics_level, freeze_fit=freeze_fit)
        events, pending, sides, support = self._events(pairs, psi, q, context)
        history_seconds = time.perf_counter() - history_start
        half_start = time.perf_counter()
        half_events = self._half_events(psi, q)
        half_seconds = time.perf_counter() - half_start if self.halves else 0.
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
        replay_seconds = time.perf_counter() - replay_start if self.replay else 0.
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
        # Include all valid current cells in the history denominator, including cells with an empty old clock.
        history_loss = aggregate(historical, denominator, base)
        if weights is None and len(historical) == len(pairs):
            history_loss = aggregate(historical, None, base)
        base_pair = add_loss(base, self.alpha, ordinary_pair)
        train_base = add_loss(base, self.alpha, pair_loss)
        loss = add_loss(train_base, self.strength, history_loss)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite combined CCT loss")
        scope = config["scope"]
        params = tuple(p for p in model.parameters() if p.requires_grad)
        mask = diag.parameter_masks(model, self.bundle.features, scope) if scope else None
        masked = scope and self.strength and history_loss.requires_grad
        gradient = diag.gradients(history_loss, params) if masked else ()
        if masked:
            loss = train_base
        dose_fit, dose_pending = None, {}
        if self.dose_reference is not None:
            reference = self.dose_adapter or self
            dose_pairs, dose_margins, dose_psi, dose_q, dose_old = pairs, margins, psi, q, old
            if self.dose_adapter is not None:
                if self.dose_reference["M"] != config["M"]:
                    dose_pairs = sample_cell_pairs(x, y, row_ids, context, self.dose_reference["M"])
                    dose_margins = cell_losses(logits, dose_pairs)
                    dose_q = {cell: m.detach().double().sigmoid() - 1 for cell, m in dose_margins.items()}
                dose_psi = project_pair_contrasts(reference.projector, x, dose_pairs)
                dose_old = reference._read_old(dose_pairs, diagnostics_level)
                dose_pending = {cell: make_event(dose_psi[cell], dose_q[cell]) for cell in dose_pairs}
            if diagnostics_level == 2:
                receipt = dict(config=self.dose_reference,
                               projection_hash=reference.history.identity["projection_hash"],
                               old_cells={cell: dict(count=fit.count, solve=fit.status, slope=fit.slope.tolist(),
                                                     old_moment_hash=_moment_hash(fit.moments),
                                                     pair_hash=dose_pairs[cell].pair_hash)
                                          for cell, fit in dose_old.items()})
                weights = {cell: 1 / len(dose_pairs) for cell in dose_pairs}
                dose_fit = dict(pairs=dose_pairs, margins=dose_margins, old=dose_old, mapping=reference.mapping,
                                psi=dose_psi, q=dose_q, weights=weights, config=reference.config, receipt=receipt)
        monitor = diag.observe_pre_step(
            model, optimizer, self.bundle.features, x, y, pairs, margins, old, self.mapping, psi, q, terms,
            base, ordinary, ordinary_pair, base_pair, historical, history_loss, denominator,
            self, config, context, mask, diagnostics_level, dose_fit=dose_fit,
        )
        strict_a21 = isinstance(optimizer, CollapsedMatchedOptimizer)
        a21_pair = strict_a21 and bool(ordinary)
        raw = (torch.autograd.grad(ordinary_pair, [p for _, p in optimizer.shared], retain_graph=True)
               if a21_pair else None)
        loss.backward()
        if masked:
            diag.add_masked_gradients(params, gradient, mask, self.strength)
        gradients = [p.grad for p in params if p.grad is not None]
        gradient_norm = diag._norm(gradients)
        if not gradients or not math.isfinite(gradient_norm):
            raise FloatingPointError("Nonfinite or absent CCT training gradients")
        diag.prepare_shadow(model, optimizer, ema, monitor, config)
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
            history_events[group] = dict(old_clock=old_count, new_clock=self.history.counts[group],
                                         read_step=context["global_step"], write_step=context["global_step"],
                                         pre_model_step=context["global_step"] - 1,
                                         pre_update_moment_hash=_moment_hash(event), support=support[group])
        for cell, event in dose_pending.items():
            self.dose_adapter.history.write(cell, event, step=context["global_step"], epoch=epoch_position)
        for group, event in sides.items():
            self.sides.write(group, event, step=context["global_step"], epoch=epoch_position)
        for group, event in half_events.items():
            self.halves.write(group, event, step=context["global_step"], epoch=epoch_position)
        if self.replay:
            self.replay.write(pairs, context)
        if freeze_fit:
            for group, fit in old.items():
                if fit.count:
                    self.lagged[group] = dict(epoch=torch.tensor(context["epoch"], device=x.device),
                                              psi=fit.moments.psi, q=fit.moments.q, slope=fit.slope)
        diagnostics = diag.observe_post_step(model, monitor, optimizer, ema)
        diagnostics["observer_seconds"] += half_seconds + (history_seconds if self.reference_history else 0.)
        reported_loss = float(add_loss(train_base, self.strength, history_loss).detach())
        trace = dict(context=dict(context), method=self.method, total_loss=reported_loss, bce_loss=float(base.detach()),
                     pair_loss=float(pair_loss.detach()), unweighted_pair_loss=float(ordinary_pair.detach()),
                     cct_loss=float(history_loss.detach()), effective_cells=list(pairs),
                     batch_row_hash=ordered_ids_hash(row_ids), gaussian_bce=view,
                     cell_weights=denominator, history_events=history_events, replay=replay_trace,
                     valid_natural_mass=sum(pair.n_cell for pair in pairs.values()) / y.numel(),
                     total_gradient_norm=gradient_norm,
                     projection_solve_seconds=history_seconds, replay_seconds=replay_seconds,
                     step_seconds=time.perf_counter() - start, **diagnostics)
        if strict_a21:
            trace.update(mechanism_channel="OPTIMIZER_HISTORY", pair_clock=optimizer.pair_clock,
                         raw_pair_grad_hash=_tensor_hash(raw) if raw is not None else None,
                         history_scope="S_dense")
        work = counts(len(y), target_rows)
        replay_rows = sum(d["unique_rows"] for d in replay_trace.values())
        work.update(training_forwards=1 + int(bool(view_rows)) + len(replay_trace),
                    training_forward_rows=len(y) + view_rows + replay_rows, extra_view_rows=view_rows,
                    pair_draws=sum(pair.M for pair in pairs.values()),
                    pair_rows=2 * sum(pair.M for pair in pairs.values()), replay_rows=replay_rows,
                    replay_draws=sum(d["samples"] for d in replay_trace.values()),
                    shared_autograd_calls=int(bool(masked)) + int(a21_pair))
        return dict(loss=reported_loss, real_loss=float(real.detach()), pred=pred.detach(),
                    diagnostics=trace, counts=work)


def _tensor_hash(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _moment_hash(event):
    return _tensor_hash(event.tensors())


def make_training_parts(model, config, bundle):
    method = config["method_id"]
    if method in ("C03", "C04"):
        adapter = (LegacyA21Adapter if method == "C03" else LegacyPAIRAdapter)(bundle.dataset, bundle.features)
        return adapter.make_optimizer(model), adapter
    optimizer = CollapsedMatchedOptimizer(model, config) if method == "C07" else make_optimizer(model, config)
    device = next(model.parameters()).device
    return optimizer, CCTAdapter(bundle, config, device=device)
