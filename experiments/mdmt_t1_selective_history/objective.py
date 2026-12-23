"""Track-1 active VAT objective and transactional prequential training state."""
from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

from . import provenance  # pin the native dependency namespace before VA imports
from experiments.va_hat_20261220 import models as va
from .controls import (ActionReader, ActionWriter, EMPTY_PREFIX, SOURCE_ARMS, allocate,
                       domains_array, row_digest, sha256)
from .diagnostics import Diagnostics, Geometry
from .policy import Policy, finite


@dataclass(frozen=True)
class Probe:
    direction: va.Direction
    radius: torch.Tensor
    delta: torch.Tensor
    target_eta: torch.Tensor
    selected_gradient: torch.Tensor
    unmatched: torch.Tensor
    diagnostic_vjps: int
    production_vjps: int
    geometry: Geometry | None


def matched_radius(local, selected, scale, eps_rel, action):
    """Native local direction, with same-state history-induced length rule."""
    local_norm = local.norm(dim=1, keepdim=True)
    selected_norm = selected.norm(dim=1, keepdim=True)
    eta = selected_norm / selected_norm.clamp_min(1e-8)
    native_unit = local / local_norm.clamp_min(1e-8)
    exact_unit = local / torch.where(local_norm > 0., local_norm, 1.)
    native_radius = (eps_rel * scale) * native_unit
    candidate = ((eps_rel * scale) * eta) * exact_unit
    history_row = action.any(dim=1, keepdim=True)
    radius = torch.where(history_row, candidate, native_radius)
    unmatched = (history_row & (local_norm == 0.) & (selected_norm > 0.)).flatten()
    return radius, eta.flatten(), native_unit, unmatched


def probe_direction(model, config, embedding, masks, p_target, q_target, action, epoch, step, diagnostic, timing=nullcontext):
    """One student probe graph, native mean BCE and only input gradients.

    The ML R7 INCUMBENT kernel and VA A2 use the same random_probe, detached
    embedding, R7 trunk and gated-logit operation order. Keep that order even
    for mixed actions; the all-on endpoint is checked against INCUMBENT itself.
    """
    arm, width, dataset = config["arm"], config["non_domain_width"], config["dataset"]
    raw_norm, scale, random_unit = va.random_probe(config, embedding, epoch, step)
    base, protected = embedding[:, :width].detach(), embedding[:, width:].detach()
    delta = (config["xi"] * scale * random_unit).requires_grad_(True)
    b = torch.where(action, q_target, p_target)
    local_only = arm in ("B", "GB")
    matched = arm in ("L", "T")
    geometry = None
    production_vjps = 1 + int(matched)
    diagnostic_vjps = 0
    was_training = model.training
    try:
        model.eval()
        logits = va.forward_from_embedding(model, dataset, torch.cat((base + delta, protected), dim=1), masks)
        finite(logits, "student probe logits")

        def bce_gradient(target, retain):
            return torch.autograd.grad(F.binary_cross_entropy_with_logits(logits, target), delta,
                                       only_inputs=True, retain_graph=retain)[0].detach()

        primary = bce_gradient(p_target if local_only else b, retain=diagnostic or matched)
        selected = primary
        local = None
        if matched:
            local = bce_gradient(p_target, retain=diagnostic)
        elif local_only:
            local = primary
            if diagnostic:
                with timing():
                    selected = bce_gradient(b, retain=True)
                diagnostic_vjps += 1
        if diagnostic:
            with timing():
                local_output = (logits.detach().sigmoid() - p_target) / (2 * len(delta))
                hist_output = (action * (p_target - q_target)) / (2 * len(delta))

                def vjp(output, retain=True):
                    return torch.autograd.grad(logits, delta, grad_outputs=output, only_inputs=True,
                                               retain_graph=retain)[0].detach()

                local_component = vjp(local_output)
                hist_component = vjp(hist_output)
                local_parts = []
                hist_parts = []
                for t in range(2):
                    output = torch.zeros_like(local_output)
                    output[:, t] = local_output[:, t]
                    local_parts.append(vjp(output))
                    output = torch.zeros_like(hist_output)
                    output[:, t] = hist_output[:, t]
                    hist_parts.append(vjp(output, retain=t == 0))
                diagnostic_vjps += 6
                geometry = Geometry(masks, action, step, selected, local_component, hist_component,
                                    local_parts, hist_parts, local if local is not None else primary,
                                    counterfactual=local_only or matched)
    finally:
        model.train(was_training)
    finite(primary, "primary probe gradient")
    finite(selected, "selected history probe gradient")
    if matched:
        finite(local, "local probe gradient")
        gradient = local
        radius, target_eta, unit, unmatched = matched_radius(local, selected, scale, config["eps_rel"], action)
    else:
        gradient = primary
        norm = gradient.norm(dim=1, keepdim=True)
        unit = gradient / norm.clamp_min(1e-8)
        radius = (config["eps_rel"] * scale) * unit
        target_eta = (norm / norm.clamp_min(1e-8)).flatten()
        unmatched = torch.zeros_like(target_eta, dtype=torch.bool)
    # For B/GB the optional historical gradient belongs only to the diagnostic.
    selected_for_dose = primary if local_only else selected
    return Probe(va.Direction(raw_norm, scale, unit, gradient), radius, delta.detach(), target_eta,
                 selected_for_dose, unmatched, diagnostic_vjps, production_vjps, geometry)


def active_terms(model, teacher, config, x, y, masks, action, epoch, step, observe_clean,
                 diagnostic, diagnostics=None, capture=None):
    """Single active batch. ``observe_clean`` stages the pre-update observation.

    ``capture`` is an optional numerical-check callback; the training engine
    leaves it unset and never retains graph-bearing tensors.
    """
    dataset, width = config["dataset"], config["non_domain_width"]
    embedding = va.embed(model, dataset, x)
    finite(embedding, "supervised embedding")
    if dataset == va.p.KUAI:
        logits = va.r5.forward_from_embedding(model, embedding, masks)
    else:
        trunk, _ = va.r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
        logits = va.r7.logits_from_trunk(model, trunk, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(logits, y)
    finite(logits, "supervised logits")
    student_mode, teacher_mode = model.training, teacher.training
    try:
        model.eval()
        teacher.eval()
        with torch.no_grad():
            z_s = va.forward_from_embedding(model, dataset, embedding.detach(), masks)
            z_t = va.forward_clean_logits(teacher, dataset, x, masks)
            p_target = z_s.sigmoid()
            q_target = z_t.sigmoid()
            observe_clean(z_s, z_t)
    finally:
        model.train(student_mode)
        teacher.train(teacher_mode)
    timing = diagnostics.timed if diagnostics is not None else nullcontext
    probe = probe_direction(model, config, embedding, masks, p_target, q_target, action, epoch, step, diagnostic, timing)
    # Same operation order as VA. The protected slice comes from the original
    # embedding so it preserves both its bit pattern and its training gradient.
    perturbed = torch.cat((embedding[:, :width] + probe.radius, embedding[:, width:]), dim=1)
    if dataset == va.p.KUAI:
        with va.r5.isolated_dropout(embedding.device, config["seed"], epoch, step):
            adv = va.r5.forward_from_embedding(model, perturbed, masks)
    else:
        with va.r7._isolated_rng(perturbed.device, dataset, config["seed"], epoch, step, "vat_dropout"):
            h_adv = va.r7.trunk_from_embedding(model, perturbed, masks)
            adv = va.r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    history_target = torch.where(action, q_target, p_target)
    target = p_target if config["arm"] == "L" else history_target
    consistency = F.binary_cross_entropy_with_logits(adv, target)
    weight = va.consistency_weight(config, epoch)
    total = supervised + weight * consistency
    dose = va.dose_values(probe.radius, config["eps_rel"], probe.direction)
    terms = va.Terms(supervised, consistency, total, probe.direction.raw_norm, dose,
                     (adv.detach().sigmoid() - target).abs())
    if diagnostics is not None:
        with diagnostics.timed():
            diagnostics.add_dose(terms, masks, adv, target, weight, probe.selected_gradient.norm(dim=1),
                                 probe.target_eta, probe.unmatched)
        diagnostics.vjp_calls += probe.production_vjps + probe.diagnostic_vjps
        diagnostics.diagnostic_vjp_calls += probe.diagnostic_vjps
        if probe.geometry is not None:
            diagnostics.geometry.append(probe.geometry)
    if capture is not None:
        inner_target = p_target if config["arm"] in ("B", "GB") else history_target
        capture(dict(supervised_logits=logits, p=p_target, q=q_target, inner_target=inner_target,
                     outer_target=target, delta=probe.delta, gradient=probe.direction.gradient,
                     radius=probe.radius, perturbed=perturbed, embedding=embedding, adv_logits=adv))
    return terms


class Engine:
    """Batch-facing training API; source records are emitted after successful updates."""
    def __init__(self, config, device, source_path=None, action_path=None):
        self.config = config
        self.device = torch.device(device)
        arm = config["arm"]
        if arm not in ("P", "B", *SOURCE_ARMS):
            raise ValueError(f"Unknown Track-1 arm {arm}")
        if not config.get("config_hash"):
            raise ValueError("Missing configuration hash")
        if (arm in SOURCE_ARMS) != (source_path is not None):
            raise ValueError("Control requires a matched source action tape")
        self.reader = ActionReader(source_path, config) if source_path is not None else None
        self.writer = ActionWriter(action_path, config)
        self.policy = Policy(config["steps_per_epoch"], config["h"], config["rho_teacher"], config["signal"], self.device)
        self.epoch = 0
        self.active_epoch = False
        self.pending = None
        self.records = []
        self.diagnostics = None
        self.closed = False

    def begin_epoch(self, epoch):
        if self.closed or self.active_epoch or self.pending is not None or epoch != self.epoch + 1 or epoch > self.config["epochs"]:
            raise ValueError("Objective epoch is out of sequence")
        self.epoch = epoch
        self.active_epoch = True
        self.diagnostics = Diagnostics(self.config, self.device)

    def loss_terms(self, model, teacher, x, y, masks, epoch, step, row_ids, order_hash, domain_ids=None):
        if not self.active_epoch or epoch != self.epoch or self.pending is not None:
            raise ValueError("Objective batch without a matching open epoch/commit")
        if epoch <= 3:
            # Warmup is normally called directly by the native trainer.
            return va.loss_terms(model, teacher, self.config, x, y, masks, epoch, step)
        K = self.config["steps_per_epoch"]
        B = len(x)
        expected_B = self.config["tail_rows"] if step % K == 0 else self.config["batch_size"]
        if B != expected_B or len(row_ids) != B:
            raise ValueError("Batch geometry differs from registered profile")
        domains = x[:, -1].long()
        torch._assert_async((masks.sum(dim=0) == 1).all(), "Invalid domain membership")
        previous = self.policy.read_previous(epoch, step)
        own_action = self.policy.decide(previous)
        batch_digest = row_digest(row_ids)
        meta = dict(arm=self.config["arm"], config_hash=self.config["config_hash"],
                    source_config_hash=self.config.get("source_config_hash") or self.config["config_hash"],
                    profile=self.config["profile"], seed=self.config["seed"], h=self.config["h"],
                    signal=self.config["signal"], epoch=epoch, step=step, B=B,
                    order_hash=order_hash, batch_row_id_digest=batch_digest)
        if self.reader is None:
            u, a = previous.available, own_action
            eligibility, action = u[domains], a[domains]
            changed = torch.zeros_like(action)
            m_count = eligibility.sum(dim=1)
            h_count = action.sum(dim=1)
            possible = (m_count == 2) & (h_count == 1)
            for count in (1, 2):
                stratum = m_count == count
                maximum = torch.where(stratum, h_count, -1).max()
                minimum = torch.where(stratum, h_count, 3).min()
                possible |= stratum & (maximum > minimum)
            flippable = eligibility & possible[:, None]
            source = action
            cell_action = a
            # Only 15 scalars per committed step are buffered for the epoch.
            tape_values = torch.cat((masks.sum(dim=1), u.flatten(), a.flatten())).long()
        else:
            if domain_ids is None:
                if x.device.type != "cpu":
                    raise ValueError("CPU domain identities are required for private action shuffling")
                domain_ids = x[:, -1].detach().numpy()
            host_domains = domains_array(domain_ids, B)
            torch._assert_async((torch.from_numpy(host_domains).to(x.device, non_blocking=True) == domains).all(),
                                "CPU domain identities differ from native input")
            counts = np.bincount(host_domains, minlength=3).tolist()
            host_u, host_a = self.reader.take(epoch, step, B, order_hash, batch_digest, counts)
            assigned, audit = allocate(host_u, host_a, host_domains, self.config, epoch, step)
            flags = np.stack((assigned, audit["eligible"], audit["changed"], audit["flippable"], audit["source"]))
            action, eligibility, changed, flippable, source = torch.from_numpy(flags).to(x.device, non_blocking=True).unbind(0)
            cell_action = torch.as_tensor(host_a, device=x.device) if self.config["arm"] in ("L", "T") else None
            source_cell_action = self.reader.prefix
            modes = assigned[:, 0].astype(np.int64) * 2 + assigned[:, 1].astype(np.int64)
            meta.update(n_d=counts, u=host_u.flatten().astype(int).tolist(), a=host_a.flatten().astype(int).tolist(),
                        source_prefix_digest=source_cell_action, row_action_digest=sha256(assigned.tobytes()),
                        action_slots=int(assigned.sum()), row_modes=np.bincount(modes, minlength=4).tolist(),
                        eligible_slots=int(audit["eligible"].sum()),
                        changed_slots=int(audit["changed"].sum()), shuffle_eligible_slots=int(audit["flippable"].sum()),
                        changed_rows=int(audit["changed"].any(axis=1).sum()),
                        source_row_modes=np.bincount(audit["source"][:, 0].astype(int)*2 + audit["source"][:, 1], minlength=4).tolist())
            tape_values = None

        def observe(student_logits, teacher_logits):
            with self.diagnostics.timed():
                observation = self.policy.observe_clean(student_logits, teacher_logits, y, masks, domains, step)
                self.diagnostics.observe(previous, own_action, observation, y, masks, domains,
                                         student_logits, teacher_logits, action, eligibility, changed, flippable,
                                         source, cell_action)

        diagnostic = step % K in (0, 1)  # first and natural short tail
        terms = active_terms(model, teacher, self.config, x, y, masks, action, epoch, step, observe,
                             diagnostic, diagnostics=self.diagnostics)
        self.pending = (meta, tape_values)
        return terms

    def commit(self):
        if self.pending is None:
            if self.epoch <= 3:
                return
            raise ValueError("No objective batch to commit")
        self.policy.commit()
        self.records.append(self.pending)
        self.pending = None

    def _flush_actions(self):
        if not self.records:
            return
        if self.reader is None:
            rows = torch.stack([value for _, value in self.records]).cpu().tolist()
            for (meta, _), values in zip(self.records, rows, strict=True):
                n, u, a = values[:3], values[3:9], values[9:15]
                modes = [0, 0, 0, 0]
                slots = 0
                for domain, count in enumerate(n):
                    mode = 2*a[2*domain] + a[2*domain+1]
                    modes[mode] += count
                    slots += count * (a[2*domain]+a[2*domain+1])
                eligible = sum(n[d]*(u[2*d]+u[2*d+1]) for d in range(3))
                self.writer.append(dict(meta, n_d=n, u=u, a=a, row_modes=modes, action_slots=slots,
                                        eligible_slots=eligible))
        else:
            for meta, _ in self.records:
                self.writer.append(meta)
        self.records.clear()
        self.writer.flush()

    def end_epoch(self):
        if not self.active_epoch or self.pending is not None:
            raise ValueError("Objective epoch cannot end with uncommitted batch")
        if self.epoch >= 4 and self.policy.last_step != self.epoch * self.config["steps_per_epoch"]:
            raise ValueError("Objective epoch missing successful active updates")
        self._flush_actions()
        values = self.diagnostics.records()
        slots = values["action_slots"]
        arm = self.config["arm"]
        values.update(history_probe_slots=slots if arm in ("P", "G", "D", "L", "T") else 0,
                      history_direction_slots=slots if arm in ("P", "G", "D") else 0,
                      outer_history_slots=slots if arm != "L" else 0,
                      joint_history_slots=slots if arm in ("P", "G", "D") else 0,
                      action_prefix_digest=self.writer.prefix,
                      source_prefix_digest=self.reader.prefix if self.reader is not None else EMPTY_PREFIX,
                      active_rows=values["total_slots"] // 2,
                      consistency_weight=va.consistency_weight(self.config, self.epoch),
                      skipped_reason="native_supervised_warmup" if self.epoch <= 3 else None,
                      student_clean_forwards=values["active_batches"], teacher_clean_forwards=values["active_batches"],
                      probe_forwards=values["active_batches"], enhanced_forwards=values["active_batches"])
        self.active_epoch = False
        self.diagnostics = None
        return values

    def close(self, require_complete=False):
        if self.closed:
            return
        self.closed = True
        try:
            self._flush_actions()
            if require_complete:
                if (self.active_epoch or self.pending is not None or self.epoch != self.config["epochs"] or
                        self.writer.last_step != self.config["epochs"] * self.config["steps_per_epoch"]):
                    raise ValueError("Incomplete objective trajectory")
                if self.reader is not None:
                    self.reader.require_end()
        finally:
            self.writer.close()
            if self.reader is not None:
                self.reader.close()
