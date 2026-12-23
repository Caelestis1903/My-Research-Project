"""Native A2 outer loss with a detached intervention at its radius addition."""
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .provenance import p, native
from . import history as history_module
from .directions import transform


def _time(diagnostics, name):
    return diagnostics.time(name) if diagnostics is not None else nullcontext()


@dataclass
class Terms:
    supervised: torch.Tensor
    consistency: torch.Tensor
    total: torch.Tensor
    embedding_norm: torch.Tensor
    radius: torch.Tensor
    lengths: torch.Tensor
    native_lengths: torch.Tensor
    p_target: torch.Tensor
    gradient: torch.Tensor
    r0: torch.Tensor
    embedding: torch.Tensor
    perturbed: torch.Tensor
    logits: torch.Tensor
    adv: torch.Tensor
    geometry: object
    visit: history_module.VisitInfo
    pending_x: torch.Tensor | None
    pending_n: torch.Tensor | None
    model: object
    x: torch.Tensor
    config: dict
    step: int
    history: history_module.History
    diagnostics: object
    committed: bool = False

    @torch.no_grad()
    def commit(self):
        """Commit only after the caller completed Adam and both EMA updates."""
        if self.committed:
            raise RuntimeError("T4 step already committed")
        displacement = None
        if self.pending_x is not None and self.history.backup:
            with _time(self.diagnostics, "post_lookup"):
                width = self.config["non_domain_width"]
                post = native.embed(self.model, self.config["dataset"], self.x)[:, :width]
                displacement = (post - self.embedding.detach()[:, :width]).reshape(len(post), -1, 16).mean(dim=0)
        with _time(self.diagnostics, "history_commit"):
            arrivals = self.history.commit(self.visit, self.pending_x, self.pending_n, displacement, step=self.step)
        if self.diagnostics is not None:
            with _time(self.diagnostics, "diagnostic"):
                self.diagnostics.committed(self.history, arrivals, self.step, self.pending_n, self.pending_x)
        self.committed = True


def prepare(model, shadows, config, x, y, masks, epoch, step, batch, history, diagnostics,
            *, length=None, off=False):
    """Prepare one E4–50 active batch using only previously committed history."""
    if config["mechanism"] != "A2" or not 4 <= epoch <= 50:
        raise ValueError("T4 active preparation requires the A2 anchor in E4–50")
    dataset = config["dataset"]
    width = config["non_domain_width"]
    weight = native.consistency_weight(config, epoch)
    history.verify_mapping(model)
    # Exact native train-mode supervised path, including the ML trunk option.
    embedding = native.embed(model, dataset, x)
    if dataset == p.KUAI:
        logits = native.r5.forward_from_embedding(model, embedding, masks)
    else:
        h_sup, _ = native.r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
        logits = native.r7.logits_from_trunk(model, h_sup, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(logits, y)
    p_target = native.clean_student_target(model, dataset, embedding, masks)
    # For A2 the estimator is always the student and q_target is absent.
    direction = native.probe_direction(model, None, config, embedding, masks,
                                       p_target, None, epoch, step)
    native_perturbed, r0 = native.perturb(embedding, width, config["eps_rel"], direction)
    with torch.no_grad(), _time(diagnostics, "lookup"):
        visit = history.lookup(x)
        fast = native.embed(shadows.fast.model, dataset, x)[:, :width]
        h = embedding.detach()[:, :width] - fast
    domains = x[:, -1].long()
    with _time(diagnostics, "geometry"):
        geometry = transform(config, epoch, step, r0.detach(), direction.gradient, embedding.detach()[:, :width],
                             h, visit.counts, visit.mapped, domains, history, length=length, off=off)
    radius = geometry.radius
    if off and config["t4_arm"] != "L":
        perturbed = native_perturbed
    else:
        perturbed = torch.cat((embedding[:, :width] + radius, embedding[:, width:]), dim=1)
    del native_perturbed, h, fast
    torch._assert_async((perturbed.detach()[:, width:] == embedding.detach()[:, width:]).all(),
                        "T4 protected slice changed")
    # Match the native isolated Dropout streams and forward call order exactly.
    if dataset == p.KUAI:
        with native.r5.isolated_dropout(embedding.device, config["seed"], epoch, step):
            adv = native.r5.forward_from_embedding(model, perturbed, masks)
    else:
        with native.r7._isolated_rng(perturbed.device, dataset, config["seed"], epoch, step, "vat_dropout"):
            h_adv = native.r7.trunk_from_embedding(model, perturbed, masks)
            adv = native.r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    consistency = F.binary_cross_entropy_with_logits(adv, p_target)
    total = supervised + weight * consistency
    torch._assert_async(torch.isfinite(total.detach()) & torch.isfinite(embedding.detach()).all()
                        & torch.isfinite(p_target).all() & torch.isfinite(logits.detach()).all()
                        & torch.isfinite(adv.detach()).all() & torch.isfinite(perturbed.detach()).all(),
                        "Non-finite T4 training terms")
    pending_x = pending_n = None
    if history.sampled(batch):
        with _time(diagnostics, "source_vjp"):
            pending_x, pending_n = history_module.source_vjp(logits, y, embedding, masks, width)
            torch._assert_async(torch.isfinite(pending_x).all(), "Non-finite T4 pending summary")
    if diagnostics is not None:
        with _time(diagnostics, "diagnostic"):
            diagnostics.add(geometry=geometry, visit=visit, history=history, masks=masks, domains=domains,
                            embedding=embedding, perturbed=perturbed, gradient=direction.gradient,
                            scale=direction.scale, logits=logits, y=y, p_target=p_target, adv=adv, weight=weight,
                            step=step)
    return Terms(supervised, consistency, total, direction.raw_norm, radius, geometry.actual_length,
                 geometry.native_length, p_target, direction.gradient, r0.detach(), embedding, perturbed,
                 logits, adv, geometry, visit, pending_x, pending_n, model, x, config, step, history, diagnostics)
