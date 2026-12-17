"""Fixed1 replay kernels and shared Validation/Test inference."""

from contextlib import ExitStack
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from . import provenance as p
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_dsmh_cross_r7_20261215 import models as r7
from experiments.m3oe_havat_r5_20261215 import models as r5


def build_model(bundle, config):
    dataset = config["dataset"]
    if config["arm"] == p.A00:
        model = r7.views.make_model(bundle, p.r7.source_config()["datasets"][dataset])
        model.non_domain_width = p.NONDOMAIN_DIM[dataset]
    else:
        profile = p.r7.DS_MH if dataset == p.KUAI else p.r7.INCUMBENT
        model = r7.build_model(bundle, dataset, profile, config["seed"])
    width = p.NONDOMAIN_DIM[dataset]
    p.require(tuple(model.field_slices["domain_indicator"]) == (width, width + 16)
              and sorted(model.perturb_slices) == [(i, i + 16) for i in range(0, width, 16)]
              and model.input_dim == width + (16 if dataset == p.KUAI else 17)
              and sum(t.numel() for t in model.parameters()) == p.PARAM_COUNTS[dataset],
              f"Unexpected fixed1 layout: {dataset}")
    return model


def initialize(bundle, config, device):
    baseline.setup(config["seed"], baseline.A1, device)
    return build_model(bundle, config).to(device)


class Shadows:
    def __init__(self, model, config):
        self.fast = baseline.Shadow(model, config["rho_fast"])
        self.teacher = baseline.Shadow(model, config["rho_teacher"])
        self.slow = baseline.Shadow(model, config["rho_slow"])
        for shadow in (self.fast, self.teacher, self.slow):
            shadow.model.eval()

    def update(self):
        self.fast.update()
        self.teacher.update()
        self.slow.update()

    def readouts(self, model):
        return {p.ONLINE: model, p.FAST: self.fast.model, p.TEACHER: self.teacher.model, p.SLOW: self.slow.model}


def consistency_weight(config, epoch):
    ramp = min(1.0, max(0.0, (epoch - 3) / 6.0))
    return config["lambda_max"] * ramp


class Terms(NamedTuple):
    supervised: torch.Tensor
    vat: torch.Tensor | None
    total: torch.Tensor
    embedding_norm: torch.Tensor
    gradient_nonzero: torch.Tensor | None
    difference: torch.Tensor | None


def loss_terms(model, teacher, config, x, y, masks, epoch, step):
    """Use the R5 and 7R probe streams and tensor operation order."""
    seed = config["seed"]
    weight = consistency_weight(config, epoch)
    if config["dataset"] == p.KUAI:
        if config["eps_rel"] != r5.EPS_REL or config["lambda_max"] != 1.0:
            raise ValueError("The registered KuaiRand arms may change the teacher rate only")
        result = r5.objective(model, teacher, x, y, masks, weight, seed=seed, epoch=epoch, step=step)
        return Terms(result.supervised, result.vat, result.loss, result.raw_norm.flatten(),
                     result.gradient_nonzero, result.abs_difference)

    # R7 training uses routed BCEWithLogits, including the three warmup epochs.
    embedding = r7.embed(model, x)
    h, _ = r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
    z_clean = r7.logits_from_trunk(model, h, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(z_clean, y)
    width = config["non_domain_width"]
    if not weight:
        return Terms(supervised, None, supervised, embedding[:, :width].detach().norm(dim=1), None, None)

    with torch.no_grad():
        teacher.eval()
        target = r7.forward_clean_logits(teacher, x, masks).sigmoid()
    rng = dict(dataset=p.ML, seed=seed, epoch=epoch, step=step)
    direction = r7.vat_direction(model, embedding, masks, target, arm=p.r7.INCUMBENT, **rng)
    moved = embedding[:, :width] + (config["eps_rel"] * direction.emb_scale) * direction.emb_adversarial
    perturbed = torch.cat((moved, embedding[:, width:]), dim=1)
    with r7._isolated_rng(perturbed.device, stream="vat_dropout", **rng):
        h_adv = r7.trunk_from_embedding(model, perturbed, masks)
        z_adv = r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    vat = F.binary_cross_entropy_with_logits(z_adv, target)
    return Terms(supervised, vat, supervised + weight * vat, direction.emb_norm,
                 direction.emb_gradient.ne(0).any(dim=1), (z_adv.detach().sigmoid() - target).abs())


def eval_kernel(dataset, epoch):
    return "native_clean" if dataset == p.KUAI and epoch <= 3 else "forward_clean_logits"


def forward_clean_logits(model, dataset, x, masks):
    if dataset == p.KUAI:
        return r5.forward_clean_logits(model, x, masks)
    return r7.forward_clean_logits(model, x, masks)


def _native_with_logits(model, x, masks):
    """Read both native probabilities and their underlying tower logits from one forward."""
    towers = []

    def capture(_layer, _args, output):
        towers.append(output.squeeze(1))

    with ExitStack() as stack:
        for tower in model.tower:
            stack.enter_context(tower.register_forward_hook(capture))
        probabilities = model(x.T)
    p.require(len(towers) == 6, "Unexpected native tower count")
    logits = torch.zeros_like(probabilities)
    for task in range(2):
        for domain in range(3):
            logits[:, task] = torch.where(masks[domain], towers[task * 3 + domain], logits[:, task])
    return probabilities, logits


def _probabilities(model, dataset, kernel, x, masks, logits_required=False):
    if kernel == "native_clean":
        if logits_required:
            return _native_with_logits(model, x, masks)
        return model(x.T), None
    logits = forward_clean_logits(model, dataset, x, masks)
    return logits.sigmoid(), logits


def metrics(y, predictions, domains):
    values = baseline.metrics(y, np.concatenate(predictions), domains)
    for cell in p.CELLS:
        values[f"{cell}_n"] = values.pop(f"{cell}_count")
        values[f"{cell}_positives"] = values.pop(f"{cell}_positive")
    p.require(all(value is not None and np.isfinite(value) for value in values.values()),
              "Evaluation requires finite metrics for all six cells")
    return values


@torch.inference_mode()
def evaluate(evaluators, dataset, epoch, x_values, y_values, batch_size, device, readouts=p.READOUTS):
    """Use the selected epoch's Validation forward for any supplied population."""
    kernel = eval_kernel(dataset, epoch)
    include_mh = p.MH in readouts
    modes = {name: model.training for name, model in evaluators.items()}
    predictions = {name: [] for name in readouts}
    for model in evaluators.values():
        model.eval()
    try:
        for offset in range(0, len(y_values), batch_size):
            x = torch.as_tensor(x_values[offset:offset + batch_size].copy(), device=device)
            masks = r7.membership(x[:, -1])
            logits = {}
            for name, model in evaluators.items():
                probability, z = _probabilities(model, dataset, kernel, x, masks,
                                                 include_mh and name in (p.FAST, p.SLOW))
                if name in predictions:
                    predictions[name].append(probability.cpu().numpy())
                if z is not None:
                    logits[name] = z
            if include_mh:
                probability = (0.5 * (logits[p.FAST] + logits[p.SLOW])).sigmoid()
                predictions[p.MH].append(probability.cpu().numpy())
    finally:
        for name, model in evaluators.items():
            model.train(modes[name])
    return {name: metrics(y_values, values, x_values[:, -1]) for name, values in predictions.items()}
