"""Stage 1.1 interventions on the fixed1 M3oE backbone."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline


class SemanticGate(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.domain_aug = nn.Sequential(nn.Linear(input_width, 64), nn.ReLU(), nn.Linear(64, 16))
        self.task_aug = nn.Sequential(nn.Linear(input_width, 64), nn.ReLU(), nn.Linear(64, 16))
        self.domain_anchor = nn.Embedding(3, 16)
        self.task_anchor = nn.Embedding(2, 16)
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(320, 256), nn.ReLU(), nn.Linear(256, 6))
            for _ in range(6)
        ])
        self.register_buffer("log_prior", (torch.tensor([.25, .25, .25, .25, 1., 1.]) / 3).log())

    def semantic_features(self, anchor_input):
        u = anchor_input.detach()
        return self.domain_aug(u), self.task_aug(u)

    def auxiliary_logits(self, domain_aug, task_aug):
        return domain_aug @ self.domain_anchor.weight.T, task_aug @ self.task_anchor.weight.T

    def weights(self, star, domain_ids, domain_aug, task_aug, task, domain):
        domain_anchor = self.domain_anchor.weight.detach()[domain_ids]
        task_anchor = self.task_anchor.weight.detach()[task].expand(len(star), -1)
        inputs = torch.cat((star.detach(), domain_aug, domain_anchor, task_aug, task_anchor), dim=1)
        logits = self.gates[3 * task + domain](inputs)
        return (logits + self.log_prior).softmax(dim=1)


class SemanticM3(baseline.views.MDMTRec):
    def anchor_features(self, embedding):
        return torch.cat([embedding[:, lo:hi] for lo, hi in self.perturb_slices], dim=1)

    @torch.no_grad()
    def lookup_anchor(self, x):
        return self.anchor_features(self.embedding(x, self.features, squeeze_dim=True))

    def star(self, input_emb, masks):
        skip = self.skip_conn(input_emb)
        emb = input_emb.new_zeros((len(input_emb), self.star_dim[1]))
        for mask, weight, bias in zip(masks, self.slot_weight, self.slot_bias, strict=True):
            output = input_emb @ (weight * self.shared_weight) + bias + self.shared_bias
            emb = torch.where(mask.unsqueeze(1), output, emb)
        return self.star_mlp(emb) + skip

    def forward(self, x, *, anchor=None, diagnostics=False):
        domain_ids = x[-1].long()
        masks = [domain_ids == d for d in range(self.domain_num)]
        input_emb = self.embedding(x, self.features, squeeze_dim=True)
        star = self.star(input_emb, masks)

        if anchor is None:
            anchor = self.anchor_features(input_emb.detach())
        domain_aug, task_aug = self.gate.semantic_features(anchor)
        domain_logits, task_logits = self.gate.auxiliary_logits(domain_aug, task_aug)
        shared = [expert(star) for expert in self.expert]
        domains = [expert(star) for expert in self.domain_expert]
        tasks = [expert(star) for expert in self.task_expert]

        probabilities, weights_by_task = [], []
        for t, task in enumerate(tasks):
            prediction = star.new_zeros(len(star))
            if diagnostics:
                selected_weights = star.new_zeros((len(star), 6))
            for d, domain in enumerate(domains):
                weight = self.gate.weights(star, domain_ids, domain_aug, task_aug, t, d)
                expert_outputs = torch.stack([*shared, domain, task], dim=1)
                fused = 3 * torch.bmm(weight.unsqueeze(1), expert_outputs).squeeze(1)
                value = self.tower[3 * t + d](fused).squeeze(1).sigmoid()
                prediction = torch.where(masks[d], value, prediction)
                if diagnostics:
                    selected_weights = torch.where(masks[d].unsqueeze(1), weight, selected_weights)
            probabilities.append(prediction)
            if diagnostics:
                weights_by_task.append(selected_weights)
        return (torch.stack(probabilities, dim=1), domain_logits, task_logits,
                torch.stack(weights_by_task, dim=1) if diagnostics else None)


def install_semantic_gate(model):
    width = sum(hi - lo for lo, hi in model.perturb_slices)
    if width != 528 or (len(model.expert), len(model.domain_expert),
                        len(model.task_expert), len(model.tower)) != (4, 3, 2, 6):
        raise ValueError("Unexpected KuaiRand fixed1 routing architecture")
    # Match the CPU training RNG position left by native fixed1 initialization.
    with torch.random.fork_rng(devices=[]):
        model.gate = SemanticGate(width)
    model.__class__ = SemanticM3
    if sum(p.numel() for p in model.parameters()) != 2180266:
        raise ValueError("Unexpected semantic M3oE parameter count")


def row_noise(row_ids, seed, epoch, fields):
    noise = np.empty((len(row_ids), fields, 16), dtype=np.float32)
    for i, row in enumerate(row_ids):
        key = np.random.SeedSequence([seed, 1, epoch, int(row)])
        rng = np.random.Generator(np.random.PCG64(key))
        noise[i] = rng.standard_normal((fields, 16), dtype=np.float32)
    return noise


def replacement_loss(clean, indices, augmented, mix):
    clean_d0 = clean.index_select(0, indices).sum()
    view_d0 = augmented.sum()
    loss = (clean.sum() + mix * (view_d0 - clean_d0)) / clean.numel()
    return loss, clean_d0, view_d0


def gaussian_objective(model, x, y, row_ids, d0_indices, *, seed, epoch, step,
                       kappa, mix, trace=False):
    predictions = model(x.T)
    if not len(d0_indices) or not kappa or not mix:
        natural = F.binary_cross_entropy(predictions, y)
        return {"loss": natural, "predictive": natural, "clean_predictive": natural,
                "perturbation_weighted": natural.new_zeros(())}, None, None

    clean = F.binary_cross_entropy(predictions, y, reduction="none")
    selected_ids = row_ids[d0_indices]
    noise = row_noise(selected_ids, seed, epoch, len(model.perturb_slices))
    view = dict(family="gaussian", noise=torch.as_tensor(noise, device=x.device))
    indices = torch.as_tensor(d0_indices, device=x.device)
    key = f"scheme1|kuairand|{seed}|{epoch}|{step}|gd0-view-dropout"
    dropout_seed = baseline.views.derive_seed(key)
    cuda_devices = [x.device.index] if x.is_cuda else []
    with torch.random.fork_rng(devices=cuda_devices):
        generator = (torch.cuda.default_generators[x.device.index] if x.is_cuda
                     else torch.random.default_generator)
        generator.manual_seed(dropout_seed)
        prediction = model(x.index_select(0, indices).T, view=view, kappa=kappa)
    augmented = F.binary_cross_entropy(prediction, y.index_select(0, indices), reduction="none")
    loss, clean_d0, view_d0 = replacement_loss(clean, indices, augmented, mix)
    trace_info = None
    if trace:
        trace_info = dict(rows=len(selected_ids), row_ids_hash=baseline.bytes_sha(selected_ids),
                          noise_hash=baseline.bytes_sha(noise),
                          noise_mean=float(noise.mean(dtype=np.float64)),
                          noise_sd=float(noise.std(dtype=np.float64)),
                          dropout_key=key, dropout_seed=dropout_seed)
    return dict(loss=loss, predictive=loss, clean_predictive=clean.mean(),
                perturbation_weighted=mix * (view_d0 - clean_d0) / clean.numel()), (
                    clean_d0.detach(), view_d0.detach()), trace_info


def routed_forward(model, shadow_model, x, anchor_source, *, diagnostics=False):
    # Fast evaluation supplies the readout's own lookup implicitly via model(x).
    anchor = shadow_model.lookup_anchor(x) if anchor_source == "ema_fast" and model is not shadow_model else None
    return model(x, anchor=anchor, diagnostics=diagnostics)


def routed_objective(model, shadow_model, x, y, config):
    prediction, domain_logits, task_logits, _ = routed_forward(model, shadow_model, x.T, config["anchor_source"])
    predictive = F.binary_cross_entropy(prediction, y)
    domain_aux = F.cross_entropy(domain_logits, x[:, -1].long())
    task_aux = sum(F.binary_cross_entropy_with_logits(task_logits[:, t], y[:, t]) for t in range(2))
    weighted_domain = config["lambda_d"] * domain_aux
    weighted_task = config["lambda_t"] * task_aux
    return dict(loss=predictive + weighted_domain + weighted_task, predictive=predictive,
                domain_aux=domain_aux, task_aux=task_aux,
                domain_aux_weighted=weighted_domain, task_aux_weighted=weighted_task)
