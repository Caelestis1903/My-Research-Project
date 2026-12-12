"""One-time baseline backends using the frozen M3 fixed1 and EXP068 model sources."""

import json
from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .model_api import ModelOutput

M3 = "BASE_M3_WD"
HYPERGATE = "BASE_HYPERGATE_WD"
SUPPORTED_ARMS = (M3, HYPERGATE)
_REPO = Path(__file__).resolve().parents[3]
_LOCK_PATH = Path(__file__).with_name("baseline_lock.json").resolve()


@lru_cache(maxsize=1)
def SOURCE_HASHES():
    lock = json.loads(_LOCK_PATH.read_text())
    recstudio = lock["recstudio"]
    paths = {_REPO / name: sha for name, sha in lock["historical_source_files"].items()}
    paths.update({Path(recstudio["root"]) / name: sha for name, sha in recstudio["files"].items()})
    for path, expected in paths.items():
        if path.resolve() != path:
            raise ValueError(f"Baseline source is outside its locked path: {path}")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Baseline source digest changed: {path}")
    with _LOCK_PATH.open("rb") as stream:
        paths[_LOCK_PATH] = file_digest(stream, "sha256").hexdigest()
    return {str(path): sha for path, sha in paths.items()}


def _build_m3(dataset_spec, dropout):
    from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.model import make_model

    schema = SimpleNamespace(**dataset_spec)
    fields = [name for name in schema.sparse_columns if name != schema.domain_column]
    model = make_model(SimpleNamespace(features=schema), {"perturbable_sparse_fields": fields})
    for expert in (*model.expert, *model.domain_expert, *model.task_expert):
        expert.domain_specific.append(nn.Dropout(dropout))
    for tower in model.tower:
        layers = list(tower.named_children())
        tower._modules.clear()
        for name, layer in layers:
            tower.add_module(name, layer)
            if isinstance(layer, nn.ReLU):
                tower.add_module("dropout", nn.Dropout(dropout))
    return model


def _hypergate_config(cfg):
    mapped = {
        "embed_dim": cfg["embedding_dim"],
        "enable_embedding_gate": cfg["gates"]["embedding"],
        "enable_biasing_gate": cfg["gates"]["expert_bias"],
        "enable_fusion_gate": cfg["gates"]["fusion"],
        "gate_input_type": cfg["gate_input_type"],
        "aug_embed_dim": cfg["aug_dim"],
        "aug_layers": cfg["aug_dims"],
        "aug_dropout": cfg["aug_dropout"],
        "lambda_d": cfg["lambda_domain"],
        "lambda_t": cfg["lambda_task"],
        "num_experts": cfg["expert_num"],
    }
    for name in ("expert", "gate", "tower"):
        mapped.update({
            f"{name}_mlp_layer": cfg[f"{name}_dims"],
            f"{name}_activation": cfg["activation"],
            f"{name}_dropout": cfg["dropout"],
            f"{name}_batch_norm": cfg["batch_norm"],
        })
    return mapped


def _build_hypergate(dataset_spec, mapped, source_root):
    from experiments.kuairand_diagnosis_20261205._hypergate import TASK_FIELDS, HyperGateAdapter

    class ValidatedHyperGate(HyperGateAdapter):
        def _batch(self, x, domain=None, labels=None):
            # The frozen loader validates each value before transfer to the device.
            tokens = x.long().unbind(dim=1)
            d = tokens[self.domain_index] if domain is None else domain
            batch = {
                name: x[:, j] if name in self.dense else tokens[j]
                for j, name in enumerate(self.columns)
            }
            batch[self.schema["domain_column"]] = d + 1
            labels = x.new_zeros((len(x), 2)) if labels is None else labels
            batch.update(zip(TASK_FIELDS, labels.unbind(dim=1)))
            return batch, d

    return ValidatedHyperGate(dataset_spec, mapped, source_root)


def build_model(dataset_spec, scheme_config, seed, device):
    arm = scheme_config["arm"]
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unknown baseline arm: {arm}")
    SOURCE_HASHES()
    from experiments.kuairand_diagnosis_20261205.provenance import LOCK, RECSTUDIO

    cfg = LOCK["exp068_hypergate"]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        if arm == M3:
            model = _build_m3(dataset_spec, cfg["dropout"])
        else:
            model = _build_hypergate(dataset_spec, _hypergate_config(cfg), RECSTUDIO)
    model.baseline_arm = arm
    return model.to(device)


def _m3_logits(model, batch):
    outputs = []

    def capture(_module, _inputs, output):
        outputs.append(output.squeeze(1))

    with ExitStack() as hooks:
        for tower in model.tower:
            hooks.enter_context(tower[-1].register_forward_hook(capture))
        model(batch.x.T)
    logits = torch.stack(outputs, dim=1).view(-1, model.task_num, model.domain_num)
    domain = batch.domain[:, None, None].expand(-1, model.task_num, 1)
    return logits.gather(2, domain).squeeze(2)


def _masked_bce(logits, labels, valid):
    targets = torch.where(valid, labels, 0.0)
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return torch.where(valid, losses, 0.0).sum() / valid.sum().clamp_min(1)


def _hypergate_logits(model, batch, training):
    if not training:
        return model(batch.x, batch.domain), {}

    task_features = []

    def capture(_module, _inputs, output):
        task_features.append(output)

    # Compute the masked task loss from the native activation captured during the predictor call.
    core = model.network
    with core.task_aug_module.register_forward_hook(capture):
        logits, terms = model._forward_terms(batch.x, batch.domain)
    anchors = core.task_anchor_embedding.weight
    task_aux = sum(
        _masked_bce(task_features[0] @ anchors[t], batch.y[:, t], batch.valid_mask[:, t])
        for t in range(batch.y.shape[1])
    )
    return logits, {
        "domain_aux": terms["domain_aux"],
        "task_aux": task_aux * model.config["lambda_t"],
    }


def forward_batch(model, batch, *, training):
    if model.baseline_arm == M3:
        logits, aux = _m3_logits(model, batch), {}
    else:
        logits, aux = _hypergate_logits(model, batch, training)
    return ModelOutput(logits=torch.where(batch.valid_mask, logits, 0.0), aux=aux, diagnostics={})


def compute_loss(output, batch, model, loss_config, step_context):
    if model.baseline_arm == M3:
        predictive = _masked_bce(output.logits, batch.y, batch.valid_mask)
    else:
        predictive = sum(
            _masked_bce(output.logits[:, t], batch.y[:, t], batch.valid_mask[:, t])
            for t in range(batch.y.shape[1])
        )
    loss = predictive
    if output.aux:
        loss = loss + output.aux["domain_aux"] + output.aux["task_aux"]
    return loss, {"predictive": predictive.detach(), **{
        name: value.detach() for name, value in output.aux.items()
    }}


def build_optimizer(model, optimizer_config):
    return torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=optimizer_config["lr"], betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"], weight_decay=optimizer_config["weight_decay"],
    )


def post_optimizer_step(model, optimizer, step_context):
    pass


def collect_diagnostics(model, output, batch, loss_parts, epoch):
    return {}
