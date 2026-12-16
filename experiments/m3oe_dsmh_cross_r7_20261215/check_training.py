"""Verify Round 7 training paths on real seed-2022 inputs and frozen WD receipts."""

import argparse
import json
import math
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as p

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.m3oe_dsmh_cross_r7_20261215 import models, worker
from experiments.kuairand_diagnosis_20261205 import train as baseline

SEED = 2022
ACTIVE_EPOCH = 4
SESSION_LIMIT_MIB = 8192
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle"}
CONTROL_ROOTS = (p.REPO, Path("/home/xzf/Code/phase0-3_tvg_rm_20261116"))
CONTROL_DIRS = (
    Path("."), Path("artifacts") / p.HERE.name, p.REPORT.relative_to(p.REPO),
    Path("research_reports") / p.HERE.name, p.HERE.relative_to(p.REPO),
    p.INSTANCE.relative_to(p.REPO), p.ROUND.relative_to(p.REPO),
    (p.ROUND / "artifacts").relative_to(p.REPO),
)


def emit(check, **result):
    print(json.dumps(dict(check=check, **result), allow_nan=False), flush=True)


def ensure_running():
    for root in CONTROL_ROOTS:
        for directory in CONTROL_DIRS:
            for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT"):
                path = root / directory / marker
                if path.exists():
                    raise RuntimeError(f"Stop control is active at {path}")


def smi(fields):
    output = subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=8,
    )
    return [line.split(", ") for line in output.splitlines() if line]


class ResourceMonitor:
    """Observe the single admitted CUDA debug process through its atomic checks."""

    def __init__(self, uuid):
        self.uuid = uuid
        self.pid = str(os.getpid())
        self.done = Event()
        self.failure = None
        self.peak = 0
        self.thread = Thread(target=self.poll, name="r7-check-resource-monitor")

    def sample(self):
        fields = next(row[1:] for row in smi(
            "--query-gpu=uuid,memory.used,memory.total,power.draw,power.limit"
        ) if row[0] == self.uuid)
        gpu_used, gpu_total, power, limit = map(float, fields)
        ram = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemAvailable", "MemTotal"):
                ram[key] = int(value.split()[0])
        process_mib = sum(int(resident) for card, pid, resident in smi(
            "--query-compute-apps=gpu_uuid,pid,used_memory"
        ) if card == self.uuid and pid == self.pid)
        return dict(
            gpu_uuid=self.uuid, pid=int(self.pid), gpu_memory_used_mib=gpu_used,
            gpu_memory_total_mib=gpu_total, gpu_power_draw_w=power, gpu_power_limit_w=limit,
            host_ram_fraction=1 - ram["MemAvailable"] / ram["MemTotal"],
            session_process_residency_mib=process_mib,
        )

    def admit(self):
        ensure_running()
        sample = self.sample()
        emit("admission", **sample)
        assert sample["gpu_memory_used_mib"] < .85 * sample["gpu_memory_total_mib"]
        assert sample["gpu_power_draw_w"] < .85 * sample["gpu_power_limit_w"]
        assert sample["host_ram_fraction"] < .90
        assert sample["session_process_residency_mib"] <= SESSION_LIMIT_MIB

    def observe(self):
        ensure_running()
        sample = self.sample()
        process_mib = sample["session_process_residency_mib"]
        self.peak = max(self.peak, process_mib)
        if process_mib > SESSION_LIMIT_MIB or sample["host_ram_fraction"] >= .90:
            emit("resource_limit", **sample)
            raise RuntimeError("R7 CUDA debug exceeded its resource limits")
        return sample

    def poll(self):
        while not self.done.wait(4):
            try:
                self.observe()
            except Exception as exc:
                self.failure = exc
                return

    def checkpoint(self, device):
        if self.failure is not None:
            raise RuntimeError("The debug resource monitor stopped") from self.failure
        torch.cuda.synchronize(device)
        sample = self.observe()
        assert 0 < sample["session_process_residency_mib"] <= SESSION_LIMIT_MIB
        return sample | dict(peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))

    def __enter__(self):
        self.admit()
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.done.set()
        self.thread.join()


def check_no_weights():
    for root in (p.HERE, p.REPORT):
        for directory, children, files in os.walk(root):
            children[:] = [name for name in children if name != "test"]
            assert not [name for name in files if Path(name).suffix.lower() in WEIGHT_SUFFIXES], directory


def check_churn(dataset, data_root, audited_opens):
    root = data_root.resolve()
    before = len(audited_opens)
    bundle = p.load_inputs(dataset, data_root, train_only=True)
    assert bundle.val_x is None and bundle.val_y is None and bundle.val_row_ids is None
    churn = p.train_churn(dataset, bundle.train_x, bundle.features)
    data_opens = {
        str(path.relative_to(root)) for path in audited_opens[before:] if path.is_relative_to(root)
    }
    cache = f"train_validation_inputs/{dataset}"
    assert {f"{cache}/train_{name}.npy" for name in ("x", "y", "row_ids")} <= data_opens
    assert data_opens <= {
        "DATA_MANIFEST.json", f"{cache}/features.json",
        *(f"{cache}/train_{name}.npy" for name in ("x", "y", "row_ids")),
    }, data_opens
    x = bundle.train_x
    split = 4 * len(x) // 5
    fields = set(range(33)) if dataset == p.KUAI else {0, 1, 2, 4, 5, 6}
    assert {record["column"] for record in churn} == fields and len(churn) == len(fields)
    for record in churn:
        column = record["column"]
        unseen = int(np.count_nonzero(~np.isin(x[split:, column], np.unique(x[:split, column]))))
        c = unseen / (len(x) - split)
        expected = (min(.25, .25 * c), min(.60, .75 * c)) if c >= .02 else (0., 0.)
        assert record["unseen_rows"] == unseen and record["late_rows"] == len(x) - split
        assert record["c"] == c and (record["p_sup"], record["p_aux"]) == expected
    if dataset == p.KUAI:
        assert max(record["unseen_rows"] for record in churn) == 147
        assert all(record["late_rows"] == 401_227 for record in churn)
        assert not any(record["p_sup"] or record["p_aux"] for record in churn)
    else:
        by_field = {record["field"]: record for record in churn if record["p_sup"]}
        assert {name: (row["column"], row["unseen_rows"], row["late_rows"]) for name, row in by_field.items()} == {
            "user_id": (0, 126_676, 160_034), "zip": (5, 55_364, 160_034),
        }
    emit("train_only_churn", dataset=dataset, data_files=sorted(data_opens), fields=churn)
    return churn


def build(bundle, dataset, arm, churn, device):
    config = worker.configuration(argparse.Namespace(dataset=dataset, arm=arm, seed=SEED), churn)
    model = worker.initialize_model(bundle, dataset, arm, SEED, device)
    params = tuple(model.parameters())
    optimizer = baseline.make_optimizer(model, config)
    shadows = worker.DualShadow(model, config)
    count = sum(param.numel() for param in params)
    assert count == {
        (p.KUAI, p.DS_MH): 1_614_254,
        (p.KUAI, p.CROSS): 1_789_694,
        (p.ML, p.INCUMBENT): 773_470,
        (p.ML, p.DS_MH): 773_470,
        (p.ML, p.CROSS): 809_374,
    }[dataset, arm]
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group, = optimizer.param_groups
    decay = 1e-5 if dataset == p.KUAI else 1e-4
    assert (group["lr"], group["weight_decay"], group["betas"], group["eps"]) == (.001, decay, (.9, .999), 1e-8)
    assert not group["decoupled_weight_decay"] and not group["amsgrad"]
    assert tuple(map(id, group["params"])) == tuple(map(id, params))
    assert model.input_dim == (544 if dataset == p.KUAI else 113)
    width = 528 if dataset == p.KUAI else 96
    assert sorted(map(tuple, model.perturb_slices)) == [(i, i + 16) for i in range(0, width, 16)]
    assert tuple(model.field_slices["domain_indicator"]) == (width, width + 16)
    assert config["batch_size"] == 1024 and config["eval_batch_size"] == 40960 and config["epochs"] == 50
    rho = (.999, .9995) if arm == p.INCUMBENT else tuple(
        .5 ** (1 / (tau * (1960 if dataset == p.KUAI else 782))) for tau in (.5, 2.5)
    )
    assert (shadows.fast.rho, shadows.teacher.rho) == rho
    dropout = [module for module in model.modules() if isinstance(module, nn.Dropout)]
    assert len(dropout) == (16 if arm == p.CROSS else 15) and all(layer.p == .30 for layer in dropout)
    assert all(param.requires_grad and param.dtype == torch.float32 for param in params)
    for student, fast, teacher in zip(params, shadows.fast.model.parameters(), shadows.teacher.model.parameters(),
                                      strict=True):
        assert len({param.data_ptr() for param in (student, fast, teacher)}) == 3
        assert torch.equal(student, fast) and torch.equal(student, teacher)
        assert not fast.requires_grad and not teacher.requires_grad
    assert str(torch.backends.cuda.matmul.fp32_precision) == "ieee"
    assert str(torch.backends.cudnn.conv.fp32_precision) == "ieee"
    init_hash = baseline.state_digest(model.state_dict())
    base_hash = baseline.state_digest(models.base_state_dict(model))
    assert (init_hash == base_hash) == (arm != p.CROSS)
    emit("initialization", dataset=dataset, arm=arm, parameters=count, tensor_count=len(params),
         init_hash=init_hash, base_init_hash=base_hash, rho=rho, decay=decay, dropout_count=len(dropout))
    return config, model, optimizer, shadows, base_hash


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device))


def same_rng(a, b):
    return all(torch.equal(first, second) for first, second in zip(a, b, strict=True))


def check_masks(x, dataset, arm, churn, args):
    active = arm != p.INCUMBENT
    x_copy = x.clone()
    before = rng_state(x.device)
    results = []
    for policy, stream in (("p_sup", "oov_sup"), ("p_aux", "oov_aux")):
        columns = tuple((row["column"], row[policy]) for row in churn if active and row[policy] > 0)
        actual, count = models.mask_oov(x, columns, stream=stream, **args)
        repeated, repeated_count = models.mask_oov(x, columns, stream=stream, **args)
        assert torch.equal(actual, repeated) and count == repeated_count
        if columns:
            manual = x.clone()
            total = 0
            generator = models.private_generator(x.device, stream=stream, **args)
            for column, probability in columns:
                selected = torch.rand(x.shape[0], device=x.device, generator=generator) < probability
                manual[selected, column] = 0
                total += selected.sum().item()
            assert actual is not x and torch.equal(actual, manual) and 0 < total == count
            changed_step = args | {"step": args["step"] + 1}
            other, _ = models.mask_oov(x, columns, stream=stream, **changed_step)
            assert not torch.equal(other, actual)
        else:
            assert actual is x and count == 0
        assert torch.equal(x, x_copy)
        assert torch.equal(actual[:, -1], x[:, -1])
        if dataset == p.ML:
            assert torch.equal(actual[:, 3], x[:, 3])
        results.append((columns, actual, int(count)))
    assert same_rng(before, rng_state(x.device))
    sup, aux = results
    if sup[0]:
        assert not torch.equal(sup[1], aux[1])
        assert models.stream_key(stream="oov_sup", **args) != models.stream_key(stream="oov_aux", **args)
    emit("oov_masks", dataset=dataset, arm=arm, batch_rows=len(x), sup_count=sup[2], aux_count=aux[2],
         sup_columns=sup[0], aux_columns=aux[0], private_rng=True)
    return sup, aux


def check_cross(model, embedding, width):
    cross = model.cross
    assert cross.cross_u.weight.shape == (32, width)
    assert cross.cross_v.weight.shape == (width, 32)
    assert cross.cross_u.bias is None and cross.cross_v.bias is None
    inputs = {}
    with ExitStack() as stack, torch.no_grad():
        for name in ("fm_norm", "cross_norm"):
            def capture(_module, args, output, name=name):
                inputs[name] = (args[0], output)
            stack.enter_context(getattr(cross, name).register_forward_hook(capture))
        result = models.cross_residual(model, embedding)
    e_nd = embedding[:, :width]
    fields = e_nd.reshape(len(embedding), -1, 16)
    manual_raw = dict(
        fm_norm=.5 * (fields.sum(dim=1).square() - fields.square().sum(dim=1)),
        cross_norm=e_nd * (cross.cross_v(cross.cross_u(e_nd)) + cross.cross_b),
    )
    for name, (raw, normalized) in inputs.items():
        assert torch.equal(raw, manual_raw[name])
        norm = getattr(cross, name)
        assert torch.isfinite(normalized).all()
        torch.testing.assert_close(normalized, F.layer_norm(raw, norm.normalized_shape, norm.weight, norm.bias))
    assert set(inputs) == set(manual_raw)
    assert result.shape == (len(embedding), 256) and torch.isfinite(result).all() and result.count_nonzero()


def check_initial_floor(model, teacher, x, masks, args):
    with torch.no_grad():
        embedding = models.embed(model, x)
        target = models.forward_clean_logits(teacher, x, masks).sigmoid()
    direction = models.vat_direction(model, embedding, masks, target, arm=p.INCUMBENT, **args)
    norm = direction.emb_gradient.norm(dim=1, keepdim=True)
    below = norm.squeeze(1) < 1e-8
    assert below.any() and torch.isfinite(norm).all()
    expected = direction.emb_gradient / norm.clamp_min(1e-8)
    assert torch.equal(direction.emb_adversarial[below], expected[below])
    torch.testing.assert_close(direction.emb_adversarial[below].norm(dim=1), norm[below, 0] / 1e-8,
                               atol=2e-7, rtol=2e-6)
    emit("unwarmed_probe_clamp", dataset=p.ML, arm=p.INCUMBENT, device=str(x.device), rows=len(x),
         clamp_rows=int(below.sum()), max_raw_gradient_norm=norm.max().item())


def check_probe(model, teacher, full, x_aux, masks, dataset, arm, args):
    width = 528 if dataset == p.KUAI else 96
    dual = arm != p.INCUMBENT
    temperature = 1.5 if dual else 1.
    model.train()
    with torch.no_grad():
        embedding = models.embed(model, x_aux)
        target = (models.forward_clean_logits(teacher, full, masks) / temperature).sigmoid()
    if arm == p.CROSS:
        check_cross(model, embedding, width)

    seen_grads = []
    gates = []
    native_grad = torch.autograd.grad
    native_logits = models.logits_from_trunk

    def collect_grad(loss, inputs, *extra, **kwargs):
        gradients = native_grad(loss, inputs, *extra, **kwargs)
        seen_grads.append((tuple(inputs), gradients))
        assert kwargs["only_inputs"] is True
        return gradients

    def collect_gate(current, trunk, route_masks, *, detach_gate=True):
        gates.append((current.training, detach_gate))
        return native_logits(current, trunk, route_masks, detach_gate=detach_gate)

    before = rng_state(full.device)
    with patch.object(torch.autograd, "grad", side_effect=collect_grad), patch.object(
        models, "logits_from_trunk", side_effect=collect_gate,
    ):
        direction = models.vat_direction(model, embedding, masks, target, arm=arm, **args)
    assert len(seen_grads) == 1 and gates == [(False, not dual)]
    deltas, gradients = seen_grads[0]
    assert len(deltas) == len(gradients) == (2 if dual else 1)
    assert model.training and all(module.training for module in model.modules())
    assert all(param.grad is None for param in model.parameters())
    assert same_rng(before, rng_state(full.device))
    repeated = models.vat_direction(model, embedding, masks, target, arm=arm, **args)
    assert all(a is b is None or torch.equal(a, b) for a, b in zip(direction, repeated, strict=True))
    assert all(value is None or not value.requires_grad for value in direction)
    assert torch.equal(direction.emb_norm, embedding[:, :width].norm(dim=1))
    assert torch.equal(direction.emb_scale, direction.emb_norm[:, None].clamp_min(1e-6))
    groups = [(direction.emb_scale, direction.emb_random, direction.emb_gradient, direction.emb_adversarial)]
    if dual:
        with torch.no_grad():
            model.eval()
            base_trunk = models.trunk_from_embedding(model, embedding, masks)
            model.train()
        assert torch.equal(direction.trunk_norm, base_trunk.norm(dim=1))
        assert torch.equal(direction.trunk_scale, direction.trunk_norm[:, None].clamp_min(1e-6))
        groups.append((direction.trunk_scale, direction.trunk_random, direction.trunk_gradient,
                       direction.trunk_adversarial))
    else:
        assert all(getattr(direction, name) is None for name in (
            "trunk_norm", "trunk_scale", "trunk_random", "trunk_gradient", "trunk_adversarial",
        ))

    generator = models.private_generator(full.device, stream="vat_dir", **args)
    norms = []
    for (scale, random, grad, adversarial), delta, captured in zip(groups, deltas, gradients, strict=True):
        gaussian = torch.randn(random.shape, generator=generator, dtype=random.dtype, device=full.device)
        torch.testing.assert_close(random, gaussian / gaussian.norm(dim=1, keepdim=True), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(random.norm(dim=1), torch.ones(len(full), device=full.device),
                                   rtol=2e-6, atol=2e-7)
        assert torch.equal(delta, (.01 * scale) * random) and torch.equal(grad, captured)
        g_norm = grad.norm(dim=1)
        valid = g_norm >= 1e-8
        assert torch.isfinite(grad).all() and bool(valid.any()), (dataset, arm, g_norm.max().item())
        torch.testing.assert_close(adversarial, grad / g_norm[:, None].clamp_min(1e-8),
                                   atol=0, rtol=0)
        torch.testing.assert_close(adversarial.norm(dim=1), g_norm / g_norm.clamp_min(1e-8),
                                   atol=2e-7, rtol=2e-6)
        assert torch.all((grad * adversarial).sum(dim=1) >= 0)
        norms.append(dict(above_floor_count=int(valid.sum()), below_floor_count=int((~valid).sum()),
                          min_norm=adversarial.norm(dim=1)[valid].min().item(),
                          max_norm=adversarial.norm(dim=1)[valid].max().item()))

    try:
        with patch.object(models, "logits_from_trunk", side_effect=RuntimeError("injected probe failure")):
            models.vat_direction(model, embedding, masks, target, arm=arm, **args)
    except RuntimeError as exc:
        assert str(exc) == "injected probe failure"
    else:
        raise AssertionError("Probe failure did not propagate")
    assert model.training and all(module.training for module in model.modules())
    assert same_rng(before, rng_state(full.device))

    def displaced_probe(multiplier):
        altered = torch.cat([embedding[:, :width] + deltas[0] +
                             multiplier * (.01 * direction.emb_scale) * direction.emb_adversarial,
                             embedding[:, width:]], dim=1)
        h = models.trunk_from_embedding(model, altered, masks)
        if dual:
            h = h + deltas[1] + multiplier * (.01 * direction.trunk_scale) * direction.trunk_adversarial
        z = models.logits_from_trunk(model, h, masks, detach_gate=not dual)
        return temperature**2 * F.binary_cross_entropy_with_logits(z.double() / temperature, target.double()).item()

    with torch.no_grad():
        model.eval()
        try:
            descent, probe, ascent = (displaced_probe(value) for value in (-1., 0., 1.))
        finally:
            model.train()
    assert descent < probe < ascent, (descent, probe, ascent)
    emit("vat_probe", dataset=dataset, arm=arm, gradient_calls=1, detached_gate=not dual,
         normalized_gradients=norms, descent_loss=descent, probe_loss=probe, ascent_loss=ascent,
         train_restored_after_failure=True, private_rng=True, cross_layer_norm=arm == p.CROSS)
    return direction


def check_active(model, optimizer, shadows, config, x, y, masks, sup, aux, direction, args):
    dataset, arm = config["dataset"], config["arm"]
    dual = arm != p.INCUMBENT
    teacher, fast = shadows.teacher.model, shadows.fast.model
    temperature = 1.5 if dual else 1.
    route = models.logits_from_trunk
    embed = models.embed
    trunk = models.trunk_from_embedding
    routes, embeddings, trunks, gate_inputs = [], [], [], []

    def collect_route(current, h, domain_masks, *, detach_gate=True):
        assert torch.equal(domain_masks, masks)
        z = route(current, h, domain_masks, detach_gate=detach_gate)
        routes.append((current, current.training, detach_gate, h, z))
        return z

    def collect_embed(current, inputs):
        e = embed(current, inputs)
        embeddings.append((current, inputs, e))
        return e

    def collect_trunk(current, inputs, domain_masks, **kwargs):
        assert torch.equal(domain_masks, masks)
        result = trunk(current, inputs, domain_masks, **kwargs)
        trunks.append((current, current.training, inputs, result))
        return result

    def collect_gate(_module, inputs):
        gate_inputs.append(inputs[0].requires_grad)

    rho = (shadows.fast.rho, shadows.teacher.rho)
    expected_shadows = [tuple(param.detach().clone() for param in m.parameters()) for m in (fast, teacher)]
    before = rng_state(x.device)
    original_model_hash = baseline.state_digest(model.state_dict())
    weight = (args["epoch"] - 3) / 6
    optimizer.zero_grad(set_to_none=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(models, "logits_from_trunk", side_effect=collect_route))
        stack.enter_context(patch.object(models, "trunk_from_embedding", side_effect=collect_trunk))
        stack.enter_context(patch.object(models, "embed", side_effect=collect_embed))
        stack.enter_context(model.gate[0].register_forward_pre_hook(collect_gate))
        terms, observed_masks = worker.train_batch(
            model, optimizer, shadows, config, x, y, weight, SEED, args["epoch"], args["step"],
        )
    after = rng_state(x.device)
    assert torch.equal(masks, observed_masks)
    assert [path[:3] for path in routes] == [
        (model, True, True), (teacher, False, True), (model, False, not dual), (model, True, True),
    ]
    assert gate_inputs == [False, dual, False]
    assert [path[0] for path in embeddings] == [model, teacher] + ([model] if aux[0] else [])
    assert torch.equal(embeddings[0][1], sup[1]) and torch.equal(embeddings[1][1], x)
    assert embeddings[1][1] is x
    if aux[0]:
        assert torch.equal(embeddings[2][1], aux[1]) and not torch.equal(aux[1], x)
    assert (int(terms.oov_sup_count), int(terms.oov_aux_count)) == (sup[2], aux[2])
    sup_route, teacher_route, _probe, adv_route = routes
    teacher_logits = teacher_route[4]
    assert teacher_logits.grad_fn is None and teacher_route[3].grad_fn is None
    target = (teacher_logits / temperature).sigmoid()
    assert terms.supervised == F.binary_cross_entropy_with_logits(sup_route[4], y)
    assert terms.vat == temperature**2 * F.binary_cross_entropy_with_logits(adv_route[4] / temperature, target)
    assert terms.loss == terms.supervised + weight * terms.vat and torch.isfinite(terms.loss)
    assert torch.equal(terms.abs_difference, (adv_route[4].detach().sigmoid() - teacher_logits.sigmoid()).abs())
    assert torch.equal(terms.grad_e_nonzero, direction.emb_gradient.ne(0).any(dim=1))
    if dual:
        assert torch.equal(terms.grad_h_nonzero, direction.trunk_gradient.ne(0).any(dim=1))
    else:
        assert terms.grad_h_nonzero is None

    aux_embedding = embeddings[-1][2] if aux[0] else embeddings[0][2]
    adv_embedding, adv_trunk = trunks[-1][2:]
    width = 528 if dataset == p.KUAI else 96
    eps = .12 if dual else .10
    assert torch.equal(adv_embedding[:, width:], aux_embedding[:, width:])
    assert torch.equal(adv_embedding[:, :width],
                       aux_embedding[:, :width] + (eps * direction.emb_scale) * direction.emb_adversarial)
    if dual:
        assert torch.equal(adv_route[3], adv_trunk + (.08 * direction.trunk_scale) * direction.trunk_adversarial)
    else:
        assert adv_route[3] is adv_trunk
    if arm == p.CROSS:
        assert terms.cross_rms.shape == (len(x),) and torch.isfinite(terms.cross_rms).all()
        assert torch.count_nonzero(terms.cross_rms) == len(x)
        for param in model.cross.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.count_nonzero()
    else:
        assert terms.cross_rms is None
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
    assert original_model_hash != baseline.state_digest(model.state_dict())
    assert not teacher.training and not fast.training
    with torch.no_grad():
        for shadow, expected, coefficient in zip((fast, teacher), expected_shadows, rho, strict=True):
            torch._foreach_mul_(expected, coefficient)
            torch._foreach_add_(expected, tuple(model.parameters()), alpha=1 - coefficient)
            assert all(torch.equal(an, ex) and an.grad is None and not an.requires_grad
                       for an, ex in zip(shadow.parameters(), expected, strict=True))
    assert baseline.state_digest(fast.state_dict()) != baseline.state_digest(teacher.state_dict())
    emit("active_step", dataset=dataset, arm=arm, rows=len(x), training_weight=weight,
         phase_gates=[["supervised", True], ["teacher", True], ["probe", not dual], ["adversarial", True]],
         finite_student_gradient_tensors=sum(1 for _ in model.parameters()), teacher_unmasked=True,
         teacher_no_grad=True, fast_training_forwards=0, ema_post_adam_exact=True,
         student_lookups=1 + bool(aux[0]), ema_coefficients=rho, perturbed_rest_bitwise_equal=True,
         ambient_cpu_rng_unchanged=torch.equal(before[0], after[0]))


def check_dropout_rng(model, teacher, x, y, masks, args, arm, sup, aux):
    # Compare objective RNG advancement with its supervised path at the same pre-update state.
    model.train()
    before = rng_state(x.device)
    with torch.random.fork_rng(devices=[x.device.index]), torch.no_grad():
        models.forward_clean_logits(model, sup[1], masks)
        expected_end = rng_state(x.device)
    assert same_rng(before, rng_state(x.device))
    weight = (args["epoch"] - 3) / 6
    with torch.random.fork_rng(devices=[x.device.index]):
        terms = models.objective(model, teacher, x, y, masks, weight, arm=arm, **args,
                                 oov_sup=sup[0], oov_aux=aux[0])
        detached = (terms.supervised.detach(), terms.vat.detach())
        assert same_rng(expected_end, rng_state(x.device))
    with torch.random.fork_rng(devices=[x.device.index]):
        terms = models.objective(model, teacher, x, y, masks, weight, arm=arm, **args,
                                 oov_sup=sup[0], oov_aux=aux[0])
        assert torch.equal(detached[0], terms.supervised) and torch.equal(detached[1], terms.vat)
        assert same_rng(expected_end, rng_state(x.device))
    assert same_rng(before, rng_state(x.device))
    emit("dropout_rng", dataset=args["dataset"], arm=arm, repeat_exact=True, only_supervised_advances_global_rng=True)


def real_batch(bundle, order, slc, device):
    indices = np.asarray(order)[slc]
    return (torch.as_tensor(bundle.train_x[indices], device=device),
            torch.as_tensor(bundle.train_y[indices], device=device))


def warm_debug_model(bundle, config, model, optimizer, shadows, device):
    dataset, arm = config["dataset"], config["arm"]
    order = p.epoch_order(dataset, SEED, 1, bundle)
    steps = 16
    with patch.object(models, "vat_direction", side_effect=AssertionError("Probe during clean warmup")):
        for step in range(1, steps + 1):
            x, y = real_batch(bundle, order, slice((step - 1) * 1024, step * 1024), device)
            terms, _ = worker.train_batch(model, optimizer, shadows, config, x, y, 0., SEED, 1, step)
            assert terms.loss is terms.supervised and terms.vat is None
            assert terms.oov_aux_count == 0 and terms.grad_e_nonzero is terms.grad_h_nonzero is None
            assert bool(terms.oov_sup_count) == (dataset == p.ML and arm != p.INCUMBENT)
    assert shadows.fast_updates == shadows.teacher_updates == steps
    emit("clean_debug_warmup", dataset=dataset, arm=arm, steps=steps, rows=steps * 1024, active=False)


def check_parity(bundle, config, model, optimizer, shadows, reference, base_hash, device, monitor):
    assert base_hash == reference["wd_record"]["init_hash"]
    step = 0
    for epoch in range(1, 4):
        monitor.checkpoint(device)
        expected_order = reference["order_hashes"][epoch]
        train = worker.train_epoch(bundle, model, optimizer, shadows, config, SEED, epoch, step, device, expected_order)
        step = train["optimizer_steps"]
        assert step == epoch * 1960 and train["exposure_rows"] == 2_006_132
        assert train["row_order_hash"] == expected_order and train["lambda"] == 0
        assert train["train_vat_loss"] is None
        assert train["probe_forwards"] == train["teacher_forwards"] == train["perturbed_forwards"] == 0
        raw = dict(epoch=epoch, optimizer_steps=step, exposure_rows=train["exposure_rows"],
                   row_order_hash=expected_order, supervised_loss=train["train_sup_loss"],
                   train_seconds=train["train_seconds"])
        if epoch in p.PARITY_EPOCHS:
            evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, epoch)
            evaluated[p.ONLINE].update(init_hash=base_hash, row_order_hash=expected_order)
            proof = p.fixed1_parity_proof(reference["wd_record"], epoch)
            p.verify_fixed1_parity(reference["wd_record"], proof, evaluated, train, epoch)
            raw["proof"] = proof
        emit("kuairand_native_clean", **raw, **monitor.checkpoint(device))
    return step


def check_readouts(bundle, config, model, shadows, device):
    get_logits, combine = models.forward_clean_logits, models.mh_logits
    validation_metrics = worker.validation_metrics
    estimators = dict(zip(p.READOUTS[:3], (model, shadows.fast.model, shadows.teacher.model), strict=True))
    by_estimator = {value: name for name, value in estimators.items()}
    expected = {name: [] for name in p.READOUTS}
    live_logits = {}
    calls = []
    checked_probabilities = []

    def observe(estimator, x, masks):
        assert not estimator.training and torch.is_inference_mode_enabled()
        key = by_estimator[estimator]
        z = get_logits(estimator, x, masks)
        live_logits[key] = z
        expected[key].append(z.sigmoid().cpu().numpy())
        calls.append(key)
        return z

    def observe_combination(z_fast, z_teacher):
        assert z_fast is live_logits[p.FAST] and z_teacher is live_logits[p.TEACHER]
        manual = .5 * z_fast + .5 * z_teacher
        result = combine(z_fast, z_teacher)
        assert torch.equal(result, manual)
        expected[p.MH_LOGIT].append(manual.sigmoid().cpu().numpy())
        live_logits.clear()
        return result

    def observe_metrics(actual_bundle, probabilities):
        key = p.READOUTS[len(checked_probabilities)]
        assert actual_bundle is bundle
        assert all(np.array_equal(a, b) for a, b in zip(expected[key], probabilities, strict=True))
        checked_probabilities.append(key)
        return validation_metrics(actual_bundle, probabilities)

    before = rng_state(device)
    with patch.object(models, "forward_clean_logits", side_effect=observe), patch.object(
        models, "mh_logits", side_effect=observe_combination,
    ), patch.object(worker, "validation_metrics", side_effect=observe_metrics):
        evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, ACTIVE_EPOCH)
    assert same_rng(before, rng_state(device))
    batches = math.ceil(len(bundle.val_y) / 40960)
    assert calls == list(p.READOUTS[:3]) * batches
    assert tuple(checked_probabilities) == tuple(evaluated) == p.READOUTS
    assert model.training and not any(m.training for m in list(estimators.values())[1:])
    for name, row in evaluated.items():
        assert all(math.isfinite(row[key]) for key in (*p.METRICS, *p.COUNTS))
        assert row["macro_auc"] == np.mean([row[f"{cell}_auc"] for cell in p.CELLS])
        assert row["macro_logloss"] == np.mean([row[f"{cell}_logloss"] for cell in p.CELLS])
        for cell in p.CELLS:
            domain, task = int(cell[1]), int(cell[3])
            domain_rows = bundle.val_x[:, -1] == domain
            assert row[f"{cell}_n"] == int(domain_rows.sum())
            assert row[f"{cell}_positives"] == int(bundle.val_y[domain_rows, task].sum())
    pair_hash = p.digest([evaluated[p.FAST]["model_hash"], evaluated[p.TEACHER]["model_hash"]])
    assert evaluated[p.MH_LOGIT]["model_hash"] == pair_hash
    emit("validation_readouts", dataset=config["dataset"], arm=config["arm"], rows=len(bundle.val_y),
         batches=batches, individual_forwards=len(calls), readouts=list(evaluated), exact_logit_averaging=True,
         cell_populations_exact=True, modes_restored=True)


def check_selected():
    rows = []
    for index, name in enumerate(p.READOUTS):
        early = index + 10
        for epoch, auc in ((early + 4, .7), (early + 1, .7 + 1e-10), (early, .7 + 1e-10)):
            rows.append(dict(readout=name, epoch=epoch, macro_auc=auc, model_hash=f"{name}-{epoch}"))
    selected = worker.selected_readouts(rows)
    assert {name: row["epoch"] for name, row in selected.items()} == {
        name: index + 10 for index, name in enumerate(p.READOUTS)
    }
    emit("validation_selection", earliest_exact_peak=True, readouts=list(selected))


def check_dataset(dataset, bundle, churn, reference, device, monitor, section):
    expected_tail = 116 if dataset == p.KUAI else 423
    order = p.epoch_order(dataset, SEED, ACTIVE_EPOCH, bundle)
    assert len(order) % 1024 == expected_tail
    assert p.ordered_row_hash(dataset, order, bundle) == reference["order_hashes"][ACTIVE_EPOCH]
    assert np.array_equal(np.asarray(order), np.asarray(p.epoch_order(dataset, SEED, ACTIVE_EPOCH, bundle)))
    assert not np.array_equal(np.asarray(order), np.asarray(p.epoch_order(dataset, SEED, ACTIVE_EPOCH + 1, bundle)))
    assert not np.array_equal(np.asarray(order), np.asarray(p.epoch_order(dataset, SEED + 1, ACTIVE_EPOCH, bundle)))
    x, y = real_batch(bundle, order, slice(1024), device)
    tail_x, tail_y = real_batch(bundle, order, slice(-expected_tail, None), device)
    assert len(x) == 1024 and len(tail_x) == expected_tail
    assert x.dtype == tail_x.dtype == torch.float32
    masks = models.membership(x[:, -1])
    assert torch.equal(masks, torch.stack([x[:, -1] == i for i in range(3)]))
    assert bool(masks.any(dim=1).all())
    shared_hash = None
    for arm in p.ARMS_BY_DATASET[dataset]:
        monitor.checkpoint(device)
        config, model, optimizer, shadows, base_hash = build(bundle, dataset, arm, churn, device)
        if shared_hash is None:
            shared_hash = base_hash
        assert base_hash == shared_hash
        if dataset == p.KUAI:
            assert base_hash == reference["wd_init_hash"]
        if arm == p.CROSS:
            cross = model.cross
            assert cross.cross_b.count_nonzero() == 0
            assert torch.equal(cross.cross_proj[1].weight, torch.full_like(cross.cross_proj[1].weight, .25))
            assert cross.cross_proj[1].bias.count_nonzero() == 0
        first_active_step = (ACTIVE_EPOCH - 1) * (1960 if dataset == p.KUAI else 782) + 1
        if dataset == p.KUAI and arm == p.DS_MH and section != "active":
            steps = check_parity(bundle, config, model, optimizer, shadows, reference, base_hash, device, monitor)
            assert steps + 1 == first_active_step
        if section != "parity":
            args = dict(dataset=dataset, seed=SEED, epoch=ACTIVE_EPOCH, step=first_active_step)
            if dataset == p.ML and arm == p.INCUMBENT:
                check_initial_floor(model, shadows.teacher.model, x, masks, args)
            if dataset != p.KUAI or arm != p.DS_MH or section == "active":
                warm_debug_model(bundle, config, model, optimizer, shadows, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sup, aux = check_masks(x, dataset, arm, churn, args)
            direction = check_probe(model, shadows.teacher.model, x, aux[1], masks, dataset, arm, args)
            check_dropout_rng(model, shadows.teacher.model, x, y, masks, args, arm, sup, aux)
            check_active(model, optimizer, shadows, config, x, y, masks, sup, aux, direction, args)
            tail = worker.train_batch(
                model, optimizer, shadows, config, tail_x, tail_y, 1 / 6, SEED,
                ACTIVE_EPOCH, ACTIVE_EPOCH * config["steps_per_epoch"],
            )[0]
            assert torch.isfinite(tail.loss)
            emit("short_tail", dataset=dataset, arm=arm, rows=expected_tail)
            check_readouts(bundle, config, model, shadows, device)
        emit("arm_resources", dataset=dataset, arm=arm, **monitor.checkpoint(device))
        if section == "parity":
            break
        del model, optimizer, shadows, tail, direction
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--section", choices=("all", "active", "parity"), default="all")
    parser.add_argument("--data-root", type=Path, default=p.INPUT_ROOT)
    parser.add_argument("--reference-manifest", type=Path, default=p.REFERENCE_MANIFEST)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        parser.error("CUDA_VISIBLE_DEVICES must equal the requested GPU UUID")
    ensure_running()
    audited_opens = []
    data_root = args.data_root.resolve()

    def audit(event, details):
        if event != "open" or isinstance(details[0], int):
            return
        path = Path(os.fsdecode(details[0]))
        if "test" in path.parts or path.name in ("TEST_ENDPOINTS.csv", "04_HUMAN_RESEARCH_REVIEW.md"):
            raise AssertionError(f"Sealed path access attempted at {path}")
        resolved = path.absolute()
        if resolved.is_relative_to(data_root):
            audited_opens.append(resolved)

    sys.addaudithook(audit)
    torch.set_num_threads(1)
    check_no_weights()
    p.verify_local_sources()
    check_selected()
    assert [models.consistency_weight(epoch) for epoch in p.EPOCHS] == (
        [0.] * 3 + [index / 6 for index in range(1, 7)] + [1.] * 41
    )
    datasets = (p.KUAI,) if args.section == "parity" else (p.ML, p.KUAI)
    with ResourceMonitor(args.gpu_uuid) as monitor:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        assert "GPU-" + str(properties.uuid).removeprefix("GPU-") == args.gpu_uuid
        emit("cuda", seed=SEED, section=args.section, gpu_uuid=args.gpu_uuid, name=properties.name,
             torch=torch.__version__, cuda=torch.version.cuda)
        for dataset in datasets:
            churn = check_churn(dataset, args.data_root, audited_opens)
            reference = p.verify_reference_receipt(dataset, args.reference_manifest, SEED)
            bundle = p.load_inputs(dataset, args.data_root)
            with torch.autocast("cuda", enabled=False):
                check_dataset(dataset, bundle, churn, reference, device, monitor, args.section)
            del bundle
        check_no_weights()
        emit("passed", seed=SEED, section=args.section, test_access_count=0, saved_weight_count=0,
             peak_session_process_residency_mib=monitor.peak, **monitor.checkpoint(device))


if __name__ == "__main__":
    main()
