"""Audit R8 with pinned real data and CUDA seed-2022 training checks."""

import argparse
import math
import os
import subprocess
import sys
import traceback
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from experiments.m3oe_havat_cur_asam_r8_20261215 import provenance as p

import json
import numpy as np
import torch
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_havat_cur_asam_r8_20261215 import models, worker

SEED = 2022
ACTIVE = 4
SESSION_MIB = 8192
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle", ".onnx"}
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


def smi(query):
    output = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=8,
    )
    return [[field.strip() for field in line.split(",")] for line in output.splitlines() if line]


class ResourceMonitor:
    def __init__(self, uuid):
        self.uuid = uuid
        self.pid = str(os.getpid())
        self.done = Event()
        self.failure = None
        self.peak = 0
        self.thread = Thread(target=self.poll, name="r8-debug-resource-monitor")

    def sample(self):
        fields = next(row[1:] for row in smi(
            "--query-gpu=uuid,memory.used,memory.total,power.draw,power.limit"
        ) if row[0] == self.uuid)
        used, total, power, limit = map(float, fields)
        ram = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemAvailable", "MemTotal"):
                ram[key] = int(value.split()[0])
        residency = sum(int(memory) for uuid, pid, memory in smi(
            "--query-compute-apps=gpu_uuid,pid,used_memory"
        ) if uuid == self.uuid and pid == self.pid)
        return dict(gpu_uuid=self.uuid, pid=int(self.pid), gpu_memory_used_mib=used,
                    gpu_memory_total_mib=total, gpu_power_draw_w=power, gpu_power_limit_w=limit,
                    host_ram_fraction=1 - ram["MemAvailable"] / ram["MemTotal"],
                    session_process_residency_mib=residency)

    def observe(self):
        ensure_running()
        sample = self.sample()
        self.peak = max(self.peak, sample["session_process_residency_mib"])
        if sample["host_ram_fraction"] >= .90 or sample["session_process_residency_mib"] > SESSION_MIB:
            emit("resource_limit", **sample)
            raise RuntimeError("CUDA debug exceeded its RAM or session GPU limit")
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
            raise RuntimeError("CUDA debug resource monitoring stopped") from self.failure
        torch.cuda.synchronize(device)
        sample = self.observe()
        assert sample["session_process_residency_mib"] > 0
        return sample | dict(peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))

    def __enter__(self):
        sample = self.observe()
        emit("admission", **sample)
        assert sample["gpu_memory_used_mib"] < .85 * sample["gpu_memory_total_mib"]
        assert sample["gpu_power_draw_w"] < .85 * sample["gpu_power_limit_w"]
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.done.set()
        self.thread.join()


def sealed_path(path):
    return ("test" in path.parts or path.name in ("TEST_ENDPOINTS.csv", "04_HUMAN_RESEARCH_REVIEW.md"))


def install_file_audit():
    attempts = []

    def audit(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0]))
        if sealed_path(path):
            attempts.append(str(path))
            raise AssertionError(f"Sealed artifact access attempted: {path}")
        if path.suffix.lower() in WEIGHT_SUFFIXES and args[2] & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
        ):
            attempts.append(str(path))
            raise AssertionError(f"Weight artifact write attempted: {path}")

    sys.addaudithook(audit)
    return attempts


def check_no_weights():
    for root in (p.HERE, p.REPORT):
        for directory, children, files in os.walk(root):
            children[:] = [name for name in children if name != "test"]
            found = [name for name in files if Path(name).suffix.lower() in WEIGHT_SUFFIXES]
            assert not found, (directory, found)


def check_schedules():
    cur_lambda = [0.] * 3 + [1 / 3, 2 / 3] + [1.] * 45
    asam_lambda = [0.] * 3 + [n / 6 for n in range(1, 7)] + [1.] * 41
    cur_eps = [None] * 3 + [.02 + .14 * min(1., i / 8) for i in range(47)]
    for arm, weights, epsilons in (
        (p.CUR, cur_lambda, cur_eps), (p.ASAM, asam_lambda, [None] * 3 + [.10] * 47),
    ):
        assert [models.consistency_weight(arm, e) for e in p.EPOCHS] == weights
        assert [models.epsilon_relative(arm, e) for e in p.EPOCHS] == epsilons
        radii = [None if arm == p.CUR or weight == 0 else .05 * weight for weight in weights]
        assert [models.asam_radius(arm, e) for e in p.EPOCHS] == radii
        emit("schedule", arm=arm, epochs=50, lambda_values=weights, eps_rel=epsilons, asam_rho=radii)


def options(dataset, arm):
    fast, teacher, slow = p.ema_coefficients(dataset, arm)
    return SimpleNamespace(
        dataset=dataset, arm=arm, seed=SEED, model=p.MODEL_BY_ARM[arm], data_root=p.INPUT_ROOT,
        batch_size=1024, eval_batch_size=40960, epochs=50, lr=.001, weight_decay=1e-5,
        dropout=.30, rho=fast, rho_teacher=teacher, rho_slow=slow,
    )


def check_optimizer(model, optimizer):
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["betas"], group["eps"], group["weight_decay"]) == (
        .001, (.9, .999), 1e-8, 1e-5,
    )
    assert not group["decoupled_weight_decay"] and not group["amsgrad"]
    assert (group["fused"], group["foreach"]) == (None, None)
    assert [id(param) for param in group["params"]] == [id(param) for param in model.parameters()]
    assert all(param.dtype == torch.float32 and param.requires_grad for param in model.parameters())


def build(bundle, dataset, arm, device):
    config = worker.configuration(options(dataset, arm))
    model = worker.initialize_model(bundle, dataset, arm, SEED, device)
    optimizer = worker.make_optimizer(model, config)
    shadows = worker.TripleShadow(model, config)
    init = baseline.state_digest(model.state_dict())
    assert init == p.base_init_hash(dataset, SEED)
    assert sum(param.numel() for param in model.parameters()) == (1_614_254 if dataset == p.KUAI else 773_470)
    clones = (shadows.fast.model, shadows.teacher.model, shadows.slow.model, shadows.swa)
    assert all(not clone.training and init == baseline.state_digest(clone.state_dict()) for clone in clones)
    for tensors in zip(*(m.parameters() for m in (model, *clones)), strict=True):
        assert len({param.data_ptr() for param in tensors}) == 5
    assert all(not param.requires_grad and param.grad is None for clone in clones for param in clone.parameters())
    rho = tuple(shadow.rho for shadow in (shadows.fast, shadows.teacher, shadows.slow))
    assert rho == (.999, .9995, .5 ** (1 / (3 * p.UPDATES[dataset])))
    check_optimizer(model, optimizer)
    emit("initialization", dataset=dataset, arm=arm, seed=SEED, init_hash=init,
         parameters=sum(param.numel() for param in model.parameters()), ema_coefficients=rho,
         optimizer="torch.optim.Adam", weight_decay=1e-5, model_clones_independent=True)
    return config, model, optimizer, shadows, init


def rng(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def same_rng(left, right):
    return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def real_batch(bundle, order, selection, device):
    rows = np.asarray(order)[selection]
    return tuple(torch.as_tensor(array[rows], dtype=torch.float32, device=device)
                 for array in (bundle.train_x, bundle.train_y))


def check_parity(bundle, arm, config, model, optimizer, shadows, init, reference, device, monitor):
    assert init == reference["init_hash"] == reference["wd_record"]["init_hash"]
    step = 0
    for epoch in (1, 2, 3):
        monitor.checkpoint(device)
        expected = reference["order_hashes"][epoch]
        train = worker.train_epoch(bundle, model, optimizer, shadows, config, SEED, epoch, step, device, expected)
        step = train["optimizer_steps"]
        assert step == epoch * 1960 and train["exposure_rows"] == 2_006_132
        assert train["row_order_hash"] == expected and train["lambda"] == 0
        assert train["train_vat_loss"] is train["train_asam_loss"] is None
        assert train["probe_forwards"] == train["teacher_forwards"] == train["perturbed_forwards"] == 0
        shadows.snapshot_fast()
        evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, epoch)
        assert tuple(evaluated) == p.READOUTS
        proof = None
        if epoch in p.PARITY_EPOCHS:
            for name in p.FROZEN_READOUTS:
                evaluated[name].update(init_hash=init, row_order_hash=expected)
            proof = p.fixed1_parity_proof(reference["wd_record"], epoch)
            p.verify_fixed1_parity(reference["wd_record"], proof, evaluated, train, epoch)
            _, _, frozen = p.fixed1_epoch_reference(reference["wd_record"], epoch)
            fields = ("init_hash", "model_hash", "row_order_hash", *p.METRICS, *p.COUNTS)
            for name in (p.ONLINE, p.FAST):
                assert all(evaluated[name][field] == frozen[name][field] for field in fields)
        emit("kuairand_native_clean", dataset=p.KUAI, arm=arm, epoch=epoch, optimizer_steps=step,
             exposure_rows=train["exposure_rows"], row_order_hash=expected,
             supervised_loss=train["train_sup_loss"], train_seconds=train["train_seconds"],
             readouts=list(evaluated), bitwise_verified=list(p.FROZEN_READOUTS) if proof else [],
             proof=proof, **monitor.checkpoint(device))
    return step


def check_native_logits(model, x):
    masks = models.membership(x[:, -1])
    expected_masks = torch.stack([x[:, -1] == domain for domain in range(3)])
    assert torch.equal(masks, expected_masks) and bool(masks.any(dim=0).all())
    before = rng(x.device)
    mode = model.training
    with torch.no_grad():
        for training in (False, True):
            model.train(training)
            with torch.random.fork_rng(devices=[x.device.index]):
                native = model(x.T)
            with torch.random.fork_rng(devices=[x.device.index]):
                prob, raw = models.native_probabilities_and_logits(model, x, masks)
            with torch.random.fork_rng(devices=[x.device.index]):
                expected_raw = models.forward_clean_logits(model, x, masks)
            assert torch.equal(native, prob)
            torch.testing.assert_close(raw.sigmoid(), prob, rtol=0, atol=torch.finfo(prob.dtype).eps)
            assert torch.equal(raw, expected_raw)
    model.train(mode)
    assert same_rng(before, rng(x.device))


def check_ml_exposure(bundle, document):
    actual = [model_init_hashes(bundle, seed) for seed in p.SEEDS]
    for seed, hashes in zip(p.SEEDS, actual, strict=True):
        pinned = document[p.ML]["row_order_hashes"][str(seed)]
        computed = p.order_hashes(p.ML, seed, bundle)
        assert computed == pinned and len(computed) == 50
        emit("movielens_pins", seed=seed, orders=len(computed), order_digest=p.digest(computed), init_hashes=hashes)


def model_init_hashes(bundle, seed):
    hashes = {}
    for arm in p.ARMS:
        model = worker.initialize_model(bundle, p.ML, arm, seed, torch.device("cpu"))
        hashes[arm] = baseline.state_digest(model.state_dict())
        assert hashes[arm] == p.base_init_hash(p.ML, seed)
    return hashes


def check_probe(model, teacher, x, dataset, step):
    masks = models.membership(x[:, -1])
    width = p.NONDOMAIN_DIM[dataset]
    keys = dict(dataset=dataset, seed=SEED, epoch=ACTIVE, step=step)
    model.train()
    with torch.no_grad():
        embedding = models.embed(model, x)
        target = models.forward_clean_logits(teacher, x, masks).sigmoid()
    assert all(param.grad is None for param in model.parameters())
    before = rng(x.device)
    first = models.vat_direction(model, embedding, masks, target, **keys)
    second = models.vat_direction(model, embedding, masks, target, **keys)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert all(module.training for module in model.modules()) and same_rng(before, rng(x.device))
    key = f"{p.VERSION}|{dataset}|{SEED}|{ACTIVE}|{step}|vat_dir"
    assert models.stream_key(**keys, stream="vat_dir") == key
    generator = models.private_generator(x.device, **keys, stream="vat_dir")
    gaussian = torch.randn(embedding[:, :width].shape, device=x.device, generator=generator)
    assert torch.equal(first.emb_random, gaussian / gaussian.norm(dim=1, keepdim=True).clamp_min(1e-8))
    assert torch.equal(first.emb_norm, embedding[:, :width].norm(dim=1))
    assert torch.equal(first.emb_scale.flatten(), first.emb_norm.clamp_min(1e-6))
    assert all(not entry.requires_grad for entry in first)
    assert bool(first.emb_gradient.count_nonzero())
    assert all(param.grad is None for param in model.parameters())
    with patch.object(models, "forward_from_embedding", side_effect=RuntimeError("injected probe failure")):
        try:
            models.vat_direction(model, embedding, masks, target, **keys)
        except RuntimeError as exc:
            assert str(exc) == "injected probe failure"
        else:
            raise AssertionError("The injected probe failure did not propagate")
    assert all(module.training for module in model.modules()) and same_rng(before, rng(x.device))
    for stream in ("vat_dropout", "asam_clean_dropout"):
        assert models.stream_key(**keys, stream=stream) == f"{p.VERSION}|{dataset}|{SEED}|{ACTIVE}|{step}|{stream}"
        with models.isolated_rng(x.device, **keys, stream=stream):
            left = torch.rand(128, device=x.device)
        with models.isolated_rng(x.device, **keys, stream=stream):
            right = torch.rand(128, device=x.device)
        assert torch.equal(left, right) and same_rng(before, rng(x.device))
        with models.isolated_rng(x.device, **(keys | dict(step=step + 1)), stream=stream):
            changed = torch.rand(128, device=x.device)
        assert not torch.equal(left, changed) and same_rng(before, rng(x.device))
    emit("probe_rng", dataset=dataset, rows=len(x), width=width, probe_bitwise_repeat=True,
         train_restored_on_success_and_exception=True, cpu_cuda_rng_preserved=True,
         nonzero_gradient_rows=int(first.emb_gradient.norm(dim=1).count_nonzero()))


def check_active(model, optimizer, shadows, config, x, y, step):
    dataset, arm = config["dataset"], config["arm"]
    asam = arm == p.ASAM
    keys = dict(dataset=dataset, seed=SEED, epoch=ACTIVE, step=step)
    width = p.NONDOMAIN_DIM[dataset]
    parameters = dict(model.named_parameters())
    selected = {name: param for name, param in parameters.items()
                if param.requires_grad and param.ndim >= 2 and not name.startswith("embedding.")}
    assert tuple((name, id(param)) for name, param in models.asam_parameters(model)) == tuple(
        (name, id(param)) for name, param in selected.items()
    )
    assert selected and any(name.startswith("embedding.") for name in parameters)
    masks = models.membership(x[:, -1])
    model.train()
    optimizer.zero_grad(set_to_none=True)
    originals = {name: param.detach().clone() for name, param in parameters.items()}
    histories = (shadows.fast, shadows.teacher, shadows.slow)
    shadow_models = (*[shadow.model for shadow in histories], shadows.swa)
    history_parameters = [tuple(param.detach().clone() for param in shadow.model.parameters()) for shadow in histories]
    clean, adv, teacher, probes, grads, objectives, zero_flags, calls, actual_e = [], [], [], [], [], [], [], [], {}
    clean_forward, adv_forward = models.clean_logits, models.adversarial_logits
    teacher_forward, probe_forward = models.forward_clean_logits, models.vat_direction
    adam, zero_grad, backward = optimizer.step, optimizer.zero_grad, torch.Tensor.backward
    adam_errors = []
    before = rng(x.device)
    with torch.random.fork_rng(devices=[x.device.index]), torch.no_grad():
        clean_forward(model, models.embed(model, x), masks)
        expected_rng = rng(x.device)
    assert same_rng(before, rng(x.device))

    def observe_clean(current, embedding, current_masks):
        if current is model:
            assert current.training
            if clean:
                assert asam and all(param.grad is None for param in parameters.values())
                assert same_rng(second_clean_rng, rng(x.device))
                for name, param in parameters.items():
                    if name in selected:
                        actual_e[name] = (param.detach() - originals[name]).clone()
                    else:
                        assert torch.equal(param, originals[name]), name
            result = clean_forward(current, embedding, current_masks)
            clean.append((embedding.detach(), result[0].detach()))
            return result
        return clean_forward(current, embedding, current_masks)

    def observe_teacher(current, data, current_masks):
        assert torch.equal(current_masks, masks)
        assert current is shadows.teacher.model and not current.training and not torch.is_grad_enabled()
        assert data is x
        logits = teacher_forward(current, data, current_masks)
        assert not logits.requires_grad
        teacher.append(logits.detach())
        return logits

    def observe_probe(current, embedding, current_masks, target, **kwargs):
        assert current is model and current.training and kwargs == keys
        assert len(teacher) == 1 and torch.equal(target, teacher[0].sigmoid()) and not target.requires_grad
        result = probe_forward(current, embedding, current_masks, target, **kwargs)
        probes.append(result)
        return result

    def observe_adv(current, embedding, current_masks, delta, **kwargs):
        assert current is model and kwargs == keys and not delta.requires_grad
        assert embedding.requires_grad and torch.equal(embedding.detach(), clean[len(adv)][0])
        expected = probes[0].emb_scale * models.epsilon_relative(arm, ACTIVE) * probes[0].emb_adversarial
        torch.testing.assert_close(delta, expected, rtol=1e-6, atol=0)
        if adv:
            assert delta is adv[0][0]
        expected_altered = torch.cat((embedding[:, :width] + delta, embedding[:, width:]), dim=1)
        with models.isolated_rng(x.device, **keys, stream="vat_dropout"), torch.no_grad():
            expected_logits = models.forward_from_embedding(model, expected_altered, current_masks)
        pre = rng(x.device)
        result = adv_forward(current, embedding, current_masks, delta, **kwargs)
        assert torch.equal(result, expected_logits) and same_rng(pre, rng(x.device))
        adv.append((delta, result.detach()))
        return result

    def observe_backward(loss, *args, **kwargs):
        objectives.append(loss.detach().clone())
        result = backward(loss, *args, **kwargs)
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in parameters.values())
        grads.append({name: param.grad.detach().clone() for name, param in parameters.items()})
        return result

    def observe_zero(*args, **kwargs):
        zero_flags.append(kwargs.get("set_to_none"))
        return zero_grad(*args, **kwargs)

    def observe_adam(*args, **kwargs):
        calls.append("adam")
        assert len(grads) == 1 + asam
        for name, param in parameters.items():
            assert torch.equal(param.grad, grads[-1][name]), name
            error = (param.detach() - originals[name]).abs().max().item()
            adam_errors.append(error)
            assert error < 1e-6 and (name in selected and asam or error == 0), (name, error)
        return adam(*args, **kwargs)

    def wrap_update(update, name):
        def observe():
            calls.append(name)
            return update()
        return observe

    with models.isolated_rng(x.device, **keys, stream="asam_clean_dropout"):
        second_clean_rng = rng(x.device)
    with ExitStack() as stack:
        stack.enter_context(patch.object(models, "clean_logits", side_effect=observe_clean))
        stack.enter_context(patch.object(models, "forward_clean_logits", side_effect=observe_teacher))
        stack.enter_context(patch.object(models, "vat_direction", side_effect=observe_probe))
        stack.enter_context(patch.object(models, "adversarial_logits", side_effect=observe_adv))
        stack.enter_context(patch.object(torch.Tensor, "backward", new=observe_backward))
        stack.enter_context(patch.object(optimizer, "step", side_effect=observe_adam))
        stack.enter_context(patch.object(optimizer, "zero_grad", side_effect=observe_zero))
        for shadow, name in zip(histories, ("fast", "teacher", "slow"), strict=True):
            stack.enter_context(patch.object(shadow, "update", side_effect=wrap_update(shadow.update, name)))
        for clone in (shadows.fast.model, shadows.slow.model, shadows.swa):
            stack.enter_context(patch.object(clone, "forward", side_effect=AssertionError("Inference clone used in training")))
        terms, actual_masks = worker.train_batch(model, optimizer, shadows, config, x, y, SEED, ACTIVE, step)
    assert calls == ["adam", "fast", "teacher", "slow"] and torch.equal(masks, actual_masks)
    assert len(clean) == len(adv) == len(grads) == len(objectives) == 1 + asam
    assert len(teacher) == len(probes) == 1 and zero_flags == [True] * (1 + asam)
    assert same_rng(expected_rng, rng(x.device)) and model.training
    radius = models.asam_radius(arm, ACTIVE)
    if asam:
        weighted_squares = [(originals[name].abs().clamp_min(1e-3) * grads[0][name]).square().sum()
                            for name in selected]
        global_norm = torch.stack(weighted_squares).sum().sqrt().clamp_min(1e-12)
        displacements = {}
        for name in selected:
            scale = originals[name].abs().clamp_min(1e-3)
            expected = radius * (scale.square() * grads[0][name]) / global_norm
            displacements[name] = expected
            torch.testing.assert_close(actual_e[name], (originals[name] + expected) - originals[name],
                                       rtol=1e-6, atol=1e-7)
        expected_norm = torch.stack([increment.square().sum() for increment in displacements.values()]).sum().sqrt()
        torch.testing.assert_close(terms.asam_pert_norm, expected_norm, rtol=1e-6, atol=1e-8)
        assert any(not torch.equal(grads[0][name], grads[1][name]) for name in parameters)
        assert torch.equal(terms.asam_loss, objectives[1])
    else:
        assert terms.asam_pert_norm is terms.asam_loss is None
    for i, (_, clean_logits) in enumerate(clean):
        supervised = F.binary_cross_entropy_with_logits(clean_logits, y)
        consistency = F.binary_cross_entropy_with_logits(adv[i][1], teacher[0].sigmoid())
        assert torch.equal(objectives[i], supervised + models.consistency_weight(arm, ACTIVE) * consistency)
        if i == 0:
            assert torch.equal(terms.supervised, supervised) and torch.equal(terms.vat, consistency)
            assert torch.equal(terms.loss, objectives[0])
    assert all(not param.requires_grad and param.grad is None for clone in shadow_models for param in clone.parameters())
    assert all(not clone.training for clone in shadow_models)
    with torch.no_grad():
        for shadow, expected in zip(histories, history_parameters, strict=True):
            torch._foreach_mul_(expected, shadow.rho)
            torch._foreach_add_(expected, tuple(model.parameters()), alpha=1 - shadow.rho)
            assert all(torch.equal(param, target) for param, target in zip(shadow.model.parameters(), expected, strict=True))
    assert any(not torch.equal(param, originals[name]) for name, param in parameters.items())
    emit("active_step", dataset=dataset, arm=arm, step=step, rows=len(x), optimizer_backwards=len(grads),
         teacher_forwards=len(teacher), probe_forwards=len(probes), shadow_updates=3, adam_steps=1,
         asam_params=len(selected) if asam else 0, asam_global_formula=asam,
         max_restore_error=max(adam_errors), second_gradient_at_adam=asam, private_streams_isolated=True,
         no_shadow_gradients=True, supervised_loss=float(terms.supervised), vat_loss=float(terms.vat),
         asam_loss=float(terms.asam_loss) if asam else None)


def check_swa(shadows, independent_snapshots):
    fast_state = shadows.fast.model.state_dict()
    current = {name: value.detach().cpu().clone() for name, value in fast_state.items()}
    independent_snapshots.append(current)
    before = rng(next(shadows.fast.model.parameters()).device)
    shadows.snapshot_fast()
    assert same_rng(before, rng(next(shadows.fast.model.parameters()).device))
    assert all(torch.equal(fast_state[name].detach().cpu(), current[name]) for name in current)
    retained = shadows.snapshots
    assert isinstance(retained, deque) and retained.maxlen == 5
    assert len(retained) == min(len(independent_snapshots), 5)
    for stored, expected in zip(retained, independent_snapshots[-5:], strict=True):
        assert tuple(stored) == tuple(expected)
        for name, value in stored.items():
            assert value.device.type == "cpu" and not value.requires_grad
            assert torch.equal(value, expected[name]) and value.data_ptr() != expected[name].data_ptr()
    for name, actual in shadows.swa.state_dict().items():
        values = [snapshot[name] for snapshot in independent_snapshots[-5:]]
        expected = torch.stack(values).mean(dim=0) if values[0].is_floating_point() else values[0]
        assert torch.equal(actual.detach().cpu(), expected), name
    assert not shadows.swa.training and all(not p.requires_grad and p.grad is None for p in shadows.swa.parameters())


def check_readouts(bundle, config, model, shadows, device):
    clean_forward, combine = models.forward_clean_logits, models.mh_logits
    validation_metrics = worker.validation_metrics
    individual = (p.ONLINE, p.FAST, p.TEACHER, p.SLOW, p.SWA)
    estimators = dict(zip(individual, (model, shadows.fast.model, shadows.teacher.model,
                                      shadows.slow.model, shadows.swa), strict=True))
    by_estimator = {model: name for name, model in estimators.items()}
    expected = {name: [] for name in p.READOUTS}
    logits, calls, scored = {}, [], []

    def observe(estimator, x, masks):
        assert not estimator.training and torch.is_inference_mode_enabled()
        name = by_estimator[estimator]
        z = clean_forward(estimator, x, masks)
        logits[name] = z
        expected[name].append(z.sigmoid().cpu().numpy())
        calls.append(name)
        return z

    def mix(z_fast, z_slow):
        assert z_fast is logits[p.FAST] and z_slow is logits[p.SLOW]
        reference = .5 * (z_fast + z_slow)
        actual = combine(z_fast, z_slow)
        assert torch.equal(actual, reference)
        expected[p.MH_LOGIT].append(reference.sigmoid().cpu().numpy())
        return actual

    def score(actual_bundle, probabilities):
        assert actual_bundle is bundle
        matches = [name for name in p.READOUTS if name not in scored and all(
            np.array_equal(a, b) for a, b in zip(expected[name], probabilities, strict=True)
        )]
        # Fast can equal a first snapshot, so preserve evaluator readout order when choosing a match.
        assert matches, len(scored)
        scored.append(matches[0])
        return validation_metrics(actual_bundle, probabilities)

    before = rng(device)
    model.train()
    model_hashes = {name: baseline.state_digest(estimator.state_dict()) for name, estimator in estimators.items()}
    with (
        patch.object(models, "forward_clean_logits", side_effect=observe),
        patch.object(models, "mh_logits", side_effect=mix),
        patch.object(worker, "validation_metrics", side_effect=score),
    ):
        evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, ACTIVE)
    assert same_rng(before, rng(device))
    batches = math.ceil(len(bundle.val_y) / 40960)
    assert len(calls) == 5 * batches and all(calls.count(name) == batches for name in individual)
    assert tuple(evaluated) == p.READOUTS and set(scored) == set(p.READOUTS)
    assert model.training and all(not estimator.training for estimator in estimators.values() if estimator is not model)
    for name, estimator in estimators.items():
        assert evaluated[name]["model_hash"] == model_hashes[name] == baseline.state_digest(estimator.state_dict())
    assert evaluated[p.MH_LOGIT]["model_hash"] == p.digest([model_hashes[p.FAST], model_hashes[p.SLOW]])
    for row in evaluated.values():
        assert all(math.isfinite(row[key]) for key in (*p.METRICS, *p.COUNTS))
        assert row["macro_auc"] == np.mean([row[f"{cell}_auc"] for cell in p.CELLS])
        assert row["macro_logloss"] == np.mean([row[f"{cell}_logloss"] for cell in p.CELLS])
        for cell in p.CELLS:
            domain, task = int(cell[1]), int(cell[3])
            domain_rows = bundle.val_x[:, -1] == domain
            assert row[f"{cell}_n"] == int(domain_rows.sum())
            assert row[f"{cell}_positives"] == int(bundle.val_y[domain_rows, task].sum())
    emit("validation_readouts", dataset=config["dataset"], arm=config["arm"], readouts=list(evaluated),
         validation_rows=len(bundle.val_y), batches=batches, model_forwards=len(calls),
         exact_fast_slow_logit_mean=True, frozen_cell_populations=True, model_state_and_rng_preserved=True)


def check_active_arm(bundle, dataset, arm, state, reference, device, monitor):
    config, model, optimizer, shadows, _ = state
    order = p.epoch_order(dataset, SEED, ACTIVE, bundle)
    assert p.ordered_row_hash(dataset, order, bundle) == reference["order_hashes"][ACTIVE]
    tail_size = 116 if dataset == p.KUAI else 423
    assert len(order) % 1024 == tail_size
    x, y = real_batch(bundle, order, slice(1024), device)
    tx, ty = real_batch(bundle, order, slice(-tail_size, None), device)
    assert len(x) == 1024 and len(tx) == tail_size
    check_native_logits(model, x)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 3 * p.UPDATES[dataset] + 1
    check_probe(model, shadows.teacher.model, x, dataset, step)
    check_active(model, optimizer, shadows, config, x, y, step)
    monitor.checkpoint(device)
    check_active(model, optimizer, shadows, config, tx, ty, ACTIVE * p.UPDATES[dataset])

    # Audit the rolling averaging primitive with six distinct snapshots from real updates.
    # Earlier native epoch-end snapshots were independently evaluated in the parity check.
    shadows.snapshots.clear()
    expected = []
    for offset in range(6):
        batch = slice((offset + 1) * 1024, (offset + 2) * 1024)
        next_x, next_y = real_batch(bundle, order, batch, device)
        terms, _ = worker.train_batch(model, optimizer, shadows, config, next_x, next_y, SEED, ACTIVE,
                                      step + offset + 1)
        assert torch.isfinite(terms.loss)
        check_swa(shadows, expected)
    assert all(any(not torch.equal(left[name], right[name]) for name in left)
               for left, right in zip(expected, expected[1:]))
    assert any(not torch.equal(
        torch.stack([snapshot[name] for snapshot in expected[:5]]).mean(dim=0),
        shadows.swa.state_dict()[name].detach().cpu(),
    ) for name in expected[0] if expected[0][name].is_floating_point())
    emit("swa_rollover", dataset=dataset, arm=arm, snapshots_generated=6, snapshots_retained=5,
         cpu_storage=True, exact_mean_at_each_snapshot=True, oldest_evicted=True)
    check_readouts(bundle, config, model, shadows, device)


def check_ml_clean(bundle, config, model, optimizer, shadows, device):
    order = p.epoch_order(p.ML, SEED, 1, bundle)
    model.train()
    with (
        patch.object(models, "vat_direction", side_effect=AssertionError("Probe used in clean warmup")),
        patch.object(models, "forward_clean_logits", side_effect=AssertionError("Teacher used in clean warmup")),
    ):
        for step in range(1, 17):
            x, y = real_batch(bundle, order, slice((step - 1) * 1024, step * 1024), device)
            terms, _ = worker.train_batch(model, optimizer, shadows, config, x, y, SEED, 1, step)
            assert torch.equal(terms.loss, terms.supervised)
            assert terms.vat is terms.asam_loss is terms.asam_pert_norm is None
    emit("movielens_clean_debug", dataset=p.ML, arm=config["arm"], steps=16, rows=16 * 1024)


def record_failure(failures, dataset, arm, section, exc):
    details = dict(dataset=dataset, arm=arm, section=section, error_type=type(exc).__name__, error=str(exc))
    failures.append(details)
    emit("failure", **details)
    traceback.print_exc()
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        raise exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--section", choices=("all", "parity", "active"), default="all")
    parser.add_argument("--arm", choices=p.ARMS)
    parser.add_argument("--dataset", choices=(p.ML, p.KUAI))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        parser.error("CUDA_VISIBLE_DEVICES must be the requested GPU UUID")
    ensure_running()
    blocked_opens = install_file_audit()
    torch.set_num_threads(1)
    check_no_weights()
    check_schedules()
    failures = []
    datasets = (p.KUAI,) if args.section == "parity" else (p.ML, p.KUAI)
    if args.dataset:
        datasets = tuple(dataset for dataset in datasets if dataset == args.dataset)
    if not datasets:
        parser.error("Native parity applies to KuaiRand")
    with ResourceMonitor(args.gpu_uuid) as monitor:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        assert "GPU-" + str(props.uuid).removeprefix("GPU-") == args.gpu_uuid
        torch.empty(1, device=device)
        emit("cuda_preflight", seed=SEED, name=props.name, torch=torch.__version__, cuda=torch.version.cuda,
             **monitor.checkpoint(device))
        p.verify_local_sources()
        reference_document = p.preflight()[0] if p.ML in datasets else None
        for dataset in datasets:
            monitor.checkpoint(device)
            bundle = p.load_inputs(dataset, p.INPUT_ROOT)
            reference = p.verify_reference_receipt(dataset, p.REFERENCE_MANIFEST, SEED)
            if dataset == p.ML:
                check_ml_exposure(bundle, reference_document)
            for arm in (args.arm,) if args.arm else p.ARMS:
                monitor.checkpoint(device)
                state = build(bundle, dataset, arm, device)
                assert torch.backends.cuda.matmul.fp32_precision == torch.backends.cudnn.conv.fp32_precision == "ieee"
                with torch.autocast("cuda", enabled=False):
                    if dataset == p.KUAI and args.section != "active":
                        try:
                            check_parity(bundle, arm, *state, reference, device, monitor)
                        except Exception as exc:
                            record_failure(failures, dataset, arm, "parity", exc)
                    if args.section != "parity":
                        monitor.checkpoint(device)
                        try:
                            if dataset == p.ML:
                                check_ml_clean(bundle, *state[:-1], device)
                            check_active_arm(bundle, dataset, arm, state, reference, device, monitor)
                        except Exception as exc:
                            record_failure(failures, dataset, arm, "active", exc)
                del state
                torch.cuda.empty_cache()
                emit("arm_resources", dataset=dataset, arm=arm, **monitor.checkpoint(device))
            del bundle
        check_no_weights()
        assert not blocked_opens, blocked_opens
        emit("failed" if failures else "passed", seed=SEED, section=args.section, datasets=list(datasets),
             arms=[args.arm] if args.arm else list(p.ARMS), failures=failures,
             test_access_count=0, saved_weight_count=0, peak_session_process_residency_mib=monitor.peak,
             **monitor.checkpoint(device))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
