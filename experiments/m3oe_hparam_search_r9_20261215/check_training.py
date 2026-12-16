"""Exercise the pinned Round 9 methods on natural seed-2022 Train and Validation."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

from . import provenance as p

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import views
from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7
from experiments.m3oe_havat_r5_20261215 import models as r5_models
from experiments.m3oe_dsmh_cross_r7_20261215 import models as r7_models

from . import models, worker

SEED = 2022
ACTIVE = 4
BUDGET_MIB = 8192
A00_DEBUG_ROOM_MIB = 5500
WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle", ".onnx"}
CONTROLS = ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
ROOTS = (p.REPO, Path("/home/xzf/Code/phase0-3_tvg_rm_20261116"))
A00_ARMS = ("A00_HAVAT_005", "A00_HAVAT_010", "A00_HAVAT_015")
COMMON_ARMS = {
    "EPS_004": {"eps_rel": .04}, "EPS_007": {"eps_rel": .07},
    "LAM_035": {"lambda_max": .35}, "LAM_200": {"lambda_max": 2.},
    "RHO_T_9980": {"rho_teacher": .998}, "RHO_T_9998": {"rho_teacher": .9998},
    "ASAM_0005": {"method": "asam", "asam_rho_max": .005},
    "ASAM_0015": {"method": "asam", "asam_rho_max": .015},
    "PGD2_010": {"method": "pgd2"}, "SYM_HIST_010": {"method": "sym_hist"},
}
PARITY_ARM = "PGD2_010"


def emit(check, **fields):
    print(json.dumps(dict(check=check, **fields), allow_nan=False), flush=True)


def ensure_running():
    paths = (Path("."), Path("artifacts") / p.HERE.name, p.REPORT.relative_to(p.REPO),
             Path("research_reports") / p.HERE.name, p.HERE.relative_to(p.REPO),
             p.INSTANCE.relative_to(p.REPO), p.ROUND.relative_to(p.REPO),
             (p.ROUND / "artifacts").relative_to(p.REPO))
    for root in (*ROOTS, Path("/home_new/xzf/scheme1_decoupled_anchor_20261209")):
        assert root.is_dir(), root
        for directory in paths:
            for marker in CONTROLS:
                path = root / directory / marker
                if path.exists():
                    raise RuntimeError(f"Stop control is active at {path}")


def smi(query):
    rows = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=10)
    return [tuple(value.strip() for value in row.split(",")) for row in rows.splitlines() if row]


class ResourceMonitor:
    def __init__(self, uuid):
        self.uuid = uuid
        self.pid = str(os.getpid())
        self.peak = 0
        self.failure = None
        self.done = Event()
        self.thread = Thread(target=self.poll, name="r9-debug-resources")

    def sample(self):
        ensure_running()
        fields = next(row[1:] for row in smi(
            "--query-gpu=uuid,memory.used,memory.total,power.draw,power.limit"
        ) if row[0] == self.uuid)
        used, total, power, limit = map(float, fields)
        ram = {key: int(value.split()[0]) for key, value in
               (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
               if key in ("MemAvailable", "MemTotal")}
        session_residency = 0
        own_residency = 0
        for uuid, pid, memory in smi("--query-compute-apps=gpu_uuid,pid,used_memory"):
            if uuid != self.uuid:
                continue
            if pid == self.pid:
                own_residency = int(memory)
                session_residency += own_residency
                continue
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes()
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if p.HERE.name.encode() in command:
                session_residency += int(memory)
        self.peak = max(self.peak, session_residency)
        sample = dict(gpu_uuid=self.uuid, pid=int(self.pid), used_mib=used, total_mib=total,
                      power_w=power, power_limit_w=limit, host_ram_fraction=1 - ram["MemAvailable"] / ram["MemTotal"],
                      process_residency_mib=own_residency, session_residency_mib=session_residency)
        if not (sample["host_ram_fraction"] < .90 and session_residency <= BUDGET_MIB):
            emit("resource_limit", **sample)
            raise RuntimeError("Debug RAM or session GPU limit exceeded")
        return sample

    def poll(self):
        while not self.done.wait(3):
            try:
                self.sample()
            except Exception as exc:
                self.failure = exc
                return

    def checkpoint(self, device):
        if self.failure is not None:
            raise RuntimeError("Debug resource monitoring stopped") from self.failure
        torch.cuda.synchronize(device)
        sample = self.sample()
        assert sample["process_residency_mib"] > 0
        return sample | dict(cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 1024 ** 2)

    def __enter__(self):
        sample = self.sample()
        assert sample["used_mib"] < .85 * sample["total_mib"], sample
        assert sample["power_w"] < .85 * sample["power_limit_w"], sample
        assert sample["session_residency_mib"] == 0, sample
        assert sample["total_mib"] - sample["used_mib"] >= A00_DEBUG_ROOM_MIB, sample
        emit("admission", **sample)
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.done.set()
        self.thread.join()


def install_file_audit():
    attempts = []

    def audit(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0]))
        write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if ("test" in path.parts or path.name in ("TEST_ENDPOINTS.csv", "04_HUMAN_RESEARCH_REVIEW.md")
                or (write and path.suffix.lower() in WEIGHTS)):
            attempts.append(str(path))
            raise AssertionError(f"Protected artifact access attempted at {path}")

    sys.addaudithook(audit)
    return attempts


def check_no_weights():
    for root in (p.HERE, p.REPORT):
        for directory, children, names in os.walk(root):
            children[:] = [name for name in children if name != "test"]
            assert all(Path(name).suffix.lower() not in WEIGHTS for name in names), directory


def check_configuration():
    a00 = dict(profile="a00", batch_size=40960, lr=.01, dropout=0., steps_per_epoch=20,
               expected_short_batch=21927, rho=.9828205985452511, rho_teacher=.9913731318)
    matrix = {
        p.KUAI: COMMON_ARMS | {"EPS_013": {"eps_rel": .13}},
        p.ML: COMMON_ARMS | {"EPS_015": {"eps_rel": .15}, "EPS_025": {"eps_rel": .25},
                            "WD_3E4": {"weight_decay": .0003}, "WD_1E3": {"weight_decay": .001}}
              | {arm: a00 | {"eps_rel": eps} for arm, eps in zip(A00_ARMS, (.05, .10, .15), strict=True)},
    }
    assert p.SEEDS == (SEED,) and tuple(p.EPOCHS) == tuple(range(1, 51))
    for dataset, arms in matrix.items():
        assert set(p.ARMS_BY_DATASET[dataset]) == set(arms)
        kr = dataset == p.KUAI
        for arm, overrides in arms.items():
            expected = dict(profile="small_batch", method="havat", dataset=dataset, arm=arm,
                            batch_size=1024, eval_batch_size=40960, epochs=50, lr=.001, dropout=.30,
                            weight_decay=1e-5 if kr else 1e-4, temperature=1., xi=.01, eps_rel=.10,
                            lambda_max=1., rho=.999, rho_teacher=.9995, asam_rho_max=None,
                            steps_per_epoch=1960 if kr else 782, expected_short_batch=116 if kr else 423,
                            non_domain_width=528 if kr else 96, optimizer="Adam", decoupled_weight_decay=False,
                            fast_training_feedback=False, teacher_training_feedback=True, slow_training_feedback=False,
                            clean_supervised_kernel="probability_bce" if kr else "bce_with_logits",
                            active_supervised_kernel="bce_with_logits") | overrides
            expected["rho_slow"] = .5 ** (1 / (3 * expected["steps_per_epoch"]))
            config = worker.configuration(SimpleNamespace(dataset=dataset, arm=arm))
            assert config == p.arm_config(dataset, arm)
            assert all(config[key] == value for key, value in expected.items()), (expected, config)
            assert p.ema_coefficients(dataset, arm) == tuple(expected[name] for name in ("rho", "rho_teacher", "rho_slow"))
            for epoch in p.EPOCHS:
                ramp = min(1., max(0., (epoch - 3) / 6))
                active = epoch >= ACTIVE
                method = expected["method"]
                asam = active and method == "asam"
                assert models.consistency_weight(arm, epoch) == ramp * expected["lambda_max"]
                assert models.epsilon_relative(arm, epoch) == (expected["eps_rel"] if active else None)
                assert models.asam_radius(arm, epoch) == (ramp * expected["asam_rho_max"] if asam else None)
                assert worker.native_clean(config, epoch) is (kr and not active)
                rows, updates = p.EXPOSURE[dataset], expected["steps_per_epoch"]
                probes = int(active) * (2 if method == "pgd2" else 1)
                passes = dict(embedding=1 + asam, natural=1 + asam, probe=probes,
                              perturbed=int(active) + asam, teacher=int(active))
                counts = {f"{name}_{unit}": count * number for name, count in passes.items()
                          for unit, number in (("rows", rows), ("forwards", updates))}
                assert worker.forward_counts(rows, updates, active, config) == counts
            shadows = SimpleNamespace(fast_updates=0, teacher_updates=0, slow_updates=0)
            for epoch in (1, 3, 4):
                native = kr and epoch <= 3
                with (patch.object(worker, "train_clean_fixed1", side_effect=RuntimeError("native routing")) as clean,
                      patch.object(worker, "train_logits_epoch", side_effect=RuntimeError("logits routing")) as logits):
                    try:
                        worker.train_epoch(None, None, None, shadows, config, SEED, epoch, 0, None, None)
                    except RuntimeError as exc:
                        assert str(exc) == ("native routing" if native else "logits routing")
                    else:
                        raise AssertionError("Training path did not dispatch")
                assert (clean.call_count, logits.call_count) == (int(native), int(not native))
        emit("configuration_schedules_routing", dataset=dataset, arms=sorted(arms), epochs=50,
             native_probability_bce_epochs=[1, 2, 3] if kr else [], logits_bce_from=4 if kr else 1)


def build(bundle, dataset, arm, device):
    config = worker.configuration(SimpleNamespace(dataset=dataset, arm=arm))
    model = worker.initialize_model(bundle, dataset, arm, SEED, device)
    parameter_count = sum(param.numel() for param in model.parameters())
    init = baseline.state_digest(model.state_dict())
    assert init == p.base_init_hash(dataset, SEED)
    assert parameter_count == (1_614_254 if dataset == p.KUAI else 773_470)
    assert type(model) is views.MDMTRec
    assert model.non_domain_width == config["non_domain_width"] and not hasattr(model, "cross")
    dropout = [layer.p for layer in model.modules() if isinstance(layer, nn.Dropout)]
    assert (not dropout) if arm in A00_ARMS else (dropout and set(dropout) == {.30})
    optimizer = worker.make_optimizer(model, config)
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["betas"], group["eps"], group["weight_decay"]) == (
        config["lr"], (.9, .999), 1e-8, config["weight_decay"],
    )
    assert not group["decoupled_weight_decay"] and not group["amsgrad"] and group["fused"] is None
    assert [id(param) for param in group["params"]] == [id(param) for param in model.parameters()]
    assert all(param.dtype == torch.float32 and param.requires_grad for param in model.parameters())
    shadows = worker.TripleShadow(model, config)
    histories = (shadows.fast, shadows.teacher, shadows.slow)
    clones = tuple(shadow.model for shadow in histories)
    assert tuple(shadow.rho for shadow in histories) == p.ema_coefficients(dataset, arm)
    assert all(not clone.training and init == baseline.state_digest(clone.state_dict()) for clone in clones)
    assert all(not param.requires_grad and param.grad is None for clone in clones for param in clone.parameters())
    for tensors in zip(*(member.parameters() for member in (model, *clones)), strict=True):
        assert len({param.data_ptr() for param in tensors}) == 4
    emit("initialization", dataset=dataset, arm=arm, device=str(device), init_hash=init,
         parameters=parameter_count, dropout_layers=len(dropout), dropout_values=sorted(set(dropout)),
         ema_coefficients=p.ema_coefficients(dataset, arm))
    return config, model, optimizer, shadows, init


def rng(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device)) if device.type == "cuda" else (torch.get_rng_state(),)


def same_rng(left, right):
    return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def real_batch(bundle, order, selection, device):
    rows = np.asarray(order)[selection]
    return tuple(torch.as_tensor(array[rows], device=device) for array in (bundle.train_x, bundle.train_y))


def order_at(dataset, arm, bundle, epoch):
    generator = p.make_order_generator(dataset, arm, SEED)
    if generator is None:
        return p.epoch_order(dataset, SEED, epoch, bundle, arm=arm)
    order = None
    for index in range(1, epoch + 1):
        order = p.epoch_order(dataset, SEED, index, bundle, arm=arm, loader=generator)
    return order


def check_orders(bundle, document):
    before = rng(torch.device("cpu"))
    expected_digests = {
        "EPS_004": "20120f284430b3cbaa07f6a05e920332c6bc2890c7f1b8e917751f27e214e73f",
        "A00_HAVAT_010": "e5df38916be54a076706252e6f930258ebfaa76ace646e6a5d7b976e6662fcfd",
    }
    for representative, expected_digest in expected_digests.items():
        expected = tuple(p.expected_orders(document, p.ML, representative, SEED))
        loader = p.make_order_generator(p.ML, representative, SEED)
        new_orders = [p.ordered_row_hash(p.ML, p.epoch_order(
            p.ML, SEED, epoch, bundle, arm=representative, loader=loader), bundle) for epoch in p.EPOCHS]
        assert tuple(new_orders) == expected and p.digest(new_orders) == expected_digest
        matching = [arm for arm in p.ARMS_BY_DATASET[p.ML] if (arm in A00_ARMS) == (representative in A00_ARMS)]
        assert all(tuple(p.expected_orders(document, p.ML, arm, SEED)) == expected for arm in matching)
        emit("movielens_orders", representative=representative, arms=sorted(matching), orders=len(new_orders),
             order_list_digest=expected_digest, first=new_orders[0], fourth=new_orders[3], last=new_orders[-1])
    assert same_rng(before, rng(torch.device("cpu")))


def assert_clean_terms(terms):
    assert torch.equal(terms.loss, terms.supervised)
    assert all(value is None for value in (terms.vat, terms.clean_hist, terms.asam_loss, terms.asam_pert_norm,
                                          terms.grad_nonzero, terms.abs_difference))


def check_clean_batch(bundle, state, device):
    config, model, optimizer, shadows, _ = state
    order = order_at(config["dataset"], config["arm"], bundle, 1)
    x, y = real_batch(bundle, order, slice(config["batch_size"]), device)
    with (patch.object(models, "vat_direction", side_effect=AssertionError("VAT used during warmup")),
          patch.object(models, "pgd2_direction", side_effect=AssertionError("PGD2 used during warmup")),
          patch.object(models, "forward_clean_logits", side_effect=AssertionError("Teacher used during warmup"))):
        terms, _ = worker.train_batch(model, optimizer, shadows, config, x, y, SEED, 1, 1)
    assert_clean_terms(terms)
    assert shadows.fast_updates == shadows.teacher_updates == shadows.slow_updates == 1
    emit("clean_batch", dataset=config["dataset"], arm=config["arm"], rows=len(y), device=str(device),
         supervised_loss=float(terms.supervised))


def check_parity(bundle, state, reference, device, monitor):
    config, model, optimizer, shadows, init = state
    assert init == reference["init_hash"] == reference["wd_record"]["init_hash"]
    step = 0
    for epoch in (1, 2, 3):
        monitor.checkpoint(device)
        expected = reference["order_hashes"][epoch]
        train = worker.train_epoch(bundle, model, optimizer, shadows, config, SEED, epoch, step, device, expected)
        step = train["optimizer_steps"]
        assert step == epoch * 1960 and train["exposure_rows"] == 2_006_132
        assert train["row_order_hash"] == expected and train["lambda"] == 0
        assert all(train[name] is None for name in ("train_vat_loss", "train_clean_hist_loss", "train_asam_loss"))
        assert train["probe_forwards"] == train["teacher_forwards"] == train["perturbed_forwards"] == 0
        proof = None
        if epoch in (1, 3):
            evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, epoch)
            assert tuple(evaluated) == p.READOUTS
            for name in (p.ONLINE, p.FAST):
                evaluated[name].update(init_hash=init, row_order_hash=expected)
            proof = p.fixed1_parity_proof(reference["wd_record"], epoch)
            p.verify_fixed1_parity(reference["wd_record"], proof, evaluated, train, epoch)
            _, _, frozen = p.fixed1_epoch_reference(reference["wd_record"], epoch)
            fields = ("init_hash", "model_hash", "row_order_hash", *p.METRICS, *p.COUNTS)
            for name in (p.ONLINE, p.FAST):
                assert all(evaluated[name][field] == frozen[name][field] for field in fields)
        emit("kuairand_native_clean", arm=config["arm"], epoch=epoch, optimizer_steps=step,
             exposure_rows=train["exposure_rows"], row_order_hash=expected,
             supervised_loss=train["train_sup_loss"], train_seconds=train["train_seconds"], proof=proof,
             **monitor.checkpoint(device))


def check_native_a00(bundle, state, x):
    config, model, _, _, init = state
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        native = views.make_model(bundle, r7.source_config()["datasets"][p.ML])
    assert init == baseline.state_digest(native.state_dict())
    assert tuple((name, type(module)) for name, module in model.named_modules()) == tuple(
        (name, type(module)) for name, module in native.named_modules()
    )
    assert model.field_slices["domain_indicator"] == (96, 112)
    assert model.field_slices["age"] == (112, 113)
    model.eval()
    with torch.no_grad():
        probability, logits = models.native_probabilities_and_logits(model, x, models.membership(x[:, -1]))
        raw = models.forward_clean_logits(model, x, models.membership(x[:, -1]))
    assert torch.equal(probability, logits.sigmoid()) and torch.equal(logits, raw)
    model.train()
    emit("native_a00_topology", arm=config["arm"], type=type(native).__name__, dropout_layers=0,
         domain_slice=[96, 112], age_slice=[112, 113], exact_clean_logits=True)


def check_projection(model, teacher, x, dataset, step):
    masks = models.membership(x[:, -1])
    width = model.non_domain_width
    keys = dict(dataset=dataset, seed=SEED, epoch=ACTIVE, step=step)
    model.train()
    with torch.no_grad():
        embedding = models.embed(model, x)
        target = models.forward_clean_logits(teacher, x, masks).sigmoid()
    sample = rng(x.device)
    source = r5_models.stream_key if dataset == p.KUAI else r7_models.stream_key
    source_keys = keys if dataset == p.ML else {name: value for name, value in keys.items() if name != "dataset"}
    for namespace in ("vat_dir", "vat_dropout"):
        assert models.stream_key(**keys, stream=namespace) == source(**source_keys, stream=namespace)
    expected_seed = models.derive_seed(source(**source_keys, stream="vat_dir"))
    generator = torch.Generator(device=x.device).manual_seed(expected_seed)
    gaussian = torch.randn(embedding[:, :width].shape, generator=generator, device=x.device)
    unit = lambda value: value / value.norm(dim=1, keepdim=True).clamp_min(1e-8)
    direction = unit(gaussian)
    scale = embedding[:, :width].norm(dim=1, keepdim=True).clamp_min(1e-6)
    delta = .01 * scale * direction
    forward = models.forward_from_embedding
    probe_inputs = []
    gradients = []
    model.eval()
    for _ in range(2):
        delta = delta.detach().requires_grad_(True)
        features = torch.cat((embedding[:, :width] + delta, embedding[:, width:]), dim=1)
        probe_inputs.append(features.detach())
        objective = F.binary_cross_entropy_with_logits(forward(model, features, masks), target)
        gradient, = torch.autograd.grad(objective, delta)
        gradients.append(gradient)
        delta = delta.detach() + (.05 * scale) * unit(gradient)
    model.train()
    radius = .10 * scale
    norms = delta.norm(dim=1, keepdim=True)
    expected = delta * torch.minimum(torch.ones_like(radius), radius / norms.clamp_min(1e-8))
    observed = []

    def observe(current, altered, current_masks):
        assert current is model and not current.training
        assert all(not module.training for module in current.modules())
        assert torch.equal(current_masks, masks)
        assert torch.equal(altered[:, width:], embedding[:, width:])
        observed.append(altered.detach())
        return forward(current, altered, current_masks)

    with patch.object(models, "forward_from_embedding", side_effect=observe):
        actual = models.pgd2_direction(model, embedding, masks, target, **keys)
    assert len(observed) == 2
    assert all(torch.equal(value, expect) for value, expect in zip(observed, probe_inputs, strict=True))
    assert torch.equal(actual.emb_random, direction) and torch.equal(actual.emb_scale, scale)
    assert torch.equal(actual.emb_gradient, gradients[-1])
    assert torch.equal(actual.emb_adversarial, expected)
    assert bool((actual.emb_adversarial.norm(dim=1, keepdim=True) <= radius * (1 + 2e-7)).all())
    assert all(not tensor.requires_grad for tensor in actual)
    repeated = models.pgd2_direction(model, embedding, masks, target, **keys)
    assert all(torch.equal(a, b) for a, b in zip(actual, repeated, strict=True))
    assert all(param.grad is None for param in model.parameters())
    with patch.object(models, "forward_from_embedding", side_effect=RuntimeError("injected probe failure")):
        try:
            models.pgd2_direction(model, embedding, masks, target, **keys)
        except RuntimeError as exc:
            assert str(exc) == "injected probe failure"
        else:
            raise AssertionError("Probe failure did not propagate")
    assert all(module.training for module in model.modules()) and same_rng(sample, rng(x.device))
    emit("pgd2_projection", dataset=dataset, device=str(x.device), rows=len(x), probe_steps=2,
         projected_rows=int((norms > radius).sum()), exact_projection=True, private_rng_preserved=True,
         unchanged_domain_and_age_slice=True, training_mode_restored_on_exception=True)


def check_active(state, x, y, step):
    config, model, optimizer, shadows, _ = state
    dataset, arm, method = (config[key] for key in ("dataset", "arm", "method"))
    asam, pgd, sym = (method == value for value in ("asam", "pgd2", "sym_hist"))
    keys = dict(dataset=dataset, seed=SEED, epoch=ACTIVE, step=step)
    masks = models.membership(x[:, -1])
    assert torch.equal(masks, torch.stack([x[:, -1] == domain for domain in range(3)]))
    parameters = dict(model.named_parameters())
    originals = {name: param.detach().clone() for name, param in parameters.items()}
    subset = {name: param for name, param in parameters.items()
              if param.requires_grad and param.ndim >= 2 and not name.startswith("embedding.")}
    assert tuple(models.asam_parameters(model)) == tuple(subset.items())
    assert len(subset) == 33 and sum(param.numel() for param in subset.values()) == (
        1_563_008 if dataset == p.KUAI else 569_984
    )
    histories = (shadows.fast, shadows.teacher, shadows.slow)
    initial_histories = [tuple(param.detach().clone() for param in shadow.model.parameters()) for shadow in histories]
    clean, adv, target, directions, probe_calls, objectives, gradients, calls, zeroes = ([] for _ in range(9))
    displacements = {}
    clean_forward, adv_forward = models.clean_logits, models.adversarial_logits
    teacher_forward, embedding_forward = models.forward_clean_logits, models.forward_from_embedding
    probe_name = "pgd2_direction" if pgd else "vat_direction"
    probe_forward = getattr(models, probe_name)
    adam, clear, backward = optimizer.step, optimizer.zero_grad, torch.Tensor.backward
    model.train()
    before = rng(x.device)
    devices = [x.device.index] if x.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        clean_forward(model, models.embed(model, x), masks)
        expected_rng = rng(x.device)
    assert same_rng(before, rng(x.device))
    with models.isolated_rng(x.device, **keys, stream="asam_clean_dropout"):
        second_rng = rng(x.device)

    def observe_clean(current, embedding, current_masks):
        assert current is model and current.training and embedding.requires_grad
        if clean:
            assert asam and all(param.grad is None for param in parameters.values())
            assert same_rng(second_rng, rng(x.device))
            for name, param in parameters.items():
                if name in subset:
                    displacements[name] = param.detach() - originals[name]
                else:
                    assert torch.equal(param, originals[name]), name
        result = clean_forward(current, embedding, current_masks)
        clean.append((embedding.detach(), result[0].detach()))
        return result

    def observe_teacher(current, data, current_masks):
        assert current is shadows.teacher.model and data is x and torch.equal(current_masks, masks)
        assert not current.training and not torch.is_grad_enabled()
        result = teacher_forward(current, data, current_masks)
        target.append(result.sigmoid())
        return result

    def observe_probe(current, embedding, current_masks, teacher_target, **kwargs):
        assert current is model and current.training and kwargs == keys
        assert len(target) == 1 and not teacher_target.requires_grad and torch.equal(teacher_target, target[0])
        result = probe_forward(current, embedding, current_masks, teacher_target, **kwargs)
        directions.append(result)
        return result

    def observe_embedding(current, altered, current_masks):
        if current is model and not current.training:
            probe_calls.append(True)
        return embedding_forward(current, altered, current_masks)

    def observe_adv(current, embedding, current_masks, delta, **kwargs):
        assert current is model and current.training and kwargs == keys and not delta.requires_grad
        assert embedding.requires_grad and torch.equal(embedding.detach(), clean[len(adv)][0])
        direction = directions[0]
        expected = direction.emb_adversarial
        if not pgd:
            expected = (config["eps_rel"] * direction.emb_scale) * expected
        assert torch.equal(delta, expected)
        if adv:
            assert delta is adv[0][0]
        with models.isolated_rng(x.device, **keys, stream="vat_dropout"), torch.no_grad():
            width = model.non_domain_width
            input_view = torch.cat((embedding[:, :width] + delta, embedding[:, width:]), dim=1)
            expected_logits = embedding_forward(model, input_view, current_masks)
        before_adv = rng(x.device)
        result = adv_forward(current, embedding, current_masks, delta, **kwargs)
        assert torch.equal(result, expected_logits) and same_rng(before_adv, rng(x.device))
        adv.append((delta, result.detach()))
        return result

    def observe_backward(loss, *args, **kwargs):
        objectives.append(loss.detach())
        result = backward(loss, *args, **kwargs)
        gradients.append({name: param.grad.detach().clone() for name, param in parameters.items()})
        return result

    def observe_zero(*args, **kwargs):
        zeroes.append(kwargs.get("set_to_none"))
        return clear(*args, **kwargs)

    def observe_adam(*args, **kwargs):
        calls.append("adam")
        for name, param in parameters.items():
            assert torch.equal(param, originals[name]), name
            assert torch.equal(param.grad, gradients[-1][name]) and bool(torch.isfinite(param.grad).all()), name
        return adam(*args, **kwargs)

    def observe_update(update, name):
        def call():
            calls.append(name)
            return update()
        return call

    with ExitStack() as stack:
        for name, function in (("clean_logits", observe_clean), ("forward_clean_logits", observe_teacher),
                               (probe_name, observe_probe), ("forward_from_embedding", observe_embedding),
                               ("adversarial_logits", observe_adv)):
            stack.enter_context(patch.object(models, name, side_effect=function))
        stack.enter_context(patch.object(torch.Tensor, "backward", new=observe_backward))
        stack.enter_context(patch.object(optimizer, "step", side_effect=observe_adam))
        stack.enter_context(patch.object(optimizer, "zero_grad", side_effect=observe_zero))
        for shadow, name in zip(histories, ("fast", "teacher", "slow"), strict=True):
            stack.enter_context(patch.object(shadow, "update", side_effect=observe_update(shadow.update, name)))
        terms, actual_masks = worker.train_batch(model, optimizer, shadows, config, x, y, SEED, ACTIVE, step)
    assert calls == ["adam", "fast", "teacher", "slow"] and torch.equal(masks, actual_masks)
    assert len(clean) == len(adv) == len(gradients) == len(objectives) == 1 + asam
    assert len(target) == len(directions) == 1 and len(probe_calls) == 1 + pgd
    assert zeroes == [True] * (1 + asam) and same_rng(expected_rng, rng(x.device))
    assert model.training and all(not shadow.model.training for shadow in histories)
    clean_history = None
    for index, (_, logits) in enumerate(clean):
        supervised = F.binary_cross_entropy_with_logits(logits, y)
        vat = F.binary_cross_entropy_with_logits(adv[index][1], target[0])
        if sym:
            clean_history = F.binary_cross_entropy_with_logits(logits, target[0])
            assert torch.equal(terms.clean_hist, clean_history)
        consistency = vat + .5 * clean_history if sym else vat
        assert torch.equal(objectives[index], supervised + (config["lambda_max"] / 6) * consistency)
        if index == 0:
            assert torch.equal(terms.supervised, supervised) and torch.equal(terms.vat, vat)
            assert torch.equal(terms.loss, objectives[0])
            assert torch.equal(terms.abs_difference, (adv[0][1].sigmoid() - target[0]).abs())
            assert torch.equal(terms.grad_nonzero, directions[0].emb_gradient.ne(0).any(dim=1))
    if not sym:
        assert terms.clean_hist is None
    if asam:
        scales = {name: originals[name].abs().clamp_min(.001) for name in subset}
        joint = torch.cat([(scales[name] * gradients[0][name]).flatten() for name in subset]).norm().clamp_min(1e-12)
        expected = {name: (config["asam_rho_max"] / 6) * scale.square() * gradients[0][name] / joint
                    for name, scale in scales.items()}
        for name, delta in expected.items():
            torch.testing.assert_close(displacements[name], (originals[name] + delta) - originals[name],
                                       rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(terms.asam_pert_norm, torch.cat([e.flatten() for e in expected.values()]).norm())
        assert torch.equal(terms.asam_loss, objectives[1])
        assert any(not torch.equal(gradients[0][name], gradients[1][name]) for name in parameters)
    else:
        assert terms.asam_loss is terms.asam_pert_norm is None
    with torch.no_grad():
        for shadow, expected in zip(histories, initial_histories, strict=True):
            torch._foreach_mul_(expected, shadow.rho)
            torch._foreach_add_(expected, tuple(model.parameters()), alpha=1 - shadow.rho)
            for param, value in zip(shadow.model.parameters(), expected, strict=True):
                assert torch.equal(param, value) and not param.requires_grad and param.grad is None
    emit("active_batch", dataset=dataset, arm=arm, step=step, rows=len(x), device=str(x.device),
         probe_forwards=len(probe_calls), teacher_forwards=len(target), clean_forwards=len(clean),
         adversarial_forwards=len(adv), optimizer_backwards=len(gradients), adam_steps=1, shadow_updates=3,
         asam_subset_tensors=len(subset) if asam else None, asam_exact_restore=True if asam else None,
         supervised_loss=float(terms.supervised), vat_loss=float(terms.vat), total_loss=float(terms.loss),
         clean_history_loss=None if clean_history is None else float(clean_history), private_rng_preserved=True)
    return terms, actual_masks


def check_asam_exception(state, x, y):
    config, model, optimizer, shadows, _ = state
    initial = baseline.state_digest(model.state_dict())
    clean = models.clean_logits
    count = 0

    def reject_second(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected ASAM failure")
        return clean(*args)

    with (patch.object(models, "clean_logits", side_effect=reject_second),
          patch.object(optimizer, "step", side_effect=AssertionError("Adam invoked after failed ASAM")),
          patch.object(shadows, "update", side_effect=AssertionError("EMA invoked after failed ASAM"))):
        try:
            worker.train_batch(model, optimizer, shadows, config, x, y, SEED, ACTIVE,
                               3 * config["steps_per_epoch"] + 1)
        except RuntimeError as exc:
            assert str(exc) == "injected ASAM failure"
        else:
            raise AssertionError("Injected ASAM failure did not propagate")
    assert count == 2 and baseline.state_digest(model.state_dict()) == initial
    emit("asam_exception", dataset=config["dataset"], device=str(x.device), exact_restoration=True,
         adam_steps=0, shadow_updates=0)


def check_diagnostics(state, first, second, device):
    config, model, _, _, _ = state
    accumulator = worker.EpochDiagnostics(device)
    batch_terms = (first, second)
    total_rows = sum(masks.size(1) for _, masks in batch_terms)
    for terms, masks in batch_terms:
        accumulator.add(terms, masks)
    diagnostic = accumulator.finish(total_rows, model, config, ACTIVE)
    for domain in range(3):
        selected = torch.cat([terms.abs_difference[masks[domain]] for terms, masks in batch_terms])
        result = diagnostic[f"mean_abs_adv_diff_d{domain}"]
        if selected.numel():
            torch.testing.assert_close(result, selected.double().mean().item(), rtol=0., atol=1e-12)
        else:
            assert result is None
    for name, term in (("train_sup_loss", "supervised"), ("train_total_loss", "loss"), ("train_vat_loss", "vat"),
                       ("train_clean_hist_loss", "clean_hist"), ("train_asam_loss", "asam_loss")):
        reference = sum(float(getattr(terms, term)) * masks.size(1)
                        for terms, masks in batch_terms) / total_rows if getattr(first[0], term) is not None else None
        assert diagnostic[name] == reference
    emit("row_weighted_diagnostics", dataset=config["dataset"], arm=config["arm"], rows=total_rows,
         per_domain_both_tasks=True)


def check_readouts(bundle, state, device):
    config, model, _, shadows, _ = state
    estimators = {p.ONLINE: model, **shadows.readouts()}
    names = {estimator: name for name, estimator in estimators.items()}
    expected = {name: [] for name in p.READOUTS}
    forward, combine, metrics = models.forward_clean_logits, models.mh_logits, worker.validation_metrics
    values, calls, scores = {}, [], []
    before = rng(device)
    modes = {name: estimator.training for name, estimator in estimators.items()}
    hashes = {name: baseline.state_digest(estimator.state_dict()) for name, estimator in estimators.items()}

    def observe(estimator, x, masks):
        assert not estimator.training and torch.is_inference_mode_enabled()
        name = names[estimator]
        logits = forward(estimator, x, masks)
        values[name] = logits
        expected[name].append(logits.sigmoid().cpu().numpy())
        calls.append(name)
        return logits

    def average(fast, slow):
        assert fast is values[p.FAST] and slow is values[p.SLOW]
        result = combine(fast, slow)
        reference = .5 * (fast + slow)
        assert torch.equal(result, reference)
        expected[p.MH_LOGIT].append(reference.sigmoid().cpu().numpy())
        return result

    def score(actual_bundle, probabilities):
        assert actual_bundle is bundle
        name = p.READOUTS[len(scores)]
        assert all(np.array_equal(a, b) for a, b in zip(expected[name], probabilities, strict=True))
        scores.append(name)
        return metrics(actual_bundle, probabilities)

    with (patch.object(models, "forward_clean_logits", side_effect=observe),
          patch.object(models, "mh_logits", side_effect=average),
          patch.object(worker, "validation_metrics", side_effect=score)):
        evaluated = worker.evaluate_readouts(model, shadows, bundle, config, device, ACTIVE)
    batches = (len(bundle.val_y) + config["eval_batch_size"] - 1) // config["eval_batch_size"]
    assert len(calls) == 4 * batches and all(calls.count(name) == batches for name in estimators)
    assert tuple(scores) == tuple(evaluated) == p.READOUTS
    assert all(evaluated[name]["model_hash"] == digest for name, digest in hashes.items())
    assert evaluated[p.MH_LOGIT]["model_hash"] == p.digest([hashes[p.FAST], hashes[p.SLOW]])
    assert all(modes[name] == model.training and hashes[name] == baseline.state_digest(model.state_dict())
               for name, model in estimators.items()) and same_rng(before, rng(device))
    for cell in p.CELLS:
        domain, task = int(cell[1]), int(cell[3])
        members = bundle.val_x[:, -1] == domain
        for row in evaluated.values():
            assert row[f"{cell}_n"] == int(members.sum())
            assert row[f"{cell}_positives"] == int(bundle.val_y[members, task].sum())
    emit("validation", dataset=config["dataset"], arm=config["arm"], rows=len(bundle.val_y), batches=batches,
         model_forwards=len(calls), readouts=list(evaluated), exact_logit_mean=True)


def check_a00_epoch(bundle, reference, state, device, monitor):
    config, model, optimizer, shadows, _ = state
    arm = config["arm"]
    loader = p.make_order_generator(p.ML, arm, SEED)
    expected = reference["order_hashes"][ACTIVE]
    for epoch in (1, 2, 3):
        p.epoch_order(p.ML, SEED, epoch, bundle, arm=arm, loader=loader)
    observed_rows = []
    train_batch = worker.train_batch

    def observe(current, opt, history, cfg, x, y, seed, epoch, step):
        assert current is model and cfg is config and epoch == ACTIVE
        observed_rows.append(len(x))
        result = train_batch(current, opt, history, cfg, x, y, seed, epoch, step)
        if len(observed_rows) in (1, 20):
            emit("a00_debug_batch", arm=arm, rows=len(x), step=step, **monitor.checkpoint(device))
        elif monitor.failure is not None:
            monitor.checkpoint(device)
        return result

    with patch.object(worker, "train_batch", side_effect=observe):
        train = worker.train_epoch(bundle, model, optimizer, shadows, config, SEED, ACTIVE, 60, device, expected,
                                   loader=loader)
    assert observed_rows == [40960] * 19 + [21927]
    assert train["updates"] == train["backward_calls"] == train["probe_backward_calls"] == 20
    assert train["optimizer_steps"] == 80 and train["exposure_rows"] == train["covered_rows"] == 800167
    assert all(train[name] == 20 for name in ("probe_forwards", "perturbed_forwards", "teacher_forwards",
                                               "ema_fast_updates", "ema_teacher_updates", "ema_slow_updates"))
    assert train["row_order_hash"] == expected
    emit("a00_active_epoch", arm=arm, rows=train["exposure_rows"], batches=observed_rows,
         optimizer_steps=train["updates"], rho=config["rho"], rho_teacher=config["rho_teacher"],
         order_hash=train["row_order_hash"], train_seconds=train["train_seconds"], **monitor.checkpoint(device))


def check_mechanisms(bundle, dataset, state, device, monitor=None):
    config, model, _, shadows, _ = state
    arm = config["arm"]
    order = order_at(dataset, arm, bundle, ACTIVE)
    head, tail = config["batch_size"], config["expected_short_batch"]
    assert len(order) % head == tail
    step = 3 * config["steps_per_epoch"] + 1
    first_rows = head if monitor else 64
    tail_rows = tail if monitor else 37
    x, y = real_batch(bundle, order, slice(first_rows), device)
    tx, ty = real_batch(bundle, order, slice(-tail_rows, None), device)
    if config["method"] == "pgd2":
        model.zero_grad(set_to_none=True)
        check_projection(model, shadows.teacher.model, x, dataset, step)
    if config["method"] == "asam" and monitor is None:
        check_asam_exception(state, x, y)
    first = check_active(state, x, y, step)
    if monitor:
        monitor.checkpoint(device)
    second = check_active(state, tx, ty, ACTIVE * config["steps_per_epoch"])
    check_diagnostics(state, first, second, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    if args.gpu_uuid and os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        parser.error("CUDA_VISIBLE_DEVICES must equal the chosen GPU UUID")
    ensure_running()
    protected_opens = install_file_audit()
    torch.set_num_threads(1)
    check_no_weights()
    check_configuration()
    if not args.gpu_uuid:
        document, _, _ = p.preflight()
        device = torch.device("cpu")
        for dataset in (p.ML, p.KUAI):
            bundle = p.load_inputs(dataset, p.INPUT_ROOT)
            if dataset == p.ML:
                check_orders(bundle, document)
            for arm in p.ARMS_BY_DATASET[dataset]:
                state = build(bundle, dataset, arm, device)
                if arm in ("PGD2_010", "SYM_HIST_010", "ASAM_0005", "ASAM_0015", "EPS_004"):
                    check_mechanisms(bundle, dataset, state, device)
                elif arm in A00_ARMS:
                    x, _ = real_batch(bundle, order_at(dataset, arm, bundle, 1), slice(64), device)
                    check_native_a00(bundle, state, x)
                del state
            del bundle
        phase = "cpu"
    else:
        sources = p.verify_local_sources()
        with ResourceMonitor(args.gpu_uuid) as monitor:
            assert torch.cuda.is_available() and torch.cuda.device_count() == 1
            device = torch.device("cuda:0")
            props = torch.cuda.get_device_properties(device)
            assert "GPU-" + str(props.uuid).removeprefix("GPU-") == args.gpu_uuid
            torch.empty(1, device=device)
            emit("cuda_available", device=props.name, torch_version=torch.__version__, cuda_version=torch.version.cuda,
                 **monitor.checkpoint(device))
            ml = p.load_inputs(p.ML, p.INPUT_ROOT)
            for arm in ("A00_HAVAT_010", "PGD2_010", "SYM_HIST_010", "ASAM_0005"):
                state = build(ml, p.ML, arm, device)
                assert torch.backends.cuda.matmul.fp32_precision == torch.backends.cudnn.conv.fp32_precision == "ieee"
                with torch.autocast("cuda", enabled=False):
                    if arm in A00_ARMS:
                        check_clean_batch(ml, state, device)
                        reference = p.verify_reference_receipt(p.ML, p.REFERENCE_MANIFEST, SEED, arm=arm)
                        check_a00_epoch(ml, reference, state, device, monitor)
                        check_readouts(ml, state, device)
                    else:
                        check_mechanisms(ml, p.ML, state, device, monitor)
                del state
                torch.cuda.empty_cache()
                emit("arm_resources", dataset=p.ML, arm=arm, **monitor.checkpoint(device))
            del ml
            kr = p.load_inputs(p.KUAI, p.INPUT_ROOT)
            reference = p.verify_reference_receipt(p.KUAI, p.REFERENCE_MANIFEST, SEED, arm=PARITY_ARM)
            for arm in (PARITY_ARM, "SYM_HIST_010", "ASAM_0015"):
                state = build(kr, p.KUAI, arm, device)
                with torch.autocast("cuda", enabled=False):
                    if arm == PARITY_ARM:
                        check_parity(kr, state, reference, device, monitor)
                    check_mechanisms(kr, p.KUAI, state, device, monitor)
                    if arm == PARITY_ARM:
                        check_readouts(kr, state, device)
                del state
                torch.cuda.empty_cache()
                emit("arm_resources", dataset=p.KUAI, arm=arm, **monitor.checkpoint(device))
            assert p.verify_local_sources() == sources
            emit("cuda_resources", peak_session_residency_mib=monitor.peak, **monitor.checkpoint(device))
        phase = "cuda"
    check_no_weights()
    assert not protected_opens, protected_opens
    emit("complete", phase=phase, seed=SEED, test_access_count=0, saved_weight_count=0)


if __name__ == "__main__":
    main()
