"""Check Round 5 on real seed-2022 Train batches and frozen E1/E3 WD receipts."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from experiments.m3oe_havat_r5_20261215 import models, provenance as p, worker
from experiments.m3oe_havat_r5_20261215.dispatch import STOP_MARKERS
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205 import provenance as frozen_data

SEED = 2022
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle"}


def emit(check, **result):
    print(json.dumps(dict(check=check, **result), allow_nan=False), flush=True)


def ensure_running():
    marker = next((path for path in STOP_MARKERS if path.exists()), None)
    if marker is not None:
        raise RuntimeError(f"Stop marker is active: {marker}")


def options(arm):
    return SimpleNamespace(
        arm=arm, model=p.MODEL_BY_ARM[arm], seed=SEED, data_root=p.INPUT_ROOT, batch_size=1024,
        eval_batch_size=40960, epochs=50, lr=.001, weight_decay=1e-5, dropout=.30, rho=.999,
        rho_teacher=p.TEACHER_RHO,
    )


def verify_optimizer(model, optimizer):
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["betas"], group["eps"], group["weight_decay"]) == (.001, (.9, .999), 1e-8, 1e-5)
    assert not group["decoupled_weight_decay"] and not group["amsgrad"]
    assert (group["fused"], group["foreach"]) == (None, None)
    assert [id(param) for param in group["params"]] == [id(param) for param in model.parameters()]
    assert all(param.dtype == torch.float32 and param.requires_grad for param in model.parameters())
    assert all(not isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules())
    return worker.optimizer_groups(optimizer)


def build(bundle, arm, device):
    config = worker.configuration(options(arm))
    model = worker.initialize_model(bundle, arm, SEED, device)
    optimizer = baseline.make_optimizer(model, config)
    shadows = worker.DualShadow(model, config)
    init_hash = baseline.state_digest(model.state_dict())
    assert init_hash == baseline.state_digest(shadows.fast.model.state_dict())
    assert init_hash == baseline.state_digest(shadows.teacher.model.state_dict())
    for values in zip(model.parameters(), shadows.fast.model.parameters(), shadows.teacher.model.parameters(), strict=True):
        assert len({param.data_ptr() for param in values}) == 3
    groups = verify_optimizer(model, optimizer)
    assert groups[0]["parameter_count"] == worker.PARAMETER_COUNTS[arm]
    emit("initialization", arm=arm, optimizer_groups=groups, init_hash=init_hash)
    return config, model, optimizer, shadows, init_hash


def check_parity(bundle, config, model, optimizer, shadows, reference, init_hash, device):
    assert init_hash == reference["wd_init_hash"]
    step = 0
    wd = worker.wd_configuration(options(worker.FIXED1))
    for epoch in range(1, 4):
        ensure_running()
        expected_order = reference["order_hashes"][epoch]
        train = worker.train_clean_fixed1(bundle, model, optimizer, shadows, wd, SEED, epoch, step,
                                          device, expected_order)
        step = train["optimizer_steps"]
        assert train["lambda"] == 0 and train["train_vat_loss"] is None
        assert train["emb_nd_norm_mean"] > 0 and train["adv_grad_nonzero_frac"] is None
        assert train["probe_forwards"] == train["teacher_forwards"] == train["perturbed_forwards"] == 0
        evaluated = {
            name: dict(worker.evaluate(estimator, bundle, config, device),
                       model_hash=baseline.state_digest(estimator.state_dict()), init_hash=init_hash,
                       row_order_hash=train["row_order_hash"])
            for name, estimator in shadows.readouts(model).items()
        }
        check = dict(epoch=epoch, row_order_hash=train["row_order_hash"], train_loss=train["train_sup_loss"],
                     optimizer_steps=step, exposure_rows=train["exposure_rows"], train_seconds=train["train_seconds"])
        if epoch in worker.PARITY_FIELDS:
            frozen = p.fixed1_epoch_reference(reference["wd_record"], epoch)
            proof = worker.epoch_parity(frozen, init_hash, dict(train, train_supervised_loss=train["train_sup_loss"]),
                                        evaluated, expected_order)
            p.verify_fixed1_parity(reference["wd_record"], proof, evaluated, train, epoch)
            check.update(
                proof=proof, exact_validation_scalar_count=len(proof["validation_scalars"]) * len(next(
                    iter(proof["validation_scalars"].values())
                ))
            )
        emit("fixed1_clean", **check)


def rng_states(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def assert_rng(device, before):
    assert all(torch.equal(a, b) for a, b in zip(rng_states(device), before, strict=True))


@torch.no_grad()
def check_fixed1_logits(model, x, masks):
    embedding = models.embed(model, x)
    device = x.device
    for training in (True, False):
        model.train(training)
        with torch.random.fork_rng(devices=[device.index]):
            native = model(x.T)
        with torch.random.fork_rng(devices=[device.index]):
            logits = models.forward_from_embedding(model, embedding, masks)
        torch.testing.assert_close(logits.sigmoid(), native, atol=0, rtol=0)
    model.train()


@torch.no_grad()
def bernoulli_kl(target, logits):
    p64, z64 = target.double(), logits.double()
    return (torch.special.xlogy(p64, p64) + torch.special.xlogy(1 - p64, 1 - p64)
            + F.binary_cross_entropy_with_logits(z64, p64, reduction="none")).mean().item()


def check_probe(arm, model, teacher, x, masks, epoch, step):
    device = x.device
    width = models.non_domain_width(model)
    if arm == worker.FIXED1:
        check_fixed1_logits(model, x, masks)
    model.train()
    teacher.eval()
    with torch.no_grad():
        embedding = models.embed(model, x)
        target = models.forward_clean_logits(teacher, x, masks).sigmoid()
    before = rng_states(device)
    direction = models.vat_direction(model, embedding, masks, target, seed=SEED, epoch=epoch, step=step)
    repeated = models.vat_direction(model, embedding, masks, target, seed=SEED, epoch=epoch, step=step)
    assert model.training and all(module.training for module in model.modules())
    assert all(torch.equal(a, b) for a, b in zip(direction, repeated, strict=True))
    assert all(param.grad is None for param in model.parameters())
    assert_rng(device, before)
    prefix = f"m3oe-havat-r5-20261215|kuairand|{SEED}|{epoch}|{step}"
    generator = torch.Generator(device=device).manual_seed(models.derive_seed(f"{prefix}|vat_dir"))
    gaussian = torch.randn(embedding[:, :width].shape, device=device, generator=generator)
    expected_random = gaussian / gaussian.norm(dim=1, keepdim=True).clamp_min(1e-8)
    assert torch.equal(direction.random, expected_random)
    assert torch.equal(direction.scale, embedding[:, :width].norm(dim=1, keepdim=True).clamp_min(1e-6))
    assert not direction.adversarial.requires_grad and not direction.scale.requires_grad
    assert bool(direction.nonzero.any())
    assert models.stream_key(SEED, epoch, step, "vat_dropout") == f"{prefix}|vat_dropout"

    with patch.object(models, "forward_from_embedding", side_effect=RuntimeError("debug probe exception")):
        try:
            models.vat_direction(model, embedding, masks, target, seed=SEED, epoch=epoch, step=step)
        except RuntimeError as exc:
            assert str(exc) == "debug probe exception"
        else:
            raise AssertionError("Probe exception did not propagate")
    assert model.training and all(module.training for module in model.modules())
    assert_rng(device, before)

    model.eval()
    with torch.no_grad():
        clean_kl = bernoulli_kl(target, models.forward_from_embedding(model, embedding, masks))
        comparisons = {}
        for name, vector in (("adversarial", direction.adversarial), ("random", direction.random),
                             ("opposite", -direction.adversarial)):
            altered = models.perturb_embedding(embedding, width, direction.scale, vector)
            assert torch.equal(altered[:, width:].contiguous().view(torch.int32),
                               embedding[:, width:].contiguous().view(torch.int32))
            comparisons[name] = bernoulli_kl(target, models.forward_from_embedding(model, altered, masks))
    assert clean_kl > 0 and comparisons["adversarial"] > max(comparisons["random"], comparisons["opposite"])
    model.train()
    before = rng_states(device)
    with torch.no_grad():
        actual = models.adversarial_logits(model, embedding, masks, direction, seed=SEED, epoch=epoch, step=step)
        repeated = models.adversarial_logits(model, embedding, masks, direction, seed=SEED, epoch=epoch, step=step)
        other = models.adversarial_logits(model, embedding, masks, direction, seed=SEED, epoch=epoch, step=step + 1)
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.default_generators[device.index].manual_seed(models.derive_seed(f"{prefix}|vat_dropout"))
            altered = models.perturb_embedding(embedding, width, direction.scale, direction.adversarial)
            expected = models.forward_from_embedding(model, altered, masks)
    assert torch.equal(actual, expected) and torch.equal(actual, repeated) and not torch.equal(actual, other)
    assert_rng(device, before)
    emit("probe", arm=arm, batch_rows=len(x), clean_teacher_kl=clean_kl, evaluation_kl=comparisons,
         adversarial_direction_norm_min=direction.adversarial.norm(dim=1).min().item(),
         nonzero_gradient_rows=int(direction.nonzero.sum()), deterministic_rng=True,
         train_mode_restored_on_success_and_exception=True, domain_bitwise_preserved=True)


def check_active_gradients(arm, model, optimizer, shadows, x, y, epoch, step):
    masks = models.membership(x[:, -1])
    teacher, fast = shadows.teacher.model, shadows.fast.model
    model.train()
    optimizer.zero_grad(set_to_none=True)
    width = models.non_domain_width(model)
    counts = []
    paths = []
    forward = models.forward_from_embedding
    embed = models.embed
    attached_gate = {}

    def observe(current, data, domain_masks):
        logits = forward(current, data, domain_masks)
        paths.append((current is model, current.training, data, logits))
        return logits

    def with_embedding(current, data):
        counts.append(current is model)
        return embed(current, data)

    def gate_inputs(_gate, inputs, output):
        if model.training:
            attached_gate["h"] = inputs[0]
            attached_gate["logits"] = output

    before = rng_states(x.device)
    with ExitStack() as stack:
        stack.enter_context(patch.object(models, "forward_from_embedding", side_effect=observe))
        stack.enter_context(patch.object(models, "embed", side_effect=with_embedding))
        if arm == worker.RESLIVE:
            stack.enter_context(model.gates[0].register_forward_hook(gate_inputs))
        worker_weight = worker.consistency_weight(epoch)
        terms = models.objective(model, teacher, x, y, masks, worker_weight, seed=SEED, epoch=epoch, step=step)
    after = rng_states(x.device)
    assert counts == [True, False]
    assert [path[:2] for path in paths] == [(True, True), (False, False), (True, False), (True, True)]
    clean, teacher_path, probe, adversarial = paths
    assert teacher_path[3].grad_fn is None
    for path in (probe, adversarial):
        assert torch.equal(path[2][:, width:].detach().contiguous().view(torch.int32),
                           clean[2][:, width:].detach().contiguous().view(torch.int32))
    assert all(param.grad is None for param in model.parameters())
    with torch.random.fork_rng(devices=[x.device.index]), torch.no_grad():
        torch.set_rng_state(before[0])
        torch.cuda.set_rng_state(before[1], x.device)
        forward(model, clean[2].detach(), masks)
        assert_rng(x.device, after)

    grad = torch.autograd.grad(terms.vat, (clean[2],), retain_graph=True)[0]
    assert torch.isfinite(grad).all() and grad[:, :width].count_nonzero() and grad[:, width:].count_nonzero()
    if attached_gate:
        gate_grad = torch.autograd.grad(attached_gate["logits"].sum(), (attached_gate["h"],), retain_graph=True)[0]
        assert torch.isfinite(gate_grad).all() and gate_grad.count_nonzero()
    assert torch.isfinite(terms.loss)
    terms.loss.backward()
    assert all(param.grad is None and not param.requires_grad for shadow in (fast, teacher)
               for param in shadow.parameters())
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
    if arm == worker.RESLIVE:
        assert attached_gate and all(param.grad.count_nonzero() for param in model.parameters())
    emit("active_gradients", arm=arm, loss=terms.loss.item(), online_embeddings=counts.count(True),
         teacher_embeddings=counts.count(False), gradient_finite_tensors=sum(1 for _ in model.parameters()),
         no_shadow_gradients=True, all_reslive_tensors_nonzero=arm == worker.RESLIVE,
         clean_rng_adv_isolated=True, reslive_gate_attached=bool(attached_gate))


def check_update(arm, model, optimizer, shadows, x, y, epoch, step):
    before = {name: tuple(param.detach().clone() for param in shadow.parameters())
              for name, shadow in shadows.readouts(model).items() if shadow is not model}
    fast, teacher = shadows.fast, shadows.teacher
    with patch.object(fast.model, "forward", side_effect=AssertionError("Fast used for training")):
        terms, _ = worker.train_batch(model, optimizer, shadows, x, y, worker.consistency_weight(epoch), seed=SEED,
                                      epoch=epoch, step=step)
    assert torch.isfinite(terms.loss.detach())
    for name, shadow in ((p.FAST, fast), (p.TEACHER, teacher)):
        expected = before[name]
        with torch.no_grad():
            torch._foreach_mul_(expected, shadow.rho)
            torch._foreach_add_(expected, tuple(model.parameters()), alpha=1 - shadow.rho)
        assert all(torch.equal(first, second)
                   for first, second in zip(expected, shadow.model.parameters(), strict=True))
    assert baseline.state_digest(fast.model.state_dict()) != baseline.state_digest(teacher.model.state_dict())
    assert all(param.grad is None for shadow in (fast, teacher) for param in shadow.model.parameters())
    emit("paired_ema_update", arm=arm, fast_rho=fast.rho, teacher_rho=teacher.rho, batch_rows=len(x),
         post_adam_exact=True)


def real_batch(bundle, order, slc, device):
    idx = order[slc]
    return torch.as_tensor(bundle.train_x[idx], device=device), torch.as_tensor(bundle.train_y[idx], device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--reference-manifest", type=Path, default=p.DEPENDENCY_ROOT / p.REFERENCE_MANIFEST.relative_to(p.REPO))
    args = parser.parse_args()
    device = torch.device(args.device)
    ensure_running()
    if device.type != "cuda" or device.index is None or not 0 <= device.index < torch.cuda.device_count():
        parser.error("An explicit available CUDA device is required")
    expected_ramp = [0.0] * 3 + [i / 6 for i in range(1, 7)] + [1.0] * 41
    assert [worker.consistency_weight(epoch) for epoch in p.EPOCHS] == expected_ramp
    reference = p.verify_reference_receipt(args.reference_manifest, SEED)
    bundle = p.load_inputs()
    def check_no_weights():
        weights = [str(path) for root in (p.HERE, p.REPORT) for path in root.rglob("*")
                   if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES]
        if weights:
            raise AssertionError(f"Weight artifacts found: {weights}")

    check_no_weights()
    epoch = 4
    first_step = worker.UPDATES_PER_EPOCH * worker.CLEAN_EPOCHS + 1
    order = baseline.epoch_order(SEED, len(bundle.train_y), epoch, None)
    assert baseline.bytes_sha(bundle.train_row_ids[order]) == reference["order_hashes"][epoch]
    x, y = real_batch(bundle, order, slice(1024), device)
    masks = models.membership(x[:, -1])
    assert bool(masks.any(dim=1).all())
    for arm in p.ARMS:
        ensure_running()
        config, model, optimizer, shadows, init_hash = build(bundle, arm, device)
        if arm == worker.FIXED1:
            check_parity(bundle, config, model, optimizer, shadows, reference, init_hash, device)
        else:
            assert init_hash == p.reslive_init_hash(SEED)
            optimizer.zero_grad(set_to_none=True)
            with patch.object(models, "vat_direction", side_effect=AssertionError("VAT ran in warmup")), \
                    patch.object(models, "forward_clean_logits", side_effect=AssertionError("Teacher ran in warmup")):
                terms, _ = worker.train_batch(model, optimizer, shadows, x, y, 0.0, seed=SEED, epoch=1, step=1)
            assert terms.vat is None and terms.loss is terms.supervised
        optimizer.zero_grad(set_to_none=True)
        check_probe(arm, model, shadows.teacher.model, x, masks, epoch, first_step)
        check_active_gradients(arm, model, optimizer, shadows, x, y, epoch, first_step)
        tail_x, tail_y = real_batch(bundle, order, slice(-worker.SHORT_BATCH, None), device)
        check_update(arm, model, optimizer, shadows, tail_x, tail_y, epoch, epoch * worker.UPDATES_PER_EPOCH)
        if arm == worker.RESLIVE:
            rms = worker.parameter_rms(model)
            assert set(rms) == set(worker.RMS_FIELDS) and all(value > 0 for value in rms.values())
            for readout, estimate in shadows.readouts(model).items():
                values = worker.evaluate(estimate, bundle, config, device)
                for d, fields in enumerate(worker.GATE_FIELDS):
                    assert abs(sum(values[key] for key in fields) - 1) < 1e-7
                    assert values[f"d{d}t0_n"] == frozen_data.VAL_COUNTS[d]
                emit("reslive_validation_gates", readout=readout,
                     gate_masses={key: values[key] for fields in worker.GATE_FIELDS for key in fields})
        del model, optimizer, shadows
        torch.cuda.empty_cache()
    check_no_weights()
    emit("passed", seed=SEED, device=str(device), device_name=torch.cuda.get_device_name(device),
         device_uuid=str(torch.cuda.get_device_properties(device).uuid), test_access_count=0,
         saved_weight_count=0, **worker.resources(device))


if __name__ == "__main__":
    main()
