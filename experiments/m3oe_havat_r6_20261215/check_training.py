"""Check Round 6 on real seed-2022 Train batches and frozen E1/E3 WD receipts."""

import argparse
import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from experiments.m3oe_havat_r6_20261215 import models, provenance as p, worker
from experiments.m3oe_havat_r6_20261215.dispatch import STOP_MARKERS
from experiments.kuairand_diagnosis_20261205 import train as baseline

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
    assert groups[0]["parameter_count"] == 1_614_254 and groups[0]["tensor_count"] == 134
    assert str(torch.backends.cuda.matmul.fp32_precision) == "ieee"
    assert str(torch.backends.cudnn.conv.fp32_precision) == "ieee"
    emit("initialization", arm=arm, optimizer_groups=groups, init_hash=init_hash)
    return config, model, optimizer, shadows, init_hash


def check_parity(bundle, arm, config, model, optimizer, shadows, reference, init_hash, device):
    assert init_hash == reference["wd_init_hash"]
    step = 0
    wd = worker.wd_configuration(options(arm))
    for epoch in range(1, 4):
        ensure_running()
        expected_order = reference["order_hashes"][epoch]
        train = worker.train_clean_fixed1(bundle, model, optimizer, shadows, wd, SEED, epoch, step,
                                          device, expected_order)
        step = train["optimizer_steps"]
        assert train["lambda"] == 0 and train["train_vat_loss"] is None
        assert train["field_mask_fraction"] == 0.0 and train["covered_rows"] == 0
        assert train["emb_nd_norm_mean"] > 0 and train["adv_grad_nonzero_frac"] is None
        assert train["probe_forwards"] == train["teacher_forwards"] == train["perturbed_forwards"] == 0
        evaluated = {
            name: dict(worker.evaluate(estimator, bundle, config, device),
                       model_hash=baseline.state_digest(estimator.state_dict()), init_hash=init_hash,
                       row_order_hash=train["row_order_hash"])
            for name, estimator in shadows.readouts(model).items()
        }
        check = dict(arm=arm, epoch=epoch, row_order_hash=train["row_order_hash"], train_loss=train["train_sup_loss"],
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
        emit("fixed1_clean", **check, **check_memory(device))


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


def bitwise_equal(first, second):
    return torch.equal(first.detach().contiguous().view(torch.int32), second.detach().contiguous().view(torch.int32))


def check_layout(model, device):
    order = models.field_order(model, device)
    expected = sorted(enumerate(model.perturb_slices), key=lambda pair: pair[1])
    distinct_columns = torch.arange(33, device=device).add(17)
    assert sorted(order.tolist()) == list(range(33))
    assert distinct_columns.index_select(0, order).tolist() == [17 + i for i, _ in expected]
    assert [tuple(block) for _, block in expected] == [(16 * i, 16 * (i + 1)) for i in range(33)]
    assert model.input_dim == 544 and tuple(model.field_slices["domain_indicator"]) == (528, 544)
    return order


def check_clamp(device):
    vectors = torch.tensor([[0, 0], [3e-12, 4e-12], [3e-9, 4e-9], [3e-7, 4e-7]], device=device)
    expected = torch.tensor([0., 5e-4, .5, 1.], device=device)
    torch.testing.assert_close(models.normalize(vectors).norm(dim=-1), expected, atol=1e-7, rtol=1e-6)
    emit("direction_clamp", expected_norms=expected.tolist(), floor=1e-8)


def check_probe(arm, model, teacher, x, masks, order, epoch, step):
    device = x.device
    check_fixed1_logits(model, x, masks)
    model.train()
    teacher.eval()
    with torch.no_grad():
        embedding = models.embed(model, x)
        target = models.forward_clean_logits(teacher, x, masks).sigmoid()
    fields = embedding[:, :528].reshape(len(x), 33, 16)
    domain = embedding[:, 528:]
    before = rng_states(device)
    prefix = f"m3oe-havat-r6-20261215|kuairand|{SEED}|{epoch}|{step}"
    keep_flat = None
    drop_fraction = 0.0
    non_domain = fields
    if arm == p.FSD:
        non_domain, keep_flat, keep_fields = models.field_drop(fields, order, seed=SEED, epoch=epoch, step=step)
        generator = torch.Generator(device=device).manual_seed(models.derive_seed(f"{prefix}|field_drop"))
        keep_rng = torch.rand((len(x), 33), device=device, generator=generator) >= .06
        expected = torch.stack([keep_rng[:, i] for i in order.tolist()], dim=1)
        assert torch.equal(keep_fields.squeeze(2).bool(), expected)
        assert torch.equal(keep_flat.bool(), expected.repeat_interleave(16, dim=1))
        assert torch.equal(non_domain, (fields * (expected.unsqueeze(2).float() / .94)).flatten(1))
        drop_fraction = 1.0 - expected.float().mean().item()
        assert abs(drop_fraction - .06) < .005
    probe_args = dict(keep_flat=keep_flat, seed=SEED, epoch=epoch, step=step)
    direction = models.vat_direction(model, non_domain, domain, masks, target, **probe_args)
    repeated = models.vat_direction(model, non_domain, domain, masks, target, **probe_args)
    assert model.training and all(module.training for module in model.modules())
    assert all(torch.equal(a, b) for a, b in zip(direction, repeated, strict=True))
    assert all(param.grad is None for param in model.parameters())
    assert_rng(device, before)
    generator = torch.Generator(device=device).manual_seed(models.derive_seed(f"{prefix}|vat_dir"))
    gaussian = torch.randn(non_domain.shape, device=device, generator=generator)
    if keep_flat is not None:
        gaussian = gaussian * keep_flat
    assert torch.equal(direction.random, gaussian / gaussian.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    assert torch.equal(direction.scale, non_domain.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    assert torch.equal(direction.delta, .01 * direction.scale * direction.random)
    assert all(not part.requires_grad for part in direction)
    gradient_norm = direction.gradient.norm(dim=-1)
    direction_norm = direction.adversarial.norm(dim=-1)
    expected_norm = gradient_norm / gradient_norm.clamp_min(1e-8)
    assert torch.isfinite(gradient_norm).all() and bool((gradient_norm >= 1e-8).any())
    torch.testing.assert_close(direction_norm, expected_norm, atol=2e-7, rtol=2e-6)

    with patch.object(models, "forward_from_embedding", side_effect=RuntimeError("debug probe exception")):
        try:
            models.vat_direction(model, non_domain, domain, masks, target, **probe_args)
        except RuntimeError as exc:
            assert str(exc) == "debug probe exception"
        else:
            raise AssertionError("Probe exception did not propagate")
    assert model.training and all(module.training for module in model.modules())
    assert_rng(device, before)

    eps_rel = .12 if arm == p.FIELD else .10
    altered = models.perturb_embedding(non_domain, domain, direction.scale, direction.adversarial, eps_rel)
    expected_altered = (non_domain + (eps_rel * direction.scale) * direction.adversarial).flatten(1)
    assert torch.equal(altered[:, :528], expected_altered) and bitwise_equal(altered[:, 528:], domain)
    directional_gain = None
    if arm == p.FIELD:
        probe_origin = non_domain + direction.delta
        model.eval()
        with torch.no_grad():
            def probe_loss(probe_input):
                logits = models.forward_from_embedding(model, torch.cat([probe_input.flatten(1), domain], dim=1), masks)
                return F.binary_cross_entropy_with_logits(logits.double(), target.double()).item()

            probe_loss_before = probe_loss(probe_origin)
            probe_loss_ascent = probe_loss(probe_origin + (.01 * direction.scale) * direction.adversarial)
            probe_loss_descent = probe_loss(probe_origin - (.01 * direction.scale) * direction.adversarial)
        model.train()
        assert probe_loss_ascent > probe_loss_before > probe_loss_descent
        directional_gain = probe_loss_ascent - probe_loss_before
        assert torch.all((direction.gradient * direction.adversarial).sum(dim=-1) >= 0)
    else:
        dropped = keep_flat == 0
        for value in (non_domain, direction.random, direction.delta, direction.gradient,
                      direction.adversarial, altered[:, :528]):
            assert value[dropped].count_nonzero() == 0
        empty = torch.zeros_like(keep_flat[:1])
        empty_direction = models.vat_direction(
            model, non_domain[:1] * empty, domain[:1], masks[:, :1], target[:1],
            **(probe_args | dict(keep_flat=empty)),
        )
        assert empty_direction.scale.item() == torch.tensor(1e-6, dtype=torch.float32).item()
        assert all(part.count_nonzero() == 0 for part in empty_direction[1:])

    with torch.no_grad():
        actual = models.adversarial_logits(model, non_domain, domain, masks, direction, eps_rel, seed=SEED,
                                           epoch=epoch, step=step)
        repeated = models.adversarial_logits(model, non_domain, domain, masks, direction, eps_rel, seed=SEED,
                                             epoch=epoch, step=step)
        other = models.adversarial_logits(model, non_domain, domain, masks, direction, eps_rel, seed=SEED,
                                          epoch=epoch, step=step + 1)
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.default_generators[device.index].manual_seed(models.derive_seed(f"{prefix}|vat_dropout"))
            expected = models.forward_from_embedding(model, altered, masks)
    assert torch.equal(actual, repeated) and torch.equal(actual, expected) and not torch.equal(actual, other)
    assert_rng(device, before)
    emit("probe", arm=arm, batch_rows=len(x), field_order=order.tolist(), field_mask_fraction=drop_fraction,
         direction_axis="field" if arm == p.FIELD else "row",
         above_floor_direction_norm_min=direction_norm[gradient_norm >= 1e-8].min().item(),
         above_floor_direction_norm_max=direction_norm[gradient_norm >= 1e-8].max().item(),
         below_floor_gradient_count=int((gradient_norm < 1e-8).sum()), probe_loss_directional_gain=directional_gain,
         masked_paths_zero=arm == p.FSD, deterministic_rng=True, domain_bitwise_preserved=True,
         train_mode_restored_on_success_and_exception=True)
    return keep_flat


def check_active_gradients(arm, model, optimizer, shadows, x, y, order, keep_flat, epoch, step):
    masks = models.membership(x[:, -1])
    teacher, fast = shadows.teacher.model, shadows.fast.model
    model.train()
    optimizer.zero_grad(set_to_none=True)
    counts = []
    paths = []
    route = models.forward_from_embedding
    embedding_lookup = models.embed
    gate_inputs = []

    def observe(current, data, domain_masks):
        logits = route(current, data, domain_masks)
        paths.append((current, current.training, data, logits))
        return logits

    def with_embedding(current, data):
        counts.append(current)
        return embedding_lookup(current, data)

    def gate_input(_gate, inputs):
        gate_inputs.append(inputs[0].requires_grad)

    weight = worker.consistency_weight(epoch)
    before = rng_states(x.device)
    with ExitStack() as stack:
        stack.enter_context(patch.object(models, "forward_from_embedding", side_effect=observe))
        stack.enter_context(patch.object(models, "embed", side_effect=with_embedding))
        stack.enter_context(model.gate[0].register_forward_pre_hook(gate_input))
        terms = models.objective(model, teacher, x, y, masks, weight, arm=arm, order=order,
                                 seed=SEED, epoch=epoch, step=step)
    after = rng_states(x.device)
    assert counts == [model, teacher]
    assert [path[:2] for path in paths] == [(model, True), (teacher, False), (model, False), (model, True)]
    assert gate_inputs == [False] * 3 and not teacher.training and not fast.training
    clean, teacher_path, probe, adversarial = paths
    assert teacher_path[3].grad_fn is None
    assert bitwise_equal(teacher_path[2], embedding_lookup(teacher, x))
    assert terms.supervised == F.binary_cross_entropy_with_logits(clean[3], y)
    assert terms.vat == F.binary_cross_entropy_with_logits(adversarial[3], teacher_path[3].sigmoid())
    assert terms.loss == terms.supervised + weight * terms.vat
    for path in (probe, adversarial):
        assert bitwise_equal(path[2][:, 528:], clean[2][:, 528:])
    assert all(param.grad is None for param in model.parameters())
    with torch.random.fork_rng(devices=[x.device.index]), torch.no_grad():
        torch.set_rng_state(before[0])
        torch.cuda.set_rng_state(before[1], x.device)
        assert torch.equal(route(model, clean[2].detach(), masks), clean[3])
        assert_rng(x.device, after)

    grad = torch.autograd.grad(terms.vat, (clean[2],), retain_graph=True)[0]
    assert torch.isfinite(grad).all() and grad[:, :528].count_nonzero() and grad[:, 528:].count_nonzero()
    if arm == p.FSD:
        dropped = keep_flat == 0
        assert terms.dropped_fields.item() == dropped.sum().item() / 16
        assert grad[:, :528][dropped].count_nonzero() == 0
        assert grad[:, :528][~dropped].count_nonzero() > 0
        clean_grad = torch.autograd.grad(terms.supervised, (clean[2],), retain_graph=True)[0]
        assert clean[2][:, :528][dropped].count_nonzero() and clean_grad[:, :528][dropped].count_nonzero()
        assert teacher_path[2][:, :528][dropped].count_nonzero()
    else:
        assert terms.dropped_fields.item() == 0
    assert torch.isfinite(terms.loss)
    sums = torch.zeros(12, device=x.device, dtype=torch.float64)
    worker.add_batch_diagnostics(sums, terms, masks)
    torch.testing.assert_close(sums[11] / (len(x) * 33), terms.dropped_fields.double() / (len(x) * 33))
    assert sums[4] == terms.gradient_nonzero.sum()
    for d in range(3):
        diff = (adversarial[3].detach().sigmoid() - teacher_path[3].sigmoid()).abs()
        assert torch.equal(sums[8 + d], diff[masks[d]].sum(dtype=torch.float64))
    terms.loss.backward()
    assert all(param.grad is None and not param.requires_grad for shadow in (fast, teacher)
               for param in shadow.parameters())
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
    emit("active_gradients", arm=arm, batch_rows=len(x), online_embeddings=1, teacher_embeddings=1,
         gradient_finite_tensors=sum(1 for _ in model.parameters()), native_gate_input_detached=True,
         no_shadow_gradients=True, dropped_auxiliary_gradients_zero=arm == p.FSD,
         native_clean_rng_preserved=True, live_clean_and_auxiliary_paths_verified=True)


def check_update(arm, model, optimizer, shadows, x, y, order, epoch, step):
    fast, teacher = shadows.fast, shadows.teacher
    before = {name: tuple(param.detach().clone() for param in shadow.parameters())
              for name, shadow in shadows.readouts(model).items() if shadow is not model}
    expected_target = models.forward_clean_logits(teacher.model, x, models.membership(x[:, -1])).sigmoid()
    seen = []
    route = models.forward_from_embedding
    objective = models.F.binary_cross_entropy_with_logits

    def observe(current, data, masks):
        assert current is not fast.model
        return route(current, data, masks)

    def collect(logits, target, *args, **kwargs):
        seen.append(target)
        return objective(logits, target, *args, **kwargs)

    with patch.object(models, "forward_from_embedding", side_effect=observe), \
            patch.object(fast.model, "forward", side_effect=AssertionError("Fast used for training")), \
            patch.object(models.F, "binary_cross_entropy_with_logits", side_effect=collect):
        terms, _ = worker.train_batch(model, optimizer, shadows, x, y, worker.consistency_weight(epoch),
                                      arm=arm, order=order, seed=SEED, epoch=epoch, step=step)
    assert torch.isfinite(terms.loss.detach())
    assert len(seen) == 3 and seen[0] is y and seen[1] is seen[2]
    assert bitwise_equal(seen[1], expected_target) and not seen[1].requires_grad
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
         clean_pre_adam_teacher_target_exact=True, fast_inference_only=True, post_adam_exact=True)


def real_batch(bundle, order, slc, device):
    idx = order[slc]
    return torch.as_tensor(bundle.train_x[idx], device=device), torch.as_tensor(bundle.train_y[idx], device=device)


def smi(query):
    output = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True)
    return [line.strip().split(", ") for line in output.splitlines() if line.strip()]


def nvidia_uuid(device):
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    return f"GPU-{uuid.removeprefix('GPU-')}"


def check_admission(device):
    uuid = nvidia_uuid(device)
    fields = next(row[1:] for row in smi("--query-gpu=uuid,memory.used,memory.total,power.draw,power.limit")
                  if row[0] == uuid)
    gpu_used, gpu_total, power_draw, power_limit = map(float, fields)
    ram = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        ram[name] = int(value.split()[0])
    ram_fraction = 1 - ram["MemAvailable"] / ram["MemTotal"]
    if not (gpu_used / gpu_total < .85 and power_draw / power_limit < .85 and ram_fraction < .90):
        raise RuntimeError(f"Debug GPU or host RAM outside admission limits for {uuid}")
    emit("admission", gpu_uuid=uuid, gpu_memory_used_mib=gpu_used, gpu_memory_total_mib=gpu_total,
         gpu_power_draw_w=power_draw, gpu_power_limit_w=power_limit, host_ram_fraction=ram_fraction)


def check_memory(device):
    pid = str(os.getpid())
    uuid = nvidia_uuid(device)
    process_mib = sum(int(mib) for card, process, mib in smi("--query-compute-apps=gpu_uuid,pid,used_memory")
                      if card == uuid and process == pid)
    memory = worker.resources(device)
    assert 0 < process_mib <= 8192 and memory["peak_cuda_reserved_bytes"] <= 8192 * 1024**2
    return dict(process_residency_mib=process_mib, **memory)


def check_no_weights():
    weights = [str(path) for root in (p.HERE, p.REPORT) for path in root.rglob("*")
               if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES]
    if weights:
        raise AssertionError(f"Weight artifacts found: {weights}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--reference-manifest", type=Path, default=p.REFERENCE_MANIFEST)
    args = parser.parse_args()
    device = torch.device(args.device)
    ensure_running()
    if device.type != "cuda" or device.index is None or not 0 <= device.index < torch.cuda.device_count():
        parser.error("An explicit available CUDA device is required")
    check_admission(device)
    expected_ramp = [0.0] * 3 + [i / 6 for i in range(1, 7)] + [1.0] * 41
    assert [worker.consistency_weight(epoch) for epoch in p.EPOCHS] == expected_ramp
    reference = p.verify_reference_receipt(args.reference_manifest, SEED)
    bundle = p.load_inputs()
    check_no_weights()
    check_clamp(device)
    epoch = 4
    first_step = worker.UPDATES_PER_EPOCH * worker.CLEAN_EPOCHS + 1
    order = baseline.epoch_order(SEED, len(bundle.train_y), epoch, None)
    assert baseline.bytes_sha(bundle.train_row_ids[order]) == reference["order_hashes"][epoch]
    x, y = real_batch(bundle, order, slice(1024), device)
    masks = models.membership(x[:, -1])
    assert bool(masks.any(dim=1).all())
    tail_x, tail_y = real_batch(bundle, order, slice(-worker.SHORT_BATCH, None), device)
    for arm in p.ARMS:
        ensure_running()
        config, model, optimizer, shadows, init_hash = build(bundle, arm, device)
        fields = check_layout(model, device)
        with torch.autocast("cuda", enabled=False):
            check_parity(bundle, arm, config, model, optimizer, shadows, reference, init_hash, device)
            ensure_running()
            optimizer.zero_grad(set_to_none=True)
            keep_flat = check_probe(arm, model, shadows.teacher.model, x, masks, fields, epoch, first_step)
            check_active_gradients(arm, model, optimizer, shadows, x, y, fields, keep_flat, epoch, first_step)
            check_update(arm, model, optimizer, shadows, tail_x, tail_y, fields, epoch, epoch * worker.UPDATES_PER_EPOCH)
        emit("arm_resources", arm=arm, **check_memory(device))
        del model, optimizer, shadows
        torch.cuda.empty_cache()
    check_no_weights()
    ensure_running()
    emit("passed", seed=SEED, device=str(device), device_name=torch.cuda.get_device_name(device),
         device_uuid=nvidia_uuid(device), test_access_count=0, saved_weight_count=0, **worker.resources(device))


if __name__ == "__main__":
    main()
