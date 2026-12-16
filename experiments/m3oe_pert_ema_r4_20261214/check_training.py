"""Check Round 4 mechanics on frozen seed 2022 Train and Validation inputs."""

import argparse
import copy
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.m3oe_pert_ema_r4_20261214 import models, provenance, worker
from experiments.kuairand_diagnosis_20261205 import train as baseline

WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle"}


def check_loss(device):
    logits1 = torch.tensor([[-2.0, 0.3], [0.2, 1.4]], dtype=torch.float64, device=device, requires_grad=True)
    logits2 = torch.tensor([[0.4, -1.5], [-0.8, 0.9]], dtype=torch.float64, device=device, requires_grad=True)
    p1, p2 = logits1.sigmoid(), logits2.sigmoid()

    def kl(first, second):
        return first * (first.log() - second.log()) + (1 - first) * ((1 - first).log() - (1 - second).log())

    explicit = (0.5 * (kl(p1, p2) + kl(p2, p1))).mean()
    actual, _ = models.jeffreys_kl(logits1, logits2)
    torch.testing.assert_close(actual, explicit, atol=1e-14, rtol=1e-14)
    gradients = torch.autograd.grad(actual, (logits1, logits2))
    for actual_grad, expected_grad in zip(gradients, torch.autograd.grad(explicit, (logits1, logits2)), strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-14, rtol=1e-14)
        assert torch.count_nonzero(actual_grad) == actual_grad.numel()
    extreme = torch.tensor([[-100.0, 100.0]], device=device, requires_grad=True)
    extreme_other = -extreme.detach().requires_grad_()
    value, _ = models.jeffreys_kl(extreme, extreme_other)
    assert value == 100 and all(torch.isfinite(grad).all() for grad in
                                torch.autograd.grad(value, (extreme, extreme_other)))
    return {"kl_absolute_error": float((actual - explicit).detach().abs()),
            "both_kl_gradients_match_explicit": True, "finite_at_extreme_logits": True}


def rng_states(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def assert_rng(device, before):
    assert all(torch.equal(current, expected) for current, expected in zip(rng_states(device), before, strict=True))


@torch.no_grad()
def check_native_and_rng(model, x, seed, device):
    columns = x.T
    masks = models.membership(columns[-1])
    embedding = model.embedding(columns, model.features, squeeze_dim=True)
    order = models.field_order(model, device)
    for training in (True, False):
        model.train(training)
        with torch.random.fork_rng(devices=[device.index]):
            native = model(columns)
        with torch.random.fork_rng(devices=[device.index]):
            probabilities = models.forward_from_embedding(model, embedding, masks).sigmoid()
        torch.testing.assert_close(probabilities, native, atol=0, rtol=0)

    model.train()
    before = rng_states(device)
    prefix = f"m3oe-pert-ema-r4-20261214|kuairand|{seed}|1|1"
    keeps = []
    for index in (1, 2):
        stream = f"field_v{index}"
        assert models.stream_key(seed, 1, 1, stream) == f"{prefix}|{stream}"
        view, keep = models.field_drop(embedding, order, seed, 1, 1, stream)
        generator = torch.Generator(device=device).manual_seed(models.derive_seed(f"{prefix}|{stream}"))
        expected = torch.rand((len(x), 33), device=device, dtype=torch.float32, generator=generator) >= 0.1
        assert torch.equal(keep, expected)
        keeps.append(keep)
        assert torch.equal(view[:, models.DOMAIN_START:].view(torch.int32),
                           embedding[:, models.DOMAIN_START:].view(torch.int32))
        expected_fields = torch.cat([
            embedding[:, lo:hi] * (keep[:, idx, None].float() / 0.9)
            for idx, (lo, hi) in sorted(enumerate(model.perturb_slices), key=lambda pair: pair[1])
        ], dim=1)
        assert torch.equal(view[:, :models.DOMAIN_START], expected_fields)
    assert not torch.equal(*keeps)
    assert not torch.equal(keeps[0], models.field_drop(embedding, order, seed, 1, 2, "field_v1")[1])

    dropout_outputs = []
    for stream in ("dropout_v1", "dropout_v2", "mixup_dropout"):
        actual = models.perturbed_forward(model, embedding, masks, seed, 1, 1, stream)
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.default_generators[device.index].manual_seed(models.derive_seed(f"{prefix}|{stream}"))
            expected = models.forward_from_embedding(model, embedding, masks)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        dropout_outputs.append(actual)
    assert all(not torch.equal(first, second) for first, second in
               zip(dropout_outputs, dropout_outputs[1:], strict=False))
    assert_rng(device, before)
    return {"native_matches_routed_sigmoid_training_and_eval": True,
            "field_and_dropout_keys_verified": True, "field_order_and_domain_slice_verified": True,
            "cpu_and_cuda_rng_states_restored": True}


def check_mixup(x, seed, device):
    domain = x[:, -1]
    masks = models.membership(domain)
    before = rng_states(device)
    permutation, alpha = models.mixup_sample(masks, seed, 1, 1)
    repeat_perm, repeat_alpha = models.mixup_sample(masks, seed, 1, 1)
    assert torch.equal(permutation, repeat_perm) and torch.equal(alpha, repeat_alpha)
    assert not torch.equal(alpha, models.mixup_sample(masks, seed, 1, 2)[1])
    with torch.random.fork_rng(devices=[device.index]):
        key = f"m3oe-pert-ema-r4-20261214|kuairand|{seed}|1|1|mixup"
        torch.cuda.default_generators[device.index].manual_seed(models.derive_seed(key))
        expected = torch.arange(len(domain), device=device)
        for d in range(3):
            idx = torch.where(domain == d)[0]
            if len(idx) > 1:
                expected[idx] = idx[torch.randperm(len(idx), device=device)]
        concentration = torch.full((len(domain), 1), 0.4, dtype=torch.float32, device=device)
        unreflected = torch.distributions.Beta(concentration, concentration).sample()
    assert torch.equal(permutation, expected)
    assert torch.equal(alpha, torch.maximum(unreflected, 1.0 - unreflected))
    assert_rng(device, before)
    assert torch.equal(domain[permutation], domain)
    assert torch.equal(permutation.sort().values, torch.arange(len(domain), device=device))
    assert alpha.shape == (len(domain), 1) and alpha.dtype == torch.float32
    assert ((0.5 <= alpha) & (alpha <= 1.0)).all()
    assert (alpha.min() < 0.55) & (alpha.max() > 0.95)

    many = torch.where(domain == 1)[0][:8]
    singleton = torch.where(domain == 2)[0][:1]
    assert len(many) == 8 and len(singleton) == 1
    for sample in (torch.cat((many, singleton)), singleton):
        sparse = domain[sample]
        sparse_permutation, sparse_alpha = models.mixup_sample(models.membership(sparse), seed, 50, 98000)
        assert torch.equal(sparse[sparse_permutation], sparse)
        assert sparse_permutation[-1] == len(sparse) - 1
        assert sparse_alpha.shape == (len(sparse), 1)
    assert_rng(device, before)
    return {"same_domain_permutation_and_singleton_verified": True,
            "beta_sampler_fp32": True, "coefficient_min": float(alpha.min()), "coefficient_max": float(alpha.max()),
            "deterministic_mixup_stream": True}


def verify_optimizer(model, optimizer):
    assert type(optimizer) is torch.optim.Adam and len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert (group["lr"], group["betas"], group["eps"], group["weight_decay"]) == (0.001, (0.9, 0.999), 1e-8, 1e-5)
    assert not group["decoupled_weight_decay"] and not group["amsgrad"]
    assert (group["fused"], group["foreach"]) == (None, None)
    assert [id(param) for param in group["params"]] == [id(param) for param in model.parameters()]
    assert all(param.dtype == torch.float32 and param.requires_grad for param in group["params"])
    return worker.optimizer_groups(optimizer)


def assert_nonzero_gradient(loss, targets):
    gradients = torch.autograd.grad(loss, tuple(targets), retain_graph=True)
    assert all(torch.isfinite(grad).all() and torch.count_nonzero(grad) for grad in gradients)


def check_arm(bundle, config, seed, device, expected_hash, x, y, tail_x, tail_y):
    arm = config["arm"]
    frdrop = arm == worker.FRDROP
    baseline.setup(seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    assert baseline.state_digest(model.state_dict()) == expected_hash
    optimizer = worker.make_optimizer(model, config)
    groups = verify_optimizer(model, optimizer)
    shadow = baseline.Shadow(model, config["rho"])
    assert baseline.state_digest(shadow.model.state_dict()) == expected_hash
    assert all(not param.requires_grad for param in shadow.model.parameters())
    model.train()
    masks = models.membership(x[:, -1])
    order = models.field_order(model, device) if frdrop else None
    with torch.random.fork_rng(devices=[device.index]):
        embedding = model.embedding(x.T, model.features, squeeze_dim=True)
        views, logits = [], []

        def track_forward(current, value, original_masks):
            assert current is model and original_masks is masks
            views.append(value)
            logits.append(native_upper(current, value, original_masks))
            return logits[-1]

        native_upper = models.forward_from_embedding
        with patch.object(models, "forward_from_embedding", side_effect=track_forward):
            if frdrop:
                primary, aux, details = models.frdrop_objective(model, embedding, masks, y, order,
                                                                seed=seed, epoch=1, step=1)
            else:
                primary, aux, details = models.hmix_objective(model, embedding, masks, y,
                                                              seed=seed, epoch=1, step=1)
        z1, z2 = logits
        assert z1.shape == z2.shape == y.shape
        first_loss = F.binary_cross_entropy_with_logits(z1, y)
        if frdrop:
            assert_nonzero_gradient(aux, (z1, z2, embedding))
            second_loss = F.binary_cross_entropy_with_logits(z2, y)
            torch.testing.assert_close(primary, 0.5 * (first_loss + second_loss), atol=0, rtol=0)
            torch.testing.assert_close(aux, models.jeffreys_kl(z1, z2)[0], atol=0, rtol=0)
        else:
            assert views[0] is embedding
            permutation, alpha = details
            assert torch.equal(views[1][:, models.DOMAIN_START:].view(torch.int32),
                               embedding[:, models.DOMAIN_START:].view(torch.int32))
            expected_fields = alpha * embedding[:, :models.DOMAIN_START] + (
                1.0 - alpha) * embedding[permutation, :models.DOMAIN_START]
            torch.testing.assert_close(views[1][:, :models.DOMAIN_START], expected_fields, rtol=0, atol=0)
            expected_target = alpha * y + (1.0 - alpha) * y[permutation]
            assert ((expected_target > 0) & (expected_target < 1)).any()
            assert ((0 <= expected_target) & (expected_target <= 1)).all()
            torch.testing.assert_close(primary, first_loss, atol=0, rtol=0)
            torch.testing.assert_close(aux, F.binary_cross_entropy_with_logits(z2, expected_target), atol=0, rtol=0)
            assert_nonzero_gradient(primary, (z1, views[0], model.shared_weight))
            assert_nonzero_gradient(aux, (z2, views[1], embedding, model.shared_weight))

    before_shadow = shadow.model.shared_weight.detach().clone()
    altered_model = copy.deepcopy(model)
    altered_optimizer = worker.make_optimizer(altered_model, config)
    altered_shadow = baseline.Shadow(altered_model, config["rho"])
    with torch.no_grad():
        altered_shadow.model.shared_weight.fill_(123.0)

    def unexpected_shadow(*_args, **_kwargs):
        raise AssertionError("Unexpected EMA training forward")

    order_calls = []
    original_step, original_update = optimizer.step, shadow.update

    def observe_step(*args, **kwargs):
        order_calls.append("adam")
        return original_step(*args, **kwargs)

    def observe_update():
        order_calls.append("ema")
        return original_update()

    def observe_upper(*args):
        order_calls.append("upper")
        return native_upper(*args)

    def train_one(estimator, adam, history, inputs, targets, epoch, step):
        with history.model.embedding.register_forward_pre_hook(unexpected_shadow), \
                history.model.register_forward_pre_hook(unexpected_shadow):
            return worker.train_batch(estimator, adam, history, inputs, targets, order, arm,
                                      seed=seed, epoch=epoch, step=step)

    before = rng_states(device)
    with model.embedding.register_forward_hook(lambda *_: order_calls.append("embedding")), \
            patch.object(models, "forward_from_embedding", side_effect=observe_upper), \
            patch.object(optimizer, "step", side_effect=observe_step), \
            patch.object(shadow, "update", side_effect=observe_update), \
            torch.random.fork_rng(devices=[device.index]):
        train_main = train_one(model, optimizer, shadow, x, y, 1, 1)
        post_train_state = rng_states(device)
    assert order_calls == ["embedding", "upper", "upper", "adam", "ema"]
    if frdrop:
        assert all(torch.equal(first, second) for first, second in zip(before, post_train_state, strict=True))
    else:
        assert torch.equal(before[0], post_train_state[0]) and not torch.equal(before[1], post_train_state[1])
        with torch.random.fork_rng(devices=[device.index]), torch.no_grad():
            native_upper(altered_model, embedding.detach(), masks)
            assert_rng(device, post_train_state)
    with torch.random.fork_rng(devices=[device.index]):
        altered_losses, _, _ = train_one(altered_model, altered_optimizer, altered_shadow, x, y, 1, 1)
    losses, diagnostics, model_masks = train_main
    for actual, expected in zip(losses, altered_losses, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert baseline.state_digest(model.state_dict()) == baseline.state_digest(altered_model.state_dict())
    assert baseline.state_digest(shadow.model.state_dict()) != baseline.state_digest(altered_shadow.model.state_dict())
    torch.testing.assert_close(losses[2], losses[0] + 0.5 * losses[1], atol=0, rtol=0)
    expected_shadow = before_shadow.mul(config["rho"]).add(model.shared_weight.detach(), alpha=1 - config["rho"])
    torch.testing.assert_close(shadow.model.shared_weight, expected_shadow, atol=0, rtol=0)
    assert int(optimizer.state[model.shared_weight]["step"]) == 1

    tail = train_one(model, optimizer, shadow, tail_x, tail_y, 1, worker.UPDATES_PER_EPOCH)
    sums = torch.zeros(11 if frdrop else 8, device=device, dtype=torch.float64)
    for current in (train_main, tail):
        worker.add_diagnostics(sums, *current, arm)
    rows = len(x) + len(tail_x)
    recorded = worker.finalize_diagnostics(sums.cpu().tolist(), rows, 2, arm)
    for index, key in enumerate(worker.LOSS_FIELDS):
        expected = (float(losses[index]) * len(x) + float(tail[0][index]) * len(tail_x)) / rows
        assert abs(recorded[key] - expected) < 1e-15
    if frdrop:
        for index, key in enumerate(worker.MASK_FIELDS):
            keep = torch.cat((diagnostics[index], tail[1][index]))
            assert abs(recorded[key] - float((~keep).double().mean())) < 1e-15
        all_masks = torch.cat((model_masks, tail[2]), dim=1)
        discrepancy = torch.cat((diagnostics[2], tail[1][2])).abs().double()
        for mask, key in zip(all_masks, worker.DOMAIN_DISCREPANCY, strict=True):
            assert abs(recorded[key] - float(discrepancy[mask].mean())) < 1e-15
    else:
        assert tuple(recorded[key] for key in worker.MIX_ROWS) == tuple((model_masks.sum(1) + tail[2].sum(1)).tolist())
        expected_alpha = torch.cat((diagnostics[1], tail[1][1])).double().mean()
        assert abs(recorded["mix_alpha_mean"] - float(expected_alpha)) < 1e-15
        self_pairs = sum(int((perm == torch.arange(len(perm), device=device)).sum())
                         for perm in (diagnostics[0], tail[1][0]))
        assert recorded["self_pair_fraction"] == self_pairs / rows
        singleton = train_one(model, optimizer, shadow, tail_x[-1:], tail_y[-1:], 50, 98000)
        assert singleton[1][0].item() == 0 and all(torch.isfinite(value) for value in singleton[0])
    assert all(param.grad is None for param in (*shadow.model.parameters(), *altered_shadow.model.parameters()))

    validation = {}
    for name, estimator in zip(provenance.READOUTS, (model, shadow.model), strict=True):
        values = baseline.evaluate(estimator, bundle, baseline.A1, config, device)
        assert set(values) == set(provenance.METRICS) | set(provenance.COUNTS)
        validation[name] = {"model_hash": baseline.state_digest(estimator.state_dict()),
                            "validation_digest": provenance.digest(values)}
    return {"optimizer_groups": groups, "one_embedding_two_upper_forwards": True,
            "adam_precedes_single_ema_update": True, "both_objective_gradients": True,
            "online_identical_with_altered_shadow": True, "ema_gradient_and_training_forward_calls": 0,
            "last_natural_batch_rows": len(tail_x), "diagnostics_match_direct_reductions": True,
            "validation_readouts": validation}


def allowed_inputs():
    split_dir = Path("train_validation_inputs/kuairand")
    expected = {"DATA_MANIFEST.json", str(split_dir / "features.json")}
    expected.update(str(split_dir / f"{split}_{suffix}.npy")
                    for split in ("train", "validation") for suffix in ("x", "y", "row_ids"))
    opened = set()

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if path.is_relative_to(provenance.INPUT_ROOT):
            name = str(path.relative_to(provenance.INPUT_ROOT))
            if name not in expected:
                raise AssertionError(f"Unexpected frozen input access: {name}")
            opened.add(name)
        if path.suffix in WEIGHT_SUFFIXES and args[1] and any(mode in args[1] for mode in "wax+"):
            raise AssertionError(f"Unexpected write to model artifact: {path}")

    sys.addaudithook(audit)
    return opened, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("A visible and explicitly indexed CUDA device is required")
    seed = provenance.SEEDS[0]
    assert seed == 2022
    configs = [
        worker.configuration(argparse.Namespace(arm=arm, model=provenance.MODEL, data_root=provenance.INPUT_ROOT,
                                                epochs=50, batch_size=1024, eval_batch_size=40960, lr=0.001,
                                                weight_decay=1e-5, dropout=0.30, rho=0.999))
        for arm in provenance.ARMS
    ]
    assert all(config["expected_updates"] == 98000 and config["expected_exposure_rows"] == 100306600
               and config["expected_active_updates"] == 98000 and config["expected_active_rows"] == 100306600
               for config in configs)
    opened, expected = allowed_inputs()
    bundle = provenance.load_inputs(provenance.INPUT_ROOT)
    reference = provenance.verify_reference_receipt(provenance.REFERENCE_MANIFEST, seed)
    first_order = baseline.epoch_order(seed, len(bundle.train_y), 1, None)
    for epoch in provenance.EPOCHS:
        order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
        assert baseline.bytes_sha(bundle.train_row_ids[order]) == reference["order_hashes"][epoch], epoch

    baseline.setup(seed, baseline.A1, device)
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    rows = first_order[:1024]
    tail = first_order[1959 * 1024:]
    assert len(tail) == worker.SHORT_BATCH == 116
    x = torch.as_tensor(bundle.train_x[rows], device=device)
    y = torch.as_tensor(bundle.train_y[rows], device=device)
    tail_x = torch.as_tensor(bundle.train_x[tail], device=device)
    tail_y = torch.as_tensor(bundle.train_y[tail], device=device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    assert baseline.state_digest(model.state_dict()) == reference["wd_init_hash"]

    def unexpected_save(*_args, **_kwargs):
        raise AssertionError("Unexpected weight serialization")

    with torch.autocast(device_type="cuda", enabled=False), ExitStack() as checks:
        checks.enter_context(patch.object(torch, "save", side_effect=unexpected_save))
        checks.enter_context(patch.object(torch.serialization, "save", side_effect=unexpected_save))
        loss_report = check_loss(device)
        native_report = check_native_and_rng(model, x, seed, device)
        mix_report = check_mixup(x, seed, device)
        arm_reports = {
            config["arm"]: check_arm(bundle, config, seed, device, reference["wd_init_hash"], x, y, tail_x, tail_y)
            for config in configs
        }

    assert opened == expected, (opened, expected)
    weight_files = [
        path for root in (provenance.HERE, provenance.REPORT) for path in root.rglob("*")
        if path.is_file() and path.suffix in WEIGHT_SUFFIXES
    ]
    assert not weight_files, weight_files
    print(json.dumps(dict(
        status="PASS", seed=seed, torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device), device_uuid=str(torch.cuda.get_device_properties(device).uuid),
        init_hash=reference["wd_init_hash"], wd_row_orders_verified=len(provenance.EPOCHS),
        first_batch_row_hash=baseline.bytes_sha(bundle.train_row_ids[rows]),
        kl=loss_report, routed_forward_and_rng=native_report, mixup=mix_report, arms=arm_reports,
        frozen_inputs_opened=sorted(opened), test_access_count=0, saved_weight_files=0,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
