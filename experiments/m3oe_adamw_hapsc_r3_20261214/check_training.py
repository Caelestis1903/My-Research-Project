"""Check the approved AdamW mechanics on one seed with real Train and Validation data."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.m3oe_adamw_hapsc_r3_20261214 import provenance
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_adamw_hapsc_r3_20261214.models import (
    DOMAIN_START, FIELD_DROP_RATE, FIELD_WIDTH, active_objective, field_drop, field_order,
    forward_from_embedding, membership, perturbed_forward, stream_key,
)
from experiments.m3oe_adamw_hapsc_r3_20261214.worker import (
    CLEAN_EPOCHS, DOMAIN_DISCREPANCY, FIRST_ACTIVE_STEP, HAPSC, LAST_STEP, NORM_FIELDS,
    UPDATES_PER_EPOCH, add_diagnostics, configuration, consistency_weight, finalize_diagnostics,
    make_optimizer, optimizer_groups, parameter_norms, train_batch,
)


def bce_comparison(logits, labels):
    fused_input = logits.detach().clone().requires_grad_()
    probability_input = logits.detach().clone().requires_grad_()
    fused = F.binary_cross_entropy_with_logits(fused_input, labels)
    probability = F.binary_cross_entropy(probability_input.sigmoid(), labels)
    fused_gradient, = torch.autograd.grad(fused, fused_input)
    probability_gradient, = torch.autograd.grad(probability, probability_input)
    values = dict(fused=float(fused.detach()), probability=float(probability.detach()),
                  loss_abs_diff=float((fused - probability).detach().abs()),
                  grad_max_abs_diff=float((fused_gradient - probability_gradient).abs().max()))
    return values, (fused, probability), (fused_gradient, probability_gradient)


def check_numeric(model, x, y, device):
    model.train()
    with torch.no_grad():
        masks = membership(x.T[-1])
        embedding = model.embedding(x.T, model.features, squeeze_dim=True)
        with torch.random.fork_rng(devices=[device.index]):
            native = model(x.T)
        with torch.random.fork_rng(devices=[device.index]):
            logits = forward_from_embedding(model, embedding, masks)
        probabilities = logits.sigmoid()
        torch.testing.assert_close(probabilities, native, atol=0, rtol=0)
    moderate, losses, gradients = bce_comparison(logits, y)
    torch.testing.assert_close(*losses, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(*gradients, atol=1e-7, rtol=1e-5)
    extreme_logits = torch.tensor([[-100., 100.], [100., -100.]], device=device)
    extreme_labels = torch.tensor([[1., 0.], [0., 1.]], device=device)
    saturated, _, _ = bce_comparison(extreme_logits, extreme_labels)
    return dict(native_max_abs_diff=float((probabilities - native).abs().max()),
                moderate_logit_max_abs=float(logits.abs().max()), moderate=moderate, saturated=saturated)


def check_rng(model, x, order, seed, device):
    masks = membership(x.T[-1])
    epoch, step = CLEAN_EPOCHS + 1, FIRST_ACTIVE_STEP
    assert stream_key(seed, epoch, step, "field") == f"m3oe-adamw-hapsc-r3-20261214|kuairand|{seed}|3|3921|field"
    assert stream_key(seed, epoch, step, "dropout") == f"m3oe-adamw-hapsc-r3-20261214|kuairand|{seed}|3|3921|dropout"
    with torch.no_grad():
        embedding = model.embedding(x.T, model.features, squeeze_dim=True)
        with torch.random.fork_rng(devices=[device.index]):
            expected_cuda = torch.rand(16, device=device)
            expected_cpu = torch.rand(16)
        view, keep = field_drop(embedding, order, seed, epoch, step)
        again, keep_again = field_drop(embedding, order, seed, epoch, step)
        torch.testing.assert_close(view, again, atol=0, rtol=0)
        torch.testing.assert_close(keep, keep_again, atol=0, rtol=0)
        torch.testing.assert_close(view[:, DOMAIN_START:], embedding[:, DOMAIN_START:], atol=0, rtol=0)
        for index, (lo, hi) in enumerate(model.perturb_slices):
            expected = embedding[:, lo:hi] * (keep[:, index, None].float() / (1 - FIELD_DROP_RATE))
            torch.testing.assert_close(view[:, lo:hi], expected, atol=0, rtol=0)
        output = perturbed_forward(model, view, masks, seed, epoch, step)
        torch.testing.assert_close(torch.rand(16, device=device), expected_cuda, atol=0, rtol=0)
        torch.testing.assert_close(torch.rand(16), expected_cpu, atol=0, rtol=0)
        again_output = perturbed_forward(model, view, masks, seed, epoch, step)
        torch.testing.assert_close(output, again_output, atol=0, rtol=0)
        _, new_keep = field_drop(embedding, order, seed, epoch, step + 1)
        assert not torch.equal(keep, new_keep), "Changing the field key repeated the same mask"
        new_dropout = perturbed_forward(model, view, masks, seed, epoch, step + 1)
        assert not torch.equal(output, new_dropout), "Changing the dropout key repeated the same output"
    return dict(cpu_and_cuda_rng_restored=True, repeated_keys_equal=True, domain_slice_unchanged=True,
                all_field_slices_verified=True, changed_keys_change_masks_and_logits=True)


def check_gradients_and_diagnostics(model, teacher, x, y, order, seed, device):
    model.train()
    teacher.eval()
    embedding_outputs = []
    lookups = []

    def online_lookup(_module, _args, output):
        output.retain_grad()
        embedding_outputs.append(output)
        lookups.append("online")

    def teacher_lookup(_module, _args, output):
        assert not teacher.training and not torch.is_grad_enabled() and not output.requires_grad
        lookups.append("teacher")

    epoch, step = CLEAN_EPOCHS + 1, FIRST_ACTIVE_STEP
    weight = consistency_weight(HAPSC, epoch)
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index]):
        expected_clean = model(x.T)
        expected_target = teacher(x.T)
    with ExitStack() as hooks:
        hooks.enter_context(model.embedding.register_forward_hook(online_lookup))
        hooks.enter_context(teacher.embedding.register_forward_hook(teacher_lookup))
        with torch.random.fork_rng(devices=[device.index]):
            terms = active_objective(model, teacher, x, y, order, weight, seed=seed, epoch=epoch, step=step)
    assert lookups == ["online", "teacher"], lookups
    supervised, consistency, total, mask, _, _, perturbed, target = terms
    assert not target.requires_grad
    torch.testing.assert_close(target, expected_target, atol=0, rtol=0)
    torch.testing.assert_close(supervised, F.binary_cross_entropy(expected_clean, y), atol=1e-6, rtol=1e-5)
    expected_consistency = F.binary_cross_entropy_with_logits(perturbed, target, reduction="none").mean(dim=1).mean()
    torch.testing.assert_close(consistency, expected_consistency, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(total, supervised + weight * consistency, atol=0, rtol=0)
    consistency.backward()
    grad = embedding_outputs[-1].grad
    keep = mask.index_select(1, order)
    fields = grad[:, :DOMAIN_START].reshape(len(x), -1, FIELD_WIDTH)
    assert fields[~keep].numel() > 0 and not torch.count_nonzero(fields[~keep])
    assert torch.count_nonzero(fields[keep])
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.embedding.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.tower.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert torch.count_nonzero(grad[:, DOMAIN_START:])

    sums = torch.zeros(13, device=device, dtype=torch.float64)
    add_diagnostics(sums, terms, len(x))
    diag = finalize_diagnostics(sums.cpu().tolist(), len(x), 1, y.size(1), weight)
    discrepancy = (perturbed.sigmoid() - target).abs()
    for domain, key in enumerate(DOMAIN_DISCREPANCY):
        expected = discrepancy[x[:, -1] == domain].double().mean().item()
        assert abs(diag[key] - expected) < 1e-15, (key, diag[key], expected)
    expected_mask = (~mask).double().mean().item()
    assert abs(diag["field_mask_fraction"] - expected_mask) < 1e-15
    assert diag["batches_present_by_domain"] == [1, 1, 1]
    assert diag["present_domains_per_batch"] == 3
    return dict(lookups=lookups, dropped_field_gradient_zero=True,
                surviving_field_gradient_nonzero=True, domain_gradient_nonzero=True,
                teacher_has_no_gradient=True, diagnostics_match_direct_reduction=True,
                natural_task_sample_mean_verified=True, supervised_loss=diag["train_supervised_loss"],
                consistency_loss=diag["train_consistency_loss"], total_loss=diag["train_total_loss"],
                field_mask_fraction=diag["field_mask_fraction"],
                **{key: diag[key] for key in DOMAIN_DISCREPANCY})


def check_schedules(configs):
    ema, hapsc = configs
    expected = [0.0, 0.0, 0.125, 0.25, 0.375, 0.50, 0.625] + [0.75] * 43
    assert [consistency_weight(hapsc["arm"], epoch) for epoch in provenance.EPOCHS] == expected
    assert all(consistency_weight(ema["arm"], epoch) == 0 for epoch in provenance.EPOCHS)
    assert all(cfg["lr"] == 0.001 and cfg["learning_rate_schedule"] == "constant" for cfg in configs)
    assert FIRST_ACTIVE_STEP == 3921 and LAST_STEP == 98_000
    assert (ema["expected_active_updates"], ema["expected_active_rows"]) == (0, 0)
    assert (hapsc["expected_active_updates"], hapsc["expected_active_rows"]) == (94_080, 96_294_336)
    assert all(cfg["expected_exposure_rows"] == 100_306_600 for cfg in configs)
    return dict(lambda_by_epoch={ema["arm"]: [0.] * 50, hapsc["arm"]: expected},
                first_active_step=FIRST_ACTIVE_STEP, last_step=LAST_STEP,
                natural_rows=100_306_600, active_updates=94_080, active_rows_per_view=96_294_336,
                learning_rate=0.001)


def verify_groups(model, optimizer):
    assert isinstance(optimizer, torch.optim.AdamW)
    params = {id(param): param for param in model.parameters()}
    groups = optimizer.param_groups
    assert [group["weight_decay"] for group in groups] == [0.01, 0.0]
    assigned = []
    for group in groups:
        assert (group["lr"], group["betas"], group["eps"]) == (0.001, (0.9, 0.999), 1e-8)
        assert group["decoupled_weight_decay"] and not group["amsgrad"]
        for param in group["params"]:
            assert param.requires_grad and param.dtype == torch.float32
            assert (param.ndim >= 2) == (group["weight_decay"] == 0.01)
            assigned.append(id(param))
    assert len(assigned) == len(set(assigned)) == len(params)
    assert set(assigned) == params.keys()
    assert sum(param.numel() for param in params.values()) == 1_614_254
    return optimizer_groups(optimizer)


def training_excerpt(bundle, config, seed, device, init_hash, orders):
    baseline.setup(seed, baseline.A1, device)
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    model = baseline.build_model(bundle, baseline.A1).to(device)
    assert baseline.state_digest(model.state_dict()) == init_hash
    optimizer = make_optimizer(model, config)
    groups = verify_groups(model, optimizer)
    shadow = baseline.Shadow(model, config["rho"])
    assert baseline.state_digest(shadow.model.state_dict()) == init_hash
    before = parameter_norms(model)
    receipts = {}
    for epoch, n_batches in ((1, 200), (2, 1)):
        model.train()
        weight = consistency_weight(config["arm"], epoch)
        losses = []

        def unexpected_teacher(*_args):
            raise AssertionError("Clean training must skip the teacher forward")

        with patch.object(torch.random, "fork_rng", side_effect=AssertionError("Clean training forked RNG")), \
                shadow.model.embedding.register_forward_hook(unexpected_teacher):
            for index in range(n_batches):
                offset = index * config["batch_size"]
                rows = orders[epoch][offset:offset + config["batch_size"]]
                x = torch.as_tensor(bundle.train_x[rows], device=device)
                y = torch.as_tensor(bundle.train_y[rows], device=device)
                loss, active = train_batch(model, optimizer, shadow, x, y, None, weight,
                                           seed=seed, epoch=epoch, step=(epoch - 1) * UPDATES_PER_EPOCH + index + 1)
                assert active is None
                losses.append(loss)
        measured = parameter_norms(model)
        if epoch == 1:
            assert int(optimizer.state[model.shared_weight]["step"]) == 200
            assert all(measured[key] > 0.01 for key in NORM_FIELDS[:4]), measured
        weights = {id(table.weight): table.weight for table in model.embedding.embed_dict.values()}
        domain_index = bundle.features.columns.index("domain_indicator")
        domain_table = model.embedding.embed_dict[str(domain_index)]
        assert id(domain_table.weight) in weights and model.features[-1].name == domain_index
        with torch.no_grad():
            expected_embedding = torch.cat([weight.flatten().double() for weight in weights.values()]).abs().mean()
        assert abs(measured["embedding_abs_mean"] - float(expected_embedding)) < 1e-8
        validation = {}
        for name, estimator in zip(provenance.READOUTS, (model, shadow.model), strict=True):
            values = baseline.evaluate(estimator, bundle, baseline.A1, config, device)
            assert set(values) == set(provenance.METRICS) | set(provenance.COUNTS)
            validation[name] = dict(model_hash=baseline.state_digest(estimator.state_dict()),
                                    validation_digest=provenance.digest(values))
        receipts[f"e{epoch}_excerpt"] = dict(
            updates=n_batches, rows=n_batches * config["batch_size"],
            train_loss=float(torch.stack(losses).double().mean()),
            per_batch_loss_digest=provenance.digest(torch.stack(losses).tolist()),
            model_and_validation=validation, parameter_norms=measured,
        )
    return dict(optimizer_groups=groups, initial_parameter_norms=before, **receipts)


def allowed_inputs():
    directory = Path("train_validation_inputs/kuairand")
    expected = {"DATA_MANIFEST.json", str(directory / "features.json")}
    expected.update(str(directory / f"{split}_{suffix}.npy")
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
    configs = [
        configuration(argparse.Namespace(arm=arm, model=provenance.MODEL, data_root=provenance.INPUT_ROOT,
                                         epochs=50, batch_size=1024, eval_batch_size=40960, lr=.001,
                                         weight_decay=.01, dropout=.3, rho=.999))
        for arm in provenance.ARMS
    ]
    assert {key for key in configs[0] if configs[0][key] != configs[1][key]} == {
        "arm", "clean_epochs", "lambda_schedule", "expected_active_updates", "expected_active_rows",
    }
    opened, expected = allowed_inputs()
    bundle = provenance.load_inputs(provenance.INPUT_ROOT)
    reference = provenance.verify_reference_receipt(provenance.REFERENCE_MANIFEST, seed)
    orders = {}
    for epoch in provenance.EPOCHS:
        indices = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
        assert baseline.bytes_sha(bundle.train_row_ids[indices]) == reference["order_hashes"][epoch], epoch
        if epoch <= 3:
            orders[epoch] = indices

    with torch.autocast(device_type="cuda", enabled=False), ExitStack() as checks:
        def unexpected_save(*_args, **_kwargs):
            raise AssertionError("Unexpected weight serialization")

        checks.enter_context(patch.object(torch, "save", side_effect=unexpected_save))
        checks.enter_context(patch.object(torch.serialization, "save", side_effect=unexpected_save))
        excerpts = [training_excerpt(bundle, config, seed, device, reference["wd_init_hash"], orders)
                    for config in configs]
        assert excerpts[0] == excerpts[1], "Clean E1/E2 excerpts diverged"

        baseline.setup(seed, baseline.A1, device)
        model = baseline.build_model(bundle, baseline.A1).to(device)
        shadow = baseline.Shadow(model, .999)
        rows = orders[3][:1024]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        order = field_order(model, device)
        assert opened == expected, (opened, expected)
        weight_suffixes = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle"}
        weight_files = [path for root in (provenance.HERE, provenance.REPORT) for path in root.rglob("*")
                        if path.is_file() and path.suffix in weight_suffixes]
        assert not weight_files, weight_files
        report = dict(
            status="PASS", seed=seed, train_batch_size=len(rows),
            train_batch_row_hash=baseline.bytes_sha(bundle.train_row_ids[rows]),
            torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(device),
            device_uuid=str(torch.cuda.get_device_properties(device).uuid),
            init_hash=reference["wd_init_hash"], wd_row_orders_verified=len(provenance.EPOCHS),
            clean_excerpts_exactly_equal=True, **excerpts[0],
            numeric=check_numeric(model, x, y, device),
            rng=check_rng(model, x, order, seed, device),
            gradients=check_gradients_and_diagnostics(model, shadow.model, x, y, order, seed, device),
            schedules=check_schedules(configs), frozen_inputs_opened=sorted(opened), test_access_count=0,
            saved_weight_files=len(weight_files), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
