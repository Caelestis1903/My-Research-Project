"""Check the approved training mechanics on a genuine KuaiRand Train batch."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from experiments.m3oe_hapsc_r2_20261214 import provenance
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_hapsc_r2_20261214.models import (
    DOMAIN_START, FIELD_DROP_RATE, FIELD_WIDTH, active_objective, field_drop, field_order,
    forward_from_embedding, membership, perturbed_forward, stream_key,
)
from experiments.m3oe_hapsc_r2_20261214.worker import (
    CLEAN_COUNTERS, CLEAN_EPOCHS, DOMAIN_DISCREPANCY, FIRST_ACTIVE_STEP, LAST_STEP, PARITY_FIELDS,
    add_diagnostics, configuration, consistency_weight, cosine_learning_rate, epoch_parity,
    finalize_diagnostics, load_epoch_reference, wd_configuration,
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
    assert stream_key(seed, epoch, step, "field") == f"m3oe-hapsc-r2-20261214|kuairand|{seed}|9|15681|field"
    assert stream_key(seed, epoch, step, "dropout") == f"m3oe-hapsc-r2-20261214|kuairand|{seed}|9|15681|dropout"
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


def check_gradients_and_diagnostics(model, teacher, x, y, order, seed, device, configs):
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
    weight = consistency_weight(epoch)
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index]):
        expected_clean = model(x.T)
        expected_target = teacher(x.T)
    with ExitStack() as hooks:
        hooks.enter_context(model.embedding.register_forward_hook(online_lookup))
        hooks.enter_context(teacher.embedding.register_forward_hook(teacher_lookup))
        objectives = {}
        for config in configs:
            with torch.random.fork_rng(devices=[device.index]):
                objectives[config["arm"]] = active_objective(
                    model, teacher, x, y, order, weight, seed=seed, epoch=epoch, step=step,
                )
    assert lookups == ["online", "teacher"] * 2, lookups
    late, cosine = (objectives[arm] for arm in provenance.ARMS)
    torch.testing.assert_close(late, cosine, atol=0, rtol=0)
    supervised, consistency, total, mask, _, _, perturbed, target = cosine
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
    add_diagnostics(sums, cosine, len(x))
    diag = finalize_diagnostics(sums.cpu().tolist(), len(x), 1, y.size(1), weight)
    discrepancy = (perturbed.sigmoid() - target).abs()
    for domain, key in enumerate(DOMAIN_DISCREPANCY):
        expected = discrepancy[x[:, -1] == domain].double().mean().item()
        assert abs(diag[key] - expected) < 1e-15, (key, diag[key], expected)
    expected_mask = (~mask).double().mean().item()
    assert abs(diag["field_mask_fraction"] - expected_mask) < 1e-15
    assert diag["batches_present_by_domain"] == [1, 1, 1]
    assert diag["present_domains_per_batch"] == 3
    return dict(lookups=lookups, all_objective_terms_match_across_arms=True, dropped_field_gradient_zero=True,
                surviving_field_gradient_nonzero=True, domain_gradient_nonzero=True,
                teacher_has_no_gradient=True, diagnostics_match_direct_reduction=True,
                natural_task_sample_mean_verified=True, supervised_loss=diag["train_supervised_loss"],
                consistency_loss=diag["train_consistency_loss"], total_loss=diag["train_total_loss"],
                field_mask_fraction=diag["field_mask_fraction"],
                **{key: diag[key] for key in DOMAIN_DISCREPANCY})


def check_parity_gates(seed, observed_init_hash, bundle):
    path = provenance.REFERENCE_MANIFEST
    receipt = provenance.verify_reference_receipt(path, seed)
    report = {}
    for epoch, field in PARITY_FIELDS.items():
        reference = load_epoch_reference(path, seed, receipt["reference_hash"], epoch)
        order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
        observed_order = baseline.bytes_sha(bundle.train_row_ids[order])
        assert observed_order == receipt["order_hashes"][epoch]
        report[field] = check_parity_gate(reference, observed_init_hash, observed_order, epoch)
    return report


def check_parity_gate(reference, observed_init_hash, observed_order, epoch):
    _, sha256, rows = reference
    first = rows["online"]
    assert observed_init_hash == first["init_hash"], (observed_init_hash, first["init_hash"])
    assert first["row_order_hash"] == observed_order
    train = dict({key: first[key] for key in CLEAN_COUNTERS}, row_order_hash=observed_order,
                 train_supervised_loss=first["train_objective"]["loss"])
    evaluated = {
        name: {key: row[key] for key in ("model_hash", *provenance.METRICS, *provenance.COUNTS)}
        for name, row in rows.items()
    }
    proof = epoch_parity(reference, observed_init_hash, train, evaluated, observed_order)
    assert proof["passed"] and proof["reference_sha256"] == sha256
    scalar_counts = Counter(map(len, proof["validation_scalars"].values()))
    assert scalar_counts == {51: 2} and len(provenance.METRICS) == 33
    modified_train = dict(train, row_order_hash="wrong", train_supervised_loss=0.,
                          **{key: -1 for key in CLEAN_COUNTERS})
    modified_eval = {
        name: {key: "wrong" if key == "model_hash" else -1 for key in values}
        for name, values in evaluated.items()
    }
    failure = epoch_parity(reference, "wrong", modified_train, modified_eval, observed_order)
    assert not failure["passed"]
    fields = ("init_hash", "row_order_hash", "train_loss", *CLEAN_COUNTERS,
              "model_hash", *provenance.METRICS, *provenance.COUNTS)
    assert set(failure["mismatches"]) == {
        "reference_manifest.row_order_hash", *(f"{name}.{key}" for name in provenance.READOUTS for key in fields),
    }
    return dict(epoch=epoch, reference_sha256=sha256, observed_order_matches=True,
                pinned_initial_hash_matches=True, recorded_reference_accepted=True,
                validation_metrics_per_readout=len(provenance.METRICS),
                validation_counts_per_readout=len(provenance.COUNTS), altered_fields_rejected=True)


def check_schedules():
    weights = [consistency_weight(epoch) for epoch in range(1, 51)]
    assert weights == [0.] * 8 + [index / 12 for index in range(1, 6)] + [.5] * 37
    assert FIRST_ACTIVE_STEP == 15_681 and LAST_STEP == 98_000
    rates = [cosine_learning_rate(step) for step in range(FIRST_ACTIVE_STEP, LAST_STEP + 1)]
    midpoint = (len(rates) - 1) // 2
    assert len(rates) == 82_320 and rates[0] == .001 and rates[-1] == .0001
    assert rates[midpoint] > .00055 > rates[midpoint + 1]
    assert all(left > right for left, right in zip(rates, rates[1:]))
    return dict(lambda_epochs_1_to_14=weights[:14], lambda_epochs_15_to_50=weights[-1],
                first_global_step=FIRST_ACTIVE_STEP, last_global_step=LAST_STEP,
                first_lr=rates[0], midpoint_bracket=rates[midpoint:midpoint + 2], last_lr=rates[-1],
                decay_steps=len(rates), strictly_decreasing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("A visible and explicitly indexed CUDA device is required")
    seed = provenance.SEEDS[0]
    configs = []
    for arm in provenance.ARMS:
        native_args = argparse.Namespace(arm=arm, model=provenance.MODEL, data_root=provenance.INPUT_ROOT,
                                         epochs=50, batch_size=1024, eval_batch_size=40960, lr=.001,
                                         weight_decay=1e-5, dropout=.3, rho=.999)
        wd = wd_configuration(native_args)
        config = configuration(native_args)
        assert all(config[key] == value for key, value in wd.items())
        configs.append(config)
    assert {key for key in configs[0] if configs[0][key] != configs[1][key]} == {"arm", "learning_rate_schedule"}
    bundle = provenance.load_inputs(provenance.INPUT_ROOT)
    baseline.setup(seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    shadow = baseline.Shadow(model, .999)
    rows = baseline.epoch_order(seed, len(bundle.train_y), CLEAN_EPOCHS + 1, None)[:1024]
    x = torch.as_tensor(bundle.train_x[rows], device=device)
    y = torch.as_tensor(bundle.train_y[rows], device=device)
    order = field_order(model, device)
    init_hash = baseline.state_digest(model.state_dict())
    with torch.autocast(device_type="cuda", enabled=False):
        report = dict(
            status="PASS", seed=seed, train_batch_size=len(rows),
            train_batch_row_hash=baseline.bytes_sha(bundle.train_row_ids[rows]),
            torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(device),
            device_uuid=str(torch.cuda.get_device_properties(device).uuid),
            init_hash=init_hash, parity_gates=check_parity_gates(seed, init_hash, bundle),
            numeric=check_numeric(model, x, y, device),
            rng=check_rng(model, x, order, seed, device),
            gradients=check_gradients_and_diagnostics(model, shadow.model, x, y, order, seed, device, configs),
            schedules=check_schedules(), test_access_count=0, saved_weight_files=0,
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
