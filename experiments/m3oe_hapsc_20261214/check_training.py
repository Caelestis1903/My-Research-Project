"""Check the approved training mechanics on a genuine KuaiRand Train batch."""

import argparse
import json
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from experiments.m3oe_hapsc_20261214 import provenance
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_hapsc_20261214.models import (
    DB, DOMAIN_START, FIELD_DROP_RATE, FIELD_WIDTH, NAT, active_objective, consistency_loss,
    field_drop, field_order, forward_from_embedding, membership, perturbed_forward,
)
from experiments.m3oe_hapsc_20261214.worker import (
    DOMAIN_DISCREPANCY, UPDATES_PER_EPOCH, add_diagnostics, consistency_weight, finalize_diagnostics,
    epoch_one_parity, load_epoch_one_reference,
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
    step = UPDATES_PER_EPOCH + 1
    with torch.no_grad():
        embedding = model.embedding(x.T, model.features, squeeze_dim=True)
        with torch.random.fork_rng(devices=[device.index]):
            expected_cuda = torch.rand(16, device=device)
            expected_cpu = torch.rand(16)
        view, keep = field_drop(embedding, order, seed, 2, step)
        again, keep_again = field_drop(embedding, order, seed, 2, step)
        torch.testing.assert_close(view, again, atol=0, rtol=0)
        torch.testing.assert_close(keep, keep_again, atol=0, rtol=0)
        torch.testing.assert_close(view[:, DOMAIN_START:], embedding[:, DOMAIN_START:], atol=0, rtol=0)
        for index, (lo, hi) in enumerate(model.perturb_slices):
            expected = embedding[:, lo:hi] * (keep[:, index, None].float() / (1 - FIELD_DROP_RATE))
            torch.testing.assert_close(view[:, lo:hi], expected, atol=0, rtol=0)
        output = perturbed_forward(model, view, masks, seed, 2, step)
        torch.testing.assert_close(torch.rand(16, device=device), expected_cuda, atol=0, rtol=0)
        torch.testing.assert_close(torch.rand(16), expected_cpu, atol=0, rtol=0)
        again_output = perturbed_forward(model, view, masks, seed, 2, step)
        torch.testing.assert_close(output, again_output, atol=0, rtol=0)
        new_dropout = perturbed_forward(model, view, masks, seed, 2, step + 1)
        assert not torch.equal(output, new_dropout), "Changing the dropout key repeated the same output"
    return dict(cpu_and_cuda_rng_restored=True, repeated_keys_equal=True, domain_slice_unchanged=True,
                all_field_slices_verified=True)


def check_reduction(device):
    values = torch.tensor([[1., 3.], [2., 6.], [4., 8.], [8., 12.]], device=device)
    masks = membership(torch.tensor([0, 0, 0, 2], device=device))
    counts = masks.sum(dim=1)
    natural = consistency_loss(values, masks, counts, NAT)
    balanced = consistency_loss(values, masks, counts, DB)
    torch.testing.assert_close(natural, values.new_tensor(5.5), atol=0, rtol=0)
    torch.testing.assert_close(balanced, values.new_tensor(7.0), atol=0, rtol=0)
    try:
        empty_masks = masks[:, :0]
        consistency_loss(values[:0], empty_masks, empty_masks.sum(dim=1), DB)
    except ValueError:
        pass
    else:
        raise AssertionError("An empty batch passed the consistency reduction")
    return dict(absent_domain=1, nat=float(natural), db=float(balanced), empty_batch_rejected=True)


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

    step = UPDATES_PER_EPOCH + 1
    with ExitStack() as hooks:
        hooks.enter_context(model.embedding.register_forward_hook(online_lookup))
        hooks.enter_context(teacher.embedding.register_forward_hook(teacher_lookup))
        with torch.random.fork_rng(devices=[device.index]):
            natural = active_objective(model, teacher, x, y, NAT, order, .25, seed=seed, epoch=2, step=step)
        with torch.random.fork_rng(devices=[device.index]):
            balanced = active_objective(model, teacher, x, y, DB, order, .25, seed=seed, epoch=2, step=step)
    assert lookups == ["online", "teacher"] * 2, lookups
    for index in (0, 3, 4, 5, 6, 7):
        torch.testing.assert_close(natural[index], balanced[index], atol=0, rtol=0)
    assert not balanced[-1].requires_grad
    balanced[1].backward()
    grad = embedding_outputs[-1].grad
    keep = balanced[3].index_select(1, order)
    fields = grad[:, :DOMAIN_START].reshape(len(x), -1, FIELD_WIDTH)
    assert fields[~keep].numel() > 0 and not torch.count_nonzero(fields[~keep])
    assert torch.count_nonzero(fields[keep])
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.embedding.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.tower.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert torch.count_nonzero(grad[:, DOMAIN_START:])

    sums = torch.zeros(13, device=device, dtype=torch.float64)
    add_diagnostics(sums, balanced, len(x))
    diag = finalize_diagnostics(sums.cpu().tolist(), len(x), 1, y.size(1), .25)
    discrepancy = (balanced[-2].sigmoid() - balanced[-1]).abs()
    for domain, key in enumerate(DOMAIN_DISCREPANCY):
        expected = discrepancy[x[:, -1] == domain].double().mean().item()
        assert abs(diag[key] - expected) < 1e-15, (key, diag[key], expected)
    expected_mask = (~balanced[3]).double().mean().item()
    assert abs(diag["field_mask_fraction"] - expected_mask) < 1e-15
    assert diag["batches_present_by_domain"] == [1, 1, 1]
    assert diag["present_domains_per_batch"] == 3
    return dict(lookups=lookups, mask_and_teacher_match_across_arms=True, dropped_field_gradient_zero=True,
                surviving_field_gradient_nonzero=True, domain_gradient_nonzero=True,
                teacher_has_no_gradient=True, diagnostics_match_direct_reduction=True,
                field_mask_fraction=diag["field_mask_fraction"],
                **{key: diag[key] for key in DOMAIN_DISCREPANCY})


def check_parity_gate(seed, observed_init_hash):
    pins = provenance.PINS
    path = provenance.REFERENCE_MANIFEST
    assert baseline.sha_file(path) == pins["reference_manifest"]["sha256"]
    reference = load_epoch_one_reference(path, seed, pins["reference_manifest"]["canonical_sha256"])
    _, sha256, rows = reference
    assert sha256 == pins["epoch_1_reference"][str(seed)]["sha256"]
    first = rows["online"]
    assert observed_init_hash == first["init_hash"], (observed_init_hash, first["init_hash"])
    keys = ("row_order_hash", "updates", "optimizer_steps", "backward_calls", "ema_updates", "exposure_rows")
    train = dict({key: first[key] for key in keys}, train_supervised_loss=first["train_objective"]["loss"])
    evaluated = {
        name: {key: row[key] for key in ("model_hash", *provenance.METRICS, *provenance.COUNTS)}
        for name, row in rows.items()
    }
    assert epoch_one_parity(reference, observed_init_hash, train, evaluated)["passed"]
    modified_train = dict(train, row_order_hash="wrong", train_supervised_loss=0.)
    modified_eval = dict(evaluated, ema_fast=dict(evaluated["ema_fast"], model_hash="wrong", macro_auc=0.))
    failure = epoch_one_parity(reference, "wrong", modified_train, modified_eval)
    assert not failure["passed"]
    assert set(failure["mismatches"]) == {
        "online.init_hash", "online.row_order_hash", "online.train_loss",
        "ema_fast.init_hash", "ema_fast.row_order_hash", "ema_fast.train_loss",
        "ema_fast.model_hash", "ema_fast.macro_auc",
    }
    return dict(pinned_initial_hash_matches=True, recorded_reference_accepted=True, altered_fields_rejected=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("A visible and explicitly indexed CUDA device is required")
    seed = provenance.SEEDS[0]
    bundle = provenance.load_inputs(provenance.INPUT_ROOT)
    baseline.setup(seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    shadow = baseline.Shadow(model, .999)
    rows = baseline.epoch_order(seed, len(bundle.train_y), 2, None)[:1024]
    x = torch.as_tensor(bundle.train_x[rows], device=device)
    y = torch.as_tensor(bundle.train_y[rows], device=device)
    order = field_order(model, device)
    init_hash = baseline.state_digest(model.state_dict())
    weights = [consistency_weight(epoch) for epoch in range(1, 51)]
    assert weights[:5] == [0., .25, .5, .75, 1.] and weights[5:] == [1.] * 45
    with torch.autocast(device_type="cuda", enabled=False):
        report = dict(
            status="PASS", seed=seed, train_batch_size=len(rows),
            train_batch_row_hash=baseline.bytes_sha(bundle.train_row_ids[rows]),
            torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(device),
            device_uuid=str(torch.cuda.get_device_properties(device).uuid),
            init_hash=init_hash, parity_gate=check_parity_gate(seed, init_hash),
            numeric=check_numeric(model, x, y, device),
            rng=check_rng(model, x, order, seed, device),
            reduction=check_reduction(device),
            gradients=check_gradients_and_diagnostics(model, shadow.model, x, y, order, seed, device),
            lambda_epochs_1_to_5=weights[:5], test_access_count=0,
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
