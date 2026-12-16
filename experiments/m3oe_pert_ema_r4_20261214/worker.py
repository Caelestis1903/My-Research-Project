"""Train one pinned coupled-Adam KuaiRand trajectory and retain Validation receipts."""

import argparse
import json
import math
import os
import resource
import signal
import time
from pathlib import Path

import torch

from . import provenance
from experiments.kuairand_diagnosis_20261205 import train as baseline

from .models import (
    AUX_WEIGHT, FIELDS, FIELD_DROP_RATE, MIX_BETA, field_order, frdrop_objective, hmix_objective, membership,
)

VERSION = provenance.VERSION
FRDROP, HMIX = provenance.ARMS
TRAIN_ROWS = 2_006_132
UPDATES_PER_EPOCH = 1960
SHORT_BATCH = 116
PARAMETER_COUNT = 1_614_254
LOSS_FIELDS = ("train_primary_loss", "train_aux_loss", "train_total_loss")
MASK_FIELDS = ("field_mask_fraction_v1", "field_mask_fraction_v2")
DOMAIN_DISCREPANCY = tuple(f"mean_abs_view_diff_d{d}" for d in range(3))
MIX_FIELDS = ("mix_alpha_mean", "self_pair_fraction")
MIX_ROWS = tuple(f"mix_rows_d{d}" for d in range(3))
DIAGNOSTIC_FIELDS = (*LOSS_FIELDS, *MASK_FIELDS, *DOMAIN_DISCREPANCY, *MIX_FIELDS, *MIX_ROWS)
FORWARD_COUNTS = ("embedding_rows", "embedding_forwards", "natural_rows", "perturbed_rows", "teacher_rows",
                  "natural_forwards", "perturbed_forwards", "teacher_forwards")
TOTAL_FIELDS = ("train_seconds", "validation_seconds", "exposure_rows", "updates",
                "backward_calls", "ema_updates", *FORWARD_COUNTS)


def configuration(args):
    if args.arm not in provenance.ARMS or args.model != provenance.MODEL:
        raise ValueError("Expected a Round 4 arm and the frozen fixed1 model")
    if not args.data_root.is_absolute() or args.data_root.resolve() != provenance.INPUT_ROOT.resolve():
        raise ValueError(f"Expected frozen data root {provenance.INPUT_ROOT}")
    protocol = provenance.PROTOCOL
    for key in ("batch_size", "eval_batch_size", "epochs", "lr", "dropout", "weight_decay", "rho"):
        if getattr(args, key) != protocol[key]:
            raise ValueError(f"{args.arm} requires {key}={protocol[key]}")
    source = baseline.GA / "vendor_ga31" / "resolved_protocol.json"
    architecture = dict(json.loads(source.read_text())["model"], hidden_relu_dropout=args.dropout)
    frdrop = args.arm == FRDROP
    return dict(
        **protocol, arm=args.arm, model=args.model, base_arm=baseline.A1, architecture=architecture,
        dataset="kuairand", split="validation", optimizer="Adam", decoupled_weight_decay=False,
        supervised_kernel="bce_with_logits", aux_kernel="symmetric_bernoulli_kl" if frdrop else "bce_with_logits",
        aux_weight=AUX_WEIGHT, field_drop_rate=FIELD_DROP_RATE if frdrop else 0.0,
        field_count=FIELDS if frdrop else 0, mix_beta=None if frdrop else MIX_BETA,
        ema_training_feedback=False, learning_rate_schedule="constant",
        expected_exposure_rows=protocol["epochs"] * TRAIN_ROWS, expected_short_batch=SHORT_BATCH,
        expected_active_updates=protocol["expected_updates"], expected_active_rows=protocol["epochs"] * TRAIN_ROWS,
    )


def make_optimizer(model, config):
    optimizer = baseline.make_optimizer(model, config)
    if sum(param.numel() for group in optimizer.param_groups for param in group["params"]) != PARAMETER_COUNT:
        raise ValueError("Unexpected fixed1 Adam parameter count")
    return optimizer


def optimizer_groups(optimizer):
    return [dict(weight_decay=group["weight_decay"], tensor_count=len(group["params"]),
                 parameter_count=sum(param.numel() for param in group["params"]))
            for group in optimizer.param_groups]


@torch.no_grad()
def add_diagnostics(sums, losses, perturbation, masks, arm):
    rows = masks.size(1)
    sums[:3].add_(torch.stack(losses).to(sums.dtype), alpha=rows)
    if arm == FRDROP:
        keep1, keep2, difference = perturbation
        sums[3].add_(keep1.numel() - keep1.sum())
        sums[4].add_(keep2.numel() - keep2.sum())
        sums[5:8].add_(masks.sum(dim=1))
        abs_diff = difference.abs().sum(dim=1, dtype=sums.dtype)
        sums[8:11].add_((masks * abs_diff).sum(dim=1))
    else:
        permutation, alpha = perturbation
        sums[3].add_(alpha.sum(dtype=sums.dtype))
        sums[4].add_((permutation == torch.arange(rows, device=permutation.device)).sum())
        sums[5:8].add_(masks.sum(dim=1))


def finalize_diagnostics(values, rows, tasks, arm):
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Nonfinite Round 4 epoch diagnostic")
    if sum(values[5:8]) != rows:
        raise AssertionError("Training domain counts differ from the exposure budget")
    diagnostics = dict.fromkeys(DIAGNOSTIC_FIELDS)
    diagnostics.update(zip(LOSS_FIELDS, (value / rows for value in values[:3]), strict=True))
    if arm == FRDROP:
        diagnostics.update(zip(MASK_FIELDS, (value / (rows * FIELDS) for value in values[3:5]), strict=True))
        for key, count, total in zip(DOMAIN_DISCREPANCY, values[5:8], values[8:11], strict=True):
            diagnostics[key] = total / (count * tasks) if count else None
    else:
        diagnostics.update(zip(MIX_FIELDS, (value / rows for value in values[3:5]), strict=True))
        diagnostics.update(zip(MIX_ROWS, (int(value) for value in values[5:8]), strict=True))
    return dict(diagnostics, train_objective=dict(loss=diagnostics["train_total_loss"], **diagnostics))


def forward_counts(arm, rows, batches):
    natural = int(arm == HMIX)
    return dict(
        embedding_rows=rows, embedding_forwards=batches,
        natural_rows=natural * rows, perturbed_rows=(2 - natural) * rows, teacher_rows=0,
        natural_forwards=natural * batches, perturbed_forwards=(2 - natural) * batches, teacher_forwards=0,
    )


def train_batch(model, optimizer, shadow, x, y, order_fields, arm, *, seed, epoch, step):
    optimizer.zero_grad(set_to_none=True)
    columns = x.T
    masks = membership(columns[-1].detach())
    embedding = model.embedding(columns, model.features, squeeze_dim=True)
    if arm == FRDROP:
        primary, auxiliary, perturbation = frdrop_objective(
            model, embedding, masks, y, order_fields, seed=seed, epoch=epoch, step=step,
        )
    else:
        primary, auxiliary, perturbation = hmix_objective(
            model, embedding, masks, y, seed=seed, epoch=epoch, step=step,
        )
    loss = primary + AUX_WEIGHT * auxiliary
    loss.backward()
    optimizer.step()
    shadow.update()
    return (primary.detach(), auxiliary.detach(), loss.detach()), perturbation, masks


def train_epoch(bundle, model, optimizer, shadow, config, seed, epoch, step, device, expected_order):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    if order_hash != expected_order:
        raise ValueError(f"Natural row order differs from WD at seed {seed}, epoch {epoch}")
    arm = config["arm"]
    model.train()
    order_fields = field_order(model, device) if arm == FRDROP else None
    sums = torch.zeros(11 if arm == FRDROP else 8, device=device, dtype=torch.float64)
    start = time.perf_counter()
    seen = 0
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        losses, perturbation, masks = train_batch(model, optimizer, shadow, x, y, order_fields, arm,
                                                 seed=seed, epoch=epoch, step=step)
        add_diagnostics(sums, losses, perturbation, masks, arm)
        seen += len(rows)

    values = sums.cpu().tolist()
    train_seconds = time.perf_counter() - start
    if batch != UPDATES_PER_EPOCH or step != epoch * UPDATES_PER_EPOCH or seen != TRAIN_ROWS or len(rows) != SHORT_BATCH:
        raise AssertionError(f"Unexpected exposure or update budget at epoch {epoch}")
    return dict(
        train_seconds=train_seconds, optimizer_steps=step, updates=batch, backward_calls=batch,
        ema_updates=batch, exposure_rows=seen, covered_rows=seen, row_order_hash=order_hash,
        **forward_counts(arm, seen, batch), **finalize_diagnostics(values, seen, model.task_num, arm),
    )


def resources(device):
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def write_csv(path, rows):
    baseline.write_csv(path, rows)


def run(args, config, device, stopped):
    started = time.perf_counter()
    sources = provenance.verify_local_sources()
    reference = provenance.verify_reference_receipt(args.reference_manifest, args.seed)
    bundle = provenance.load_inputs(args.data_root)
    baseline.setup(args.seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    init_hash = baseline.state_digest(model.state_dict())
    if init_hash != reference["wd_init_hash"]:
        raise ValueError(f"Initial model differs from {provenance.WD} at seed {args.seed}")
    optimizer = make_optimizer(model, config)
    shadow = baseline.Shadow(model, config["rho"])
    estimates = dict(zip(provenance.READOUTS, (model, shadow.model), strict=True))
    identity = dict(
        arm=args.arm, seed=args.seed, dataset="kuairand", split="validation",
        data_hash=baseline.LOCK["data"]["data_hash"], source_hash=baseline.digest(sources),
        config_hash=baseline.digest(config), init_hash=init_hash, test_access_count=0,
        reference_hash=reference["reference_hash"], version=VERSION,
    )
    identity["trajectory_id"] = baseline.digest(identity)
    props = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=props.name, device_uuid=str(props.uuid),
                   pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=torch.__version__)
    output = args.output
    baseline.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=sources, data_root=str(args.data_root),
        inputs=baseline.LOCK["data"], attempt=str(output.resolve()), attempt_started=time.time(),
        reference_manifest=str(args.reference_manifest), readouts=list(estimates),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        optimizer_groups=optimizer_groups(optimizer),
    ))
    print(json.dumps(dict(arm=args.arm, seed=args.seed, device=str(device), init_hash=init_hash,
                          reference_hash=reference["reference_hash"])), flush=True)

    step = 0
    rows = []
    epochs = {}
    csv_path = output / "validation_epochs.csv"
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        expected_order = reference["order_hashes"][epoch]
        train = train_epoch(bundle, model, optimizer, shadow, config, args.seed, epoch, step, device, expected_order)
        step = train["optimizer_steps"]
        eval_start = time.perf_counter()
        evaluated = {
            name: dict(baseline.evaluate(estimator, bundle, baseline.A1, config, device),
                       model_hash=baseline.state_digest(estimator.state_dict()))
            for name, estimator in estimates.items()
        }
        memory = resources(device)
        train.update(validation_seconds=time.perf_counter() - eval_start,
                     wall_seconds=time.perf_counter() - epoch_start, **memory,
                     batch_size=config["batch_size"], last_batch_size=SHORT_BATCH,
                     lr=optimizer.param_groups[0]["lr"])
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        epochs[epoch] = dict(rows=epoch_rows, train=train, resources=memory)
        baseline.write_json(output / f"epoch_{epoch:03d}.json", epochs[epoch])
        write_csv(csv_path, rows)
        print(json.dumps(dict(
            arm=args.arm, seed=args.seed, epoch=epoch, optimizer_steps=step,
            **{key: train[key] for key in ("train_seconds", "validation_seconds", "peak_cuda_reserved_bytes")},
        )), flush=True)
    if stopped():
        return False

    online = [row for row in rows if row["readout"] == "online"]
    totals = {key: sum(row[key] for row in online) for key in TOTAL_FIELDS}
    if (len(online) != config["epochs"] or len(rows) != len(estimates) * len(online)
            or step != config["expected_updates"]
            or any(totals[key] != step for key in ("updates", "ema_updates", "backward_calls"))
            or totals["exposure_rows"] != config["expected_exposure_rows"]
            or any(totals[key] != value for key, value in
                   forward_counts(args.arm, config["expected_exposure_rows"], step).items())):
        raise AssertionError("Unexpected final epoch, optimizer, EMA, forward or exposure budget")
    best = baseline.best_by_readout(rows)
    for row in rows:
        row.update(training_seconds=totals["train_seconds"], best_epoch=best[row["readout"]]["epoch"])
        row["selected"] = int(row["epoch"] == row["best_epoch"])
    for epoch, payload in epochs.items():
        baseline.write_json(output / f"epoch_{epoch:03d}.json", payload)
    write_csv(csv_path, rows)
    baseline.write_json(output / "_SUCCESS.json", dict(
        **identity, **totals, **runtime, **resources(device), complete=True, optimizer_steps=step,
        epochs=len(online), row_count=len(rows), readouts=list(estimates), csv_sha256=baseline.sha_file(csv_path),
        training_seconds=totals["train_seconds"], wall_seconds=time.perf_counter() - started,
        selected={name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
                  for name, row in best.items()},
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=provenance.ARMS, required=True)
    parser.add_argument("--model", choices=(provenance.MODEL,), required=True)
    parser.add_argument("--seed", type=int, choices=provenance.SEEDS, required=True)
    parser.add_argument("--device", required=True)
    for name in ("data-root", "output", "reference-manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("lr", "weight-decay", "dropout", "rho"):
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    try:
        config = configuration(args)
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if not args.output.is_absolute() or not args.reference_manifest.is_absolute():
        parser.error("--output and --reference-manifest require absolute paths")
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("An explicit available CUDA device such as cuda:0 is required")
    args.output.mkdir(parents=True, exist_ok=False)
    baseline.write_json(args.output / "STARTED.json", dict(
        arm=args.arm, seed=args.seed, device=str(device), pid=os.getpid(), started=time.time(),
    ))
    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            complete = run(args, config, device, lambda: stop_signal is not None)
    except Exception as exc:
        baseline.write_json(args.output / "FAILED.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    if not complete:
        baseline.write_json(args.output / "INTERRUPTED.json", dict(signal=stop_signal, retry="fresh attempt"))
        return 128 + stop_signal
    return 0
