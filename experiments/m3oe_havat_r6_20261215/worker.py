"""Train one pinned Round 6 KuaiRand trajectory and retain Validation receipts."""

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
from experiments.kuairand_step2_20261207 import worker as step2
from experiments.m3oe_hapsc_r2_20261214.worker import epoch_parity, wd_configuration as native_wd_configuration

from .models import (
    DOMAIN_START, EPS_REL, FIELDS, FIELD_DROP_RATE, XI, field_order, membership, objective,
)

VERSION = provenance.VERSION
FIELD, FSD = provenance.ARMS
TRAIN_ROWS = 2_006_132
UPDATES_PER_EPOCH = 1960
SHORT_BATCH = 116
CLEAN_EPOCHS = 3
PARAMETER_COUNTS = dict.fromkeys(provenance.ARMS, 1_614_254)
PARAMETER_TENSORS = 134
PARITY_FIELDS = {1: "epoch1_parity", 3: "epoch3_parity"}
DOMAIN_DISCREPANCY = tuple(f"mean_abs_adv_diff_d{d}" for d in range(3))
FORWARD_COUNTS = tuple(
    f"{path}_{unit}" for path in ("embedding", "natural", "probe", "perturbed", "teacher")
    for unit in ("rows", "forwards")
)
UPDATE_COUNTS = ("updates", "backward_calls", "ema_updates", "ema_fast_updates", "ema_teacher_updates")
TOTAL_FIELDS = ("train_seconds", "validation_seconds", "exposure_rows", *UPDATE_COUNTS, *FORWARD_COUNTS)


def wd_configuration(args):
    return native_wd_configuration(argparse.Namespace(**(vars(args) | {"model": provenance.MODEL})))


def configuration(args):
    if args.arm not in provenance.ARMS or args.model != provenance.MODEL_BY_ARM[args.arm]:
        raise ValueError("Model must match the registered Round 6 arm")
    if args.rho_teacher != provenance.TEACHER_RHO:
        raise ValueError(f"{args.arm} requires rho_teacher={provenance.TEACHER_RHO}")
    wd = wd_configuration(args)
    return wd | dict(
        arm=args.arm, model=args.model,
        dataset="kuairand", split="validation", optimizer="Adam", decoupled_weight_decay=False,
        rho_teacher=args.rho_teacher, fast_training_feedback=False, teacher_training_feedback=True,
        clean_epochs=CLEAN_EPOCHS, clean_supervised_kernel="probability_bce",
        active_supervised_kernel="bce_with_logits", vat_kernel="bce_with_logits",
        non_domain_width=DOMAIN_START, field_count=FIELDS,
        field_drop_rate=FIELD_DROP_RATE if args.arm == FSD else 0.0, xi=XI, eps_rel=EPS_REL[args.arm],
        lambda_schedule="min(1.0, max(0.0, (epoch - 3) / 6.0))", learning_rate_schedule="constant",
        expected_exposure_rows=50 * TRAIN_ROWS, expected_short_batch=SHORT_BATCH,
        expected_clean_updates=3 * UPDATES_PER_EPOCH, expected_clean_rows=3 * TRAIN_ROWS,
        expected_active_updates=47 * UPDATES_PER_EPOCH, expected_active_rows=47 * TRAIN_ROWS,
    )


def consistency_weight(epoch):
    return min(1.0, max(0.0, (epoch - CLEAN_EPOCHS) / 6.0))


def build_model(bundle, arm):
    """Construct the registered CPU model using the caller's initialization RNG."""
    model = baseline.build_model(bundle, baseline.A1)
    parameters = tuple(model.parameters())
    if len(parameters) != PARAMETER_TENSORS or sum(param.numel() for param in parameters) != PARAMETER_COUNTS[arm]:
        raise ValueError(f"Unexpected parameter count for {arm}")
    return model


def initialize_model(bundle, arm, seed, device):
    baseline.setup(seed, baseline.A1, device)
    return build_model(bundle, arm).to(device)


class DualShadow:
    def __init__(self, model, config):
        self.fast = baseline.Shadow(model, config["rho"])
        self.teacher = baseline.Shadow(model, config["rho_teacher"])
        self.fast.model.eval()
        self.teacher.model.eval()

    def update(self):
        self.fast.update()
        self.teacher.update()

    def readouts(self, model):
        return dict(zip(provenance.READOUTS, (model, self.fast.model, self.teacher.model), strict=True))


def optimizer_groups(optimizer):
    return [dict(weight_decay=group["weight_decay"], tensor_count=len(group["params"]),
                 parameter_count=sum(param.numel() for param in group["params"]))
            for group in optimizer.param_groups]


def training_diagnostics(supervised, vat, total, weight, norm, nonzero=None, difference=(None,) * 3, mask_fraction=0.0):
    diagnostics = {
        "train_sup_loss": supervised, "train_vat_loss": vat, "train_total_loss": total, "lambda": weight,
        "emb_nd_norm_mean": norm, "adv_grad_nonzero_frac": nonzero, "field_mask_fraction": mask_fraction,
        **dict(zip(DOMAIN_DISCREPANCY, difference, strict=True)),
    }
    return dict(diagnostics, train_objective=dict(loss=total, **diagnostics))


def forward_counts(rows, updates, active):
    return dict(
        embedding_rows=rows, natural_rows=rows, probe_rows=active * rows,
        perturbed_rows=active * rows, teacher_rows=active * rows,
        embedding_forwards=updates, natural_forwards=updates, probe_forwards=active * updates,
        perturbed_forwards=active * updates, teacher_forwards=active * updates,
    )


def check_epoch_budget(train, epoch, expected_order):
    if (train["row_order_hash"] != expected_order
            or train["optimizer_steps"] != epoch * UPDATES_PER_EPOCH
            or train["exposure_rows"] != TRAIN_ROWS
            or any(train[key] != UPDATES_PER_EPOCH for key in UPDATE_COUNTS)):
        raise ValueError(f"Frozen row order or update budget differs at epoch {epoch}")


def train_clean_fixed1(bundle, model, optimizer, shadows, config, seed, epoch, step, device, expected_order):
    norm_sum = torch.zeros((), device=device, dtype=torch.float64)
    calls = 0

    def measure(_layer, _args, output):
        nonlocal calls
        calls += 1
        norm_sum.add_(output.detach()[:, :DOMAIN_START].norm(dim=1).sum(dtype=torch.float64))

    with model.embedding.register_forward_hook(measure):
        native = step2.train_epoch(bundle, model, optimizer, shadows, config, None, None, seed, epoch, step, device)
    loss = native["train_objective"]["loss"]
    rows, updates = native["exposure_rows"], native["updates"]
    norm = norm_sum.item() / rows
    if calls != updates or (rows - 1) % config["batch_size"] + 1 != SHORT_BATCH:
        raise AssertionError(f"Unexpected fixed1 embedding exposure at epoch {epoch}")
    if not math.isfinite(norm):
        raise FloatingPointError(f"Nonfinite fixed1 embedding norm at epoch {epoch}")
    train = dict(native, ema_fast_updates=updates, ema_teacher_updates=updates,
                 **forward_counts(rows, updates, False), **training_diagnostics(loss, None, loss, 0., norm))
    check_epoch_budget(train, epoch, expected_order)
    return train


def train_batch(model, optimizer, shadows, x, y, weight, *, arm, order, seed, epoch, step):
    optimizer.zero_grad(set_to_none=True)
    masks = membership(x[:, -1])
    terms = objective(model, shadows.teacher.model, x, y, masks, weight,
                      arm=arm, order=order, seed=seed, epoch=epoch, step=step)
    terms.loss.backward()
    optimizer.step()
    shadows.update()
    return terms, masks


@torch.no_grad()
def add_batch_diagnostics(sums, terms, masks):
    rows = masks.size(1)
    sums[0].add_(terms.supervised.detach(), alpha=rows)
    sums[2].add_(terms.loss.detach(), alpha=rows)
    sums[3].add_(terms.raw_norm.sum(dtype=torch.float64))
    sums[1].add_(terms.vat.detach(), alpha=rows)
    sums[4].add_(terms.gradient_nonzero.sum())
    sums[5:8].add_(masks.sum(dim=1))
    difference = terms.abs_difference.sum(dim=1, dtype=torch.float64)
    sums[8:11].add_((masks * difference).sum(dim=1))
    sums[11].add_(terms.dropped_fields)


def train_logits_epoch(bundle, model, optimizer, shadows, config, seed, epoch, step, device,
                       expected_order, order_fields):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    if order_hash != expected_order:
        raise ValueError(f"Frozen row order differs at seed {seed}, epoch {epoch}")
    weight = consistency_weight(epoch)
    model.train()
    sums = torch.zeros(12, device=device, dtype=torch.float64)
    start = time.perf_counter()
    seen = 0
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        terms, masks = train_batch(model, optimizer, shadows, x, y, weight,
                                   arm=config["arm"], order=order_fields, seed=seed, epoch=epoch, step=step)
        add_batch_diagnostics(sums, terms, masks)
        seen += len(rows)
    values = sums.cpu().tolist()
    train_seconds = time.perf_counter() - start
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError(f"Nonfinite epoch diagnostics at epoch {epoch}")
    if len(rows) != SHORT_BATCH or sum(values[5:8]) != seen:
        raise AssertionError(f"Unexpected batch or domain count at epoch {epoch}")
    difference = tuple(total / (count * model.task_num) if count else None
                       for count, total in zip(values[5:8], values[8:11], strict=True))
    train = dict(
        train_seconds=train_seconds, optimizer_steps=step, **dict.fromkeys(UPDATE_COUNTS, batch),
        exposure_rows=seen, covered_rows=seen, row_order_hash=order_hash,
        **forward_counts(seen, batch, True),
        **training_diagnostics(values[0] / seen, values[1] / seen,
                               values[2] / seen, weight, values[3] / seen,
                               values[4] / seen, difference, values[11] / (FIELDS * seen)),
    )
    check_epoch_budget(train, epoch, expected_order)
    return train


def evaluate(model, bundle, config, device):
    return baseline.evaluate(model, bundle, baseline.A1, config, device)


def resources(device):
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run(args, config, device, stopped):
    started = time.perf_counter()
    sources = provenance.verify_local_sources()
    reference = provenance.verify_reference_receipt(args.reference_manifest, args.seed)
    bundle = provenance.load_inputs(args.data_root)
    model = initialize_model(bundle, args.arm, args.seed, device)
    init_hash = baseline.state_digest(model.state_dict())
    if init_hash != reference["wd_init_hash"]:
        raise ValueError(f"Initial model differs from {provenance.WD} at seed {args.seed}")
    optimizer = baseline.make_optimizer(model, config)
    shadows = DualShadow(model, config)
    estimates = shadows.readouts(model)
    shadow_init_hashes = {name: baseline.state_digest(estimator.state_dict())
                          for name, estimator in estimates.items() if estimator is not model}
    if any(hash_ != init_hash for hash_ in shadow_init_hashes.values()):
        raise ValueError("Initial EMA parameters differ from online parameters")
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
        reference_manifest=str(args.reference_manifest), readouts=list(estimates), shadow_init_hashes=shadow_init_hashes,
        parameter_count=PARAMETER_COUNTS[args.arm], optimizer_groups=optimizer_groups(optimizer),
    ))
    print(json.dumps(dict(arm=args.arm, seed=args.seed, device=str(device), init_hash=init_hash,
                          reference_hash=reference["reference_hash"])), flush=True)
    wd_config = wd_configuration(args)
    order_fields = field_order(model, device)
    parity_references = {
        epoch: provenance.fixed1_epoch_reference(reference["wd_record"], epoch)
        for epoch in PARITY_FIELDS
    }
    parity = dict.fromkeys(PARITY_FIELDS.values())
    step = 0
    rows = []
    epochs = {}
    csv_path = output / "validation_epochs.csv"
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        expected_order = reference["order_hashes"][epoch]
        if epoch <= CLEAN_EPOCHS:
            train = train_clean_fixed1(bundle, model, optimizer, shadows, wd_config, args.seed, epoch, step,
                                       device, expected_order)
        else:
            train = train_logits_epoch(bundle, model, optimizer, shadows, config, args.seed, epoch, step,
                                       device, expected_order, order_fields)
        step = train["optimizer_steps"]
        eval_start = time.perf_counter()
        evaluated = {
            name: dict(evaluate(estimator, bundle, config, device), model_hash=baseline.state_digest(estimator.state_dict()))
            for name, estimator in estimates.items()
        }
        memory = resources(device)
        train.update(validation_seconds=time.perf_counter() - eval_start,
                     wall_seconds=time.perf_counter() - epoch_start, **memory,
                     batch_size=config["batch_size"], last_batch_size=SHORT_BATCH, lr=optimizer.param_groups[0]["lr"])
        epoch_proofs = dict.fromkeys(PARITY_FIELDS.values())
        if epoch in parity_references:
            proof = epoch_parity(parity_references[epoch], init_hash,
                                 dict(train, train_supervised_loss=train["train_sup_loss"]),
                                 evaluated, expected_order)
            key = PARITY_FIELDS[epoch]
            parity[key] = epoch_proofs[key] = proof
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        epochs[epoch] = dict(rows=epoch_rows, train=train, resources=memory, **epoch_proofs)
        baseline.write_json(output / f"epoch_{epoch:03d}.json", epochs[epoch])
        baseline.write_csv(csv_path, rows)
        if epoch in parity_references:
            if not proof["passed"]:
                raise ValueError(f"Epoch {epoch} WD parity failed at seed {args.seed}: {', '.join(proof['mismatches'])}")
            provenance.verify_fixed1_parity(reference["wd_record"], proof,
                                            {row["readout"]: row for row in epoch_rows}, train, epoch)
        print(json.dumps(dict(
            arm=args.arm, seed=args.seed, epoch=epoch, optimizer_steps=step,
            **{key: train[key] for key in ("train_seconds", "validation_seconds", "peak_cuda_reserved_bytes")},
        )), flush=True)
    if stopped():
        return False

    online = [row for row in rows if row["readout"] == "online"]
    totals = {key: sum(row[key] for row in online) for key in TOTAL_FIELDS}
    expected_forwards = forward_counts(config["expected_exposure_rows"], config["expected_updates"], False)
    for path in ("probe", "perturbed", "teacher"):
        expected_forwards[f"{path}_rows"] = config["expected_active_rows"]
        expected_forwards[f"{path}_forwards"] = config["expected_active_updates"]
    if (len(online) != config["epochs"] or len(rows) != len(estimates) * len(online)
            or step != config["expected_updates"] or any(totals[key] != step for key in UPDATE_COUNTS)
            or totals["exposure_rows"] != config["expected_exposure_rows"]
            or any(totals[key] != value for key, value in expected_forwards.items())):
        raise AssertionError("Unexpected final epoch, optimizer, EMA, forward or exposure budget")
    best = baseline.best_by_readout(rows)
    for row in rows:
        row.update(training_seconds=totals["train_seconds"], best_epoch=best[row["readout"]]["epoch"])
        row["selected"] = int(row["epoch"] == row["best_epoch"])
    for epoch, payload in epochs.items():
        baseline.write_json(output / f"epoch_{epoch:03d}.json", payload)
    baseline.write_csv(csv_path, rows)
    baseline.write_json(output / "_SUCCESS.json", dict(
        **identity, **totals, **runtime, **resources(device), complete=True, optimizer_steps=step,
        epochs=len(online), row_count=len(rows), readouts=list(estimates), csv_sha256=baseline.sha_file(csv_path),
        training_seconds=totals["train_seconds"], wall_seconds=time.perf_counter() - started, **parity,
        selected={name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")} for name, row in best.items()},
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
    for name in ("lr", "weight-decay", "dropout", "rho", "rho-teacher"):
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    try:
        config = configuration(args)
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if not args.output.is_absolute() or not args.reference_manifest.is_absolute():
        parser.error("--output and --reference-manifest require absolute paths")
    if device.type != "cuda" or device.index is None or not 0 <= device.index < torch.cuda.device_count():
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
