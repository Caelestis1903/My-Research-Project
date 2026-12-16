"""Train one pinned HA-PSC KuaiRand trajectory and retain Validation receipts."""

import argparse
import hashlib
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

from .models import FIELDS, FIELD_DROP_RATE, active_objective, field_order

VERSION = provenance.VERSION
LATE, COS = provenance.ARMS
TRAIN_ROWS = 2_006_132
UPDATES_PER_EPOCH = 1960
SHORT_BATCH = 116
CLEAN_EPOCHS = 8
FIRST_ACTIVE_STEP = CLEAN_EPOCHS * UPDATES_PER_EPOCH + 1
LAST_STEP = len(provenance.EPOCHS) * UPDATES_PER_EPOCH
PARITY_FIELDS = {1: "epoch1_parity", CLEAN_EPOCHS: "epoch8_parity"}
CLEAN_COUNTERS = ("updates", "optimizer_steps", "backward_calls", "ema_updates", "exposure_rows")
DOMAIN_PRESENCE = tuple(f"batches_present_d{d}" for d in range(3))
DOMAIN_DISCREPANCY = tuple(f"mean_abs_pred_diff_d{d}" for d in range(3))
FORWARD_COUNTS = ("natural_rows", "perturbed_rows", "teacher_rows",
                  "natural_forwards", "perturbed_forwards", "teacher_forwards")
TOTAL_FIELDS = ("train_seconds", "validation_seconds", "exposure_rows", "updates",
                "backward_calls", "ema_updates", *FORWARD_COUNTS)


def wd_configuration(args):
    return step2.configuration(argparse.Namespace(**dict(
        vars(args), arm=provenance.WD, regularizer="none", dombal=False,
        lambda_tr=None, kappa=None, lambda_p=None,
    )))


def configuration(args):
    return dict(
        wd_configuration(args), arm=args.arm, dataset="kuairand", split="validation",
        epoch1_kernel="probability_bce", clean_epochs=CLEAN_EPOCHS, active_supervised_kernel="bce_with_logits",
        consistency_kernel="bce_with_logits", consistency_reduction="natural",
        field_drop_rate=FIELD_DROP_RATE, field_count=FIELDS,
        lambda_schedule="0.50 * min(1.0, max(0.0, (epoch - 8) / 6.0))",
        learning_rate_schedule="cosine_steps_15681_to_98000" if args.arm == COS else "constant",
        expected_exposure_rows=100_306_600, expected_short_batch=SHORT_BATCH,
        expected_active_updates=82_320, expected_active_rows=84_257_544,
    )


def consistency_weight(epoch):
    return 0.50 * min(1.0, max(0.0, (epoch - CLEAN_EPOCHS) / 6.0))


def cosine_learning_rate(step):
    index = step - FIRST_ACTIVE_STEP
    return 0.0001 + 0.5 * (0.001 - 0.0001) * (1.0 + math.cos(math.pi * index / (LAST_STEP - FIRST_ACTIVE_STEP)))


def training_diagnostics(supervised, consistency, total, weight, mask_fraction=None,
                         presence=None, discrepancy=None, updates=None):
    values = {
        "train_supervised_loss": supervised,
        "train_consistency_loss": consistency,
        "train_total_loss": total,
        "lambda": weight,
        "field_mask_fraction": mask_fraction,
        "present_domains_per_batch": sum(presence) / updates if presence is not None else None,
        "batches_present_by_domain": presence,
        **dict(zip(DOMAIN_PRESENCE, presence if presence is not None else (None,) * 3, strict=True)),
        **dict(zip(DOMAIN_DISCREPANCY, discrepancy if discrepancy is not None else (None,) * 3, strict=True)),
    }
    return dict(values, train_objective=dict(loss=total, **values))


@torch.no_grad()
def add_diagnostics(sums, terms, rows):
    supervised, consistency, total, keep, masks, counts, perturbed, target = terms
    sums[:3].add_(torch.stack((supervised, consistency, total)).to(sums.dtype), alpha=rows)
    sums[3].add_(keep.numel() - keep.sum())
    sums[4:7].add_(counts > 0)
    sums[7:10].add_(counts)
    discrepancy = (perturbed.sigmoid() - target).abs().sum(dim=1, dtype=sums.dtype)
    sums[10:13].add_((masks * discrepancy).sum(dim=1))


def finalize_diagnostics(values, rows, batches, tasks, weight):
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Nonfinite HA-PSC epoch objective or discrepancy")
    supervised, consistency, total, dropped = values[:4]
    presence = [int(value) for value in values[4:7]]
    discrepancy = [total_abs / (count * tasks) if count else None
                   for count, total_abs in zip(values[7:10], values[10:13], strict=True)]
    return training_diagnostics(supervised / rows, consistency / rows, total / rows, weight,
                                dropped / (rows * FIELDS), presence, discrepancy, batches)


def train_active_epoch(bundle, model, optimizer, shadow, config, seed, epoch, step,
                       device, order_fields, expected_order):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    if order_hash != expected_order:
        raise ValueError(f"Natural row order differs from WD at seed {seed}, epoch {epoch}")
    model.train()
    shadow.model.eval()
    weight = consistency_weight(epoch)
    sums = torch.zeros(13, device=device, dtype=torch.float64)
    start = time.perf_counter()
    seen = 0
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        optimizer.zero_grad(set_to_none=True)
        terms = active_objective(model, shadow.model, x, y, order_fields, weight,
                                 seed=seed, epoch=epoch, step=step)
        terms[2].backward()
        if config["arm"] == COS:
            lr = cosine_learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
        optimizer.step()
        shadow.update()
        add_diagnostics(sums, terms, len(rows))
        seen += len(rows)

    values = sums.cpu().tolist()
    train_seconds = time.perf_counter() - start
    if (batch != UPDATES_PER_EPOCH or step != epoch * UPDATES_PER_EPOCH or seen != TRAIN_ROWS
            or len(rows) != SHORT_BATCH or sum(values[7:10]) != seen):
        raise AssertionError(f"Unexpected exposure or update budget at epoch {epoch}")
    return dict(
        train_seconds=train_seconds, optimizer_steps=step, updates=batch, backward_calls=batch,
        ema_updates=batch, exposure_rows=seen, covered_rows=seen, row_order_hash=order_hash,
        natural_rows=seen, perturbed_rows=seen, teacher_rows=seen,
        natural_forwards=batch, perturbed_forwards=batch, teacher_forwards=batch,
        **finalize_diagnostics(values, seen, batch, model.task_num, weight),
    )


def train_clean_epoch(bundle, model, optimizer, shadow, config, seed, epoch, step, device):
    native = step2.train_epoch(bundle, model, optimizer, shadow, config, None, None, seed, epoch, step, device)
    loss = native["train_objective"]["loss"]
    return dict(
        native, natural_rows=native["exposure_rows"], natural_forwards=native["updates"],
        perturbed_rows=0, teacher_rows=0, perturbed_forwards=0, teacher_forwards=0,
        **training_diagnostics(loss, None, loss, 0.0),
    )


def load_epoch_reference(receipt_path, seed, authenticated_hash, epoch):
    document = json.loads(receipt_path.read_text())
    if baseline.digest(document) != authenticated_hash:
        raise ValueError(f"Historical receipt changed after verification: {receipt_path}")
    record = document["references"][provenance.WD][str(seed)]
    path = Path(record["directory"]) / f"epoch_{epoch:03d}.json"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record["files_sha256"][path.name]:
        raise ValueError(f"Historical epoch changed after verification: {path}")
    rows = json.loads(raw)["rows"]
    if tuple(row["readout"] for row in rows) != provenance.READOUTS:
        raise ValueError(f"Historical epoch has unexpected readouts: {path}")
    return path, digest, {row["readout"]: row for row in rows}


def epoch_parity(reference, init_hash, train, evaluated, expected_order):
    path, digest, expected = reference
    models = {}
    scalars = {}
    mismatches = []
    required = (*provenance.METRICS, *provenance.COUNTS)
    for name in provenance.READOUTS:
        actual = evaluated[name]
        ref = expected[name]
        models[name] = actual["model_hash"]
        scalars[name] = {key: actual[key] for key in required}
        common = dict(init_hash=init_hash, row_order_hash=train["row_order_hash"],
                      **{key: train[key] for key in CLEAN_COUNTERS})
        mismatches.extend(
            f"{name}.{key}" for key, value in (common | scalars[name] | {"model_hash": models[name]}).items()
            if value != ref[key]
        )
        if train["train_supervised_loss"] != ref["train_objective"]["loss"]:
            mismatches.append(f"{name}.train_loss")
    if train["row_order_hash"] != expected_order:
        mismatches.append("reference_manifest.row_order_hash")
    evidence = dict(passed=not mismatches, reference_path=str(path), reference_sha256=digest,
                    init_hash=init_hash, row_order_hash=train["row_order_hash"],
                    train_loss=train["train_supervised_loss"], model_hashes=models, validation_scalars=scalars)
    if mismatches:
        evidence["mismatches"] = mismatches
    return evidence


def resources(device):
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def write_csv(path, rows):
    baseline.write_csv(path, [
        dict(row, batches_present_by_domain=json.dumps(row["batches_present_by_domain"])) for row in rows
    ])


def run(args, config, device, stopped):
    started = time.perf_counter()
    sources = provenance.verify_local_sources()
    reference = provenance.verify_reference_receipt(args.reference_manifest, args.seed)
    parity_references = {
        epoch: load_epoch_reference(args.reference_manifest, args.seed, reference["reference_hash"], epoch)
        for epoch in PARITY_FIELDS
    }
    bundle = provenance.load_inputs(args.data_root)
    baseline.setup(args.seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    init_hash = baseline.state_digest(model.state_dict())
    if init_hash != reference["wd_init_hash"]:
        raise ValueError(f"Initial model differs from {provenance.WD} at seed {args.seed}")
    optimizer = baseline.make_optimizer(model, config)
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
    ))
    print(json.dumps(dict(arm=args.arm, seed=args.seed, device=str(device), init_hash=init_hash,
                          reference_hash=reference["reference_hash"])), flush=True)

    step = 0
    rows = []
    epochs = {}
    parity = {}
    order_fields = None
    clean_config = wd_configuration(args)
    csv_path = output / "validation_epochs.csv"
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        expected_order = reference["order_hashes"][epoch]
        if epoch <= CLEAN_EPOCHS:
            train = train_clean_epoch(bundle, model, optimizer, shadow, clean_config, args.seed, epoch, step, device)
            if epoch not in PARITY_FIELDS and train["row_order_hash"] != expected_order:
                raise ValueError(f"Clean row order differs from WD at seed {args.seed}, epoch {epoch}")
        else:
            if epoch == CLEAN_EPOCHS + 1:
                order_fields = field_order(model, device)
            train = train_active_epoch(bundle, model, optimizer, shadow, config, args.seed, epoch,
                                       step, device, order_fields, expected_order)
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
        proof = None
        if epoch in PARITY_FIELDS:
            proof = epoch_parity(parity_references[epoch], init_hash, train, evaluated, expected_order)
            parity[PARITY_FIELDS[epoch]] = proof
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        epochs[epoch] = dict(rows=epoch_rows, train=train, resources=memory,
                             **{field: proof if epoch == checked else None for checked, field in PARITY_FIELDS.items()})
        baseline.write_json(output / f"epoch_{epoch:03d}.json", epochs[epoch])
        write_csv(csv_path, rows)
        if proof is not None and not proof["passed"]:
            raise ValueError(f"Epoch {epoch} WD parity failed at seed {args.seed}: {', '.join(proof['mismatches'])}")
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
            or any(totals[key] != step for key in ("updates", "ema_updates", "backward_calls", "natural_forwards"))
            or any(totals[key] != config["expected_exposure_rows"] for key in ("exposure_rows", "natural_rows"))
            or any(totals[key] != config["expected_active_rows"] for key in ("perturbed_rows", "teacher_rows"))
            or any(totals[key] != config["expected_active_updates"] for key in ("perturbed_forwards", "teacher_forwards"))):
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
        training_seconds=totals["train_seconds"], wall_seconds=time.perf_counter() - started, **parity,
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
