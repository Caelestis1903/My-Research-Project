"""Train one pinned AdamW KuaiRand trajectory and retain Validation receipts."""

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

from .models import FIELDS, FIELD_DROP_RATE, active_objective, field_order, supervised_view

VERSION = provenance.VERSION
EMA, HAPSC = provenance.ARMS
TRAIN_ROWS = 2_006_132
UPDATES_PER_EPOCH = 1960
SHORT_BATCH = 116
CLEAN_EPOCHS = 2
FIRST_ACTIVE_STEP = CLEAN_EPOCHS * UPDATES_PER_EPOCH + 1
LAST_STEP = len(provenance.EPOCHS) * UPDATES_PER_EPOCH
PARAMETER_COUNT = 1_614_254
NORM_FIELDS = ("shared_weight_abs_mean", *(f"slot_weight_d{d}_abs_mean" for d in range(3)),
               "embedding_abs_mean")
DOMAIN_PRESENCE = tuple(f"batches_present_d{d}" for d in range(3))
DOMAIN_DISCREPANCY = tuple(f"mean_abs_pred_diff_d{d}" for d in range(3))
FORWARD_COUNTS = ("natural_rows", "perturbed_rows", "teacher_rows",
                  "natural_forwards", "perturbed_forwards", "teacher_forwards")
TOTAL_FIELDS = ("train_seconds", "validation_seconds", "exposure_rows", "updates",
                "backward_calls", "ema_updates", *FORWARD_COUNTS)


def configuration(args):
    if args.arm not in provenance.ARMS or args.model != provenance.MODEL:
        raise ValueError("Expected an R3 AdamW arm and the frozen fixed1 model")
    if not args.data_root.is_absolute() or args.data_root.resolve() != provenance.INPUT_ROOT.resolve():
        raise ValueError(f"Expected frozen data root {provenance.INPUT_ROOT}")
    protocol = dict(provenance.PROTOCOL, weight_decay=0.01)
    for key in ("batch_size", "eval_batch_size", "epochs", "lr", "dropout", "weight_decay", "rho"):
        if getattr(args, key) != protocol[key]:
            raise ValueError(f"{args.arm} requires {key}={protocol[key]}")
    source = baseline.GA / "vendor_ga31" / "resolved_protocol.json"
    architecture = dict(json.loads(source.read_text())["model"], hidden_relu_dropout=args.dropout)
    clean_epochs = CLEAN_EPOCHS if args.arm == HAPSC else protocol["epochs"]
    active_epochs = protocol["epochs"] - clean_epochs
    return dict(
        **protocol, arm=args.arm, model=args.model, base_arm=baseline.A1, architecture=architecture,
        dataset="kuairand", split="validation", optimizer="AdamW", weight_decay_ndim_lt_2=0.0,
        clean_epochs=clean_epochs, supervised_kernel="bce_with_logits",
        consistency_kernel="bce_with_logits", consistency_reduction="natural",
        field_drop_rate=FIELD_DROP_RATE, field_count=FIELDS,
        lambda_schedule="0.75 * min(1.0, max(0.0, (epoch - 2) / 6.0))" if active_epochs else "0.0",
        learning_rate_schedule="constant", expected_exposure_rows=protocol["epochs"] * TRAIN_ROWS,
        expected_short_batch=SHORT_BATCH, expected_active_updates=active_epochs * UPDATES_PER_EPOCH,
        expected_active_rows=active_epochs * TRAIN_ROWS,
    )


def consistency_weight(arm, epoch):
    return 0.75 * min(1.0, max(0.0, (epoch - CLEAN_EPOCHS) / 6.0)) if arm == HAPSC else 0.0


def make_optimizer(model, config):
    decay, no_decay = [], []
    for param in model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]},
         {"params": no_decay, "weight_decay": config["weight_decay_ndim_lt_2"]}],
        lr=config["lr"], betas=tuple(config["betas"]), eps=config["eps"], **config["adam_backend"],
    )
    if sum(param.numel() for group in optimizer.param_groups for param in group["params"]) != PARAMETER_COUNT:
        raise ValueError("Unexpected fixed1 AdamW parameter count")
    return optimizer


def optimizer_groups(optimizer):
    return [dict(weight_decay=group["weight_decay"], tensor_count=len(group["params"]),
                 parameter_count=sum(param.numel() for param in group["params"]))
            for group in optimizer.param_groups]


@torch.no_grad()
def parameter_norms(model):
    table_weights = {id(table.weight): table.weight for table in model.embedding.embed_dict.values()}.values()
    absolute_sum = torch.stack([weight.abs().sum() for weight in table_weights]).sum()
    embedding = absolute_sum / sum(weight.numel() for weight in table_weights)
    values = torch.stack([model.shared_weight.abs().mean(),
                          *(slot.abs().mean() for slot in model.slot_weight), embedding]).tolist()
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Nonfinite online parameter norm")
    return dict(zip(NORM_FIELDS, values, strict=True))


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


def train_batch(model, optimizer, shadow, x, y, order_fields, weight, *, seed, epoch, step):
    optimizer.zero_grad(set_to_none=True)
    if weight:
        terms = active_objective(model, shadow.model, x, y, order_fields, weight,
                                 seed=seed, epoch=epoch, step=step)
        loss = terms[2]
    else:
        loss, _, _ = supervised_view(model, x.T, y)
        terms = None
    loss.backward()
    optimizer.step()
    shadow.update()
    return loss.detach(), terms


def train_epoch(bundle, model, optimizer, shadow, config, seed, epoch, step, device, expected_order):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    if order_hash != expected_order:
        raise ValueError(f"Natural row order differs from WD at seed {seed}, epoch {epoch}")
    model.train()
    weight = consistency_weight(config["arm"], epoch)
    order_fields = None
    if weight:
        shadow.model.eval()
        order_fields = field_order(model, device)
    sums = torch.zeros(13 if weight else 1, device=device, dtype=torch.float64)
    start = time.perf_counter()
    seen = 0
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        loss, terms = train_batch(model, optimizer, shadow, x, y, order_fields, weight,
                                  seed=seed, epoch=epoch, step=step)
        if weight:
            add_diagnostics(sums, terms, len(rows))
        else:
            sums[0].add_(loss.to(sums.dtype), alpha=len(rows))
        seen += len(rows)

    values = sums.cpu().tolist()
    train_seconds = time.perf_counter() - start
    if (batch != UPDATES_PER_EPOCH or step != epoch * UPDATES_PER_EPOCH or seen != TRAIN_ROWS
            or len(rows) != SHORT_BATCH or (weight and sum(values[7:10]) != seen)):
        raise AssertionError(f"Unexpected exposure or update budget at epoch {epoch}")
    if weight:
        diagnostic = finalize_diagnostics(values, seen, batch, model.task_num, weight)
    else:
        if not math.isfinite(values[0]):
            raise FloatingPointError("Nonfinite clean epoch objective")
        loss = values[0] / seen
        diagnostic = training_diagnostics(loss, None, loss, weight)
    active_rows, active_forwards = (seen, batch) if weight else (0, 0)
    return dict(
        train_seconds=train_seconds, optimizer_steps=step, updates=batch, backward_calls=batch,
        ema_updates=batch, exposure_rows=seen, covered_rows=active_rows, row_order_hash=order_hash,
        natural_rows=seen, perturbed_rows=active_rows, teacher_rows=active_rows,
        natural_forwards=batch, perturbed_forwards=active_forwards, teacher_forwards=active_forwards,
        **diagnostic,
    )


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
        train.update(parameter_norms(model))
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
