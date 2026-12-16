"""Train one frozen Scheme 1 KuaiRand trajectory and retain Validation scalars."""
import argparse
import json
import os
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_step2_20261207 import worker as step2

from . import provenance
from .diagnostics import evaluate
from .models import gaussian_objective, install_semantic_gate, routed_objective

VERSION = Path(__file__).resolve().parent.name
GD0 = "S1_M3_GD0"
ON = "S1_M3_ANCHOR_ON"
EMA = "S1_M3_ANCHOR_EMA"
CTRL = "S1_M3_ROUTER_CTRL"
ARMS = (GD0, ON, EMA, CTRL)
READOUTS = ("online", "ema_fast")
TRAIN_ROWS = 2_006_132
SHORT_BATCH = 116
TRAIN_TOTAL = 100_306_600
TRAIN_D0 = 172_782


def configuration(args):
    native = step2.configuration(argparse.Namespace(
        **dict(vars(args), arm="S2_M3_WD", regularizer="none", dombal=False,
               lambda_tr=None, kappa=None, lambda_p=None),
    ))
    routed = args.arm != GD0
    auxiliary = .10 if args.arm in (ON, EMA) else 0.
    return dict(
        native, stage="1.1", arm=args.arm, dataset="kuairand", split="validation",
        kappa=.10 if args.arm == GD0 else 0., lambda_p=.50 if args.arm == GD0 else 0.,
        regularizer="gd0" if args.arm == GD0 else "none",
        anchor_source=("ema_fast" if args.arm == EMA else "online") if routed else None,
        lambda_d=auxiliary, lambda_t=auxiliary,
        router=dict(anchor_dims=[528, 64, 16], gate_dims=[320, 256, 6],
                    gate_count=6, prior=[1 / 12] * 4 + [1 / 3] * 2, fusion_scale=3) if routed else None,
        expected_exposure_rows=TRAIN_TOTAL, expected_short_batch=SHORT_BATCH,
        expected_d0_rows_per_epoch=TRAIN_D0 if args.arm == GD0 else 0,
    )


def base_parameter_hash(model):
    return baseline.state_digest({name: value for name, value in model.named_parameters()
                                  if not name.startswith("gate.")})


def train_epoch(bundle, model, optimizer, shadow, config, seed, epoch, step, device, expected_order):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    if order_hash != expected_order:
        raise ValueError(f"Natural raw row order differs from the references at seed {seed}, epoch {epoch}")
    model.train()
    sums = {}
    seen = enhanced = extra_forwards = empty_d0_batches = 0
    clean_sum = view_sum = 0.
    first_trace = None
    gd0 = config["arm"] == GD0
    start = time.perf_counter()
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x_array = bundle.train_x[rows]
        x = torch.as_tensor(x_array, device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        optimizer.zero_grad(set_to_none=True)
        d0_loss = None
        if gd0:
            d0_indices = np.flatnonzero(x_array[:, -1] == 0)
            terms, d0_loss, trace = gaussian_objective(
                model, x, y, bundle.train_row_ids[rows], d0_indices,
                seed=seed, epoch=epoch, step=step, kappa=config["kappa"],
                mix=config["lambda_p"], trace=first_trace is None,
            )
            if trace is not None:
                first_trace = dict(trace, batch=batch, global_step=step)
            empty_d0_batches += not len(d0_indices)
            if d0_loss is not None:
                enhanced += len(d0_indices)
                extra_forwards += 1
        else:
            terms = routed_objective(model, shadow.model, x, y, config)
        loss = terms["loss"]
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite or non-scalar training objective at step {step}")
        loss.backward()
        optimizer.step()
        shadow.update()
        values = [value.detach() for value in terms.values()]
        if d0_loss is not None:
            values.extend(d0_loss)
        values = torch.stack(values).cpu().tolist()
        for name, value in zip(terms, values[:len(terms)], strict=True):
            sums[name] = sums.get(name, 0.) + len(rows) * value
        if d0_loss is not None:
            clean_sum += values[-2]
            view_sum += values[-1]
        seen += len(rows)

    torch.cuda.synchronize(device)
    expected_updates = config["expected_updates"] // config["epochs"]
    if (batch != expected_updates or seen != TRAIN_ROWS or len(rows) != SHORT_BATCH
            or enhanced != config["expected_d0_rows_per_epoch"]
            or gd0 and (extra_forwards + empty_d0_batches != batch or first_trace is None)):
        raise AssertionError(f"Unexpected exposure, update or augmentation budget at epoch {epoch}")
    gd0_stats = None
    if gd0:
        gd0_stats = dict(clean_bce_sum=clean_sum, view_bce_sum=view_sum,
                         clean_bce_mean=clean_sum / (2 * enhanced), view_bce_mean=view_sum / (2 * enhanced),
                         view_to_clean_bce_ratio=view_sum / clean_sum if clean_sum else None,
                         enhanced_rows=enhanced, empty_d0_batches=empty_d0_batches, first_view=first_trace)
    return dict(train_seconds=time.perf_counter() - start, optimizer_steps=step, updates=batch,
                backward_calls=batch, ema_updates=batch, exposure_rows=seen, enhanced_rows=enhanced,
                natural_forwards=batch, enhanced_forwards=extra_forwards,
                batch_size=config["batch_size"], last_batch_size=len(rows), lr=optimizer.param_groups[0]["lr"],
                train_objective={name: value / seen for name, value in sums.items()},
                row_order_hash=order_hash, gd0=gd0_stats)


def resources(device):
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def write_csv(path, rows):
    records = [
        dict(row, routing=json.dumps(row["routing"], allow_nan=False, sort_keys=True),
             gd0=json.dumps(row["gd0"], allow_nan=False, sort_keys=True))
        for row in rows
    ]
    baseline.write_csv(path, records)


def run(args, config, device, stopped):
    started = time.perf_counter()
    sources = provenance.verify_local_sources()
    reference = provenance.verify_reference_receipt(args.reference_manifest, args.seed)
    bundle = provenance.load_inputs(args.data_root)
    baseline.setup(args.seed, baseline.A1, device)
    model = baseline.build_model(bundle, baseline.A1).to(device)
    base_init_hash = baseline.state_digest(model.state_dict())
    if base_init_hash != reference["wd_init_hash"]:
        raise ValueError(f"Native initial model differs from S2_M3_WD at seed {args.seed}")
    base_same_name_hash = base_parameter_hash(model)
    if args.arm != GD0:
        install_semantic_gate(model)
        model.gate.to(device)
        if base_parameter_hash(model) != base_same_name_hash:
            raise ValueError("Semantic gate construction changed a non-replaced parameter")
    init_hash = baseline.state_digest(model.state_dict())
    optimizer = baseline.make_optimizer(model, config)
    shadow = baseline.Shadow(model, config["rho"])
    readouts = dict(zip(READOUTS, (model, shadow.model), strict=True))
    identity = dict(arm=args.arm, seed=args.seed, dataset="kuairand", split="validation",
                    data_hash=baseline.LOCK["data"]["data_hash"], source_hash=baseline.digest(sources),
                    config_hash=baseline.digest(config), init_hash=init_hash, base_init_hash=base_init_hash,
                    base_same_name_hash=base_same_name_hash, test_access_count=0,
                    reference_hash=reference["reference_hash"], version=VERSION)
    identity["trajectory_id"] = baseline.digest(identity)
    props = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=props.name, device_uuid=str(props.uuid),
                   pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=torch.__version__)
    output = args.output
    baseline.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=sources, data_root=str(args.data_root),
        inputs=baseline.LOCK["data"], attempt=str(output.resolve()), attempt_started=time.time(),
        reference_manifest=str(args.reference_manifest), readouts=list(readouts),
        parameter_count=sum(p.numel() for p in model.parameters()),
    ))
    print(json.dumps(dict(arm=args.arm, seed=args.seed, device=str(device), init_hash=init_hash,
                          reference_hash=reference["reference_hash"])), flush=True)

    rows, epochs, previous = [], {}, dict.fromkeys(READOUTS)
    step = 0
    csv_path = output / "validation_epochs.csv"
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        train = train_epoch(bundle, model, optimizer, shadow, config, args.seed, epoch, step,
                            device, reference["order_hashes"][epoch])
        step = train["optimizer_steps"]
        eval_start = time.perf_counter()
        evaluated = {}
        for name, estimator in readouts.items():
            values, routing, previous[name] = evaluate(
                estimator, shadow.model, bundle, config, device, previous[name],
            )
            evaluated[name] = dict(values, routing=routing,
                                   model_hash=baseline.state_digest(estimator.state_dict()))
        memory = resources(device)
        train.update(validation_seconds=time.perf_counter() - eval_start,
                     wall_seconds=time.perf_counter() - epoch_start, **memory)
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        epochs[epoch] = dict(rows=epoch_rows, train=train, resources=memory)
        baseline.write_json(output / f"epoch_{epoch:03d}.json", epochs[epoch])
        write_csv(csv_path, rows)
        print(json.dumps(dict(arm=args.arm, seed=args.seed, epoch=epoch, optimizer_steps=step,
                              **{k: train[k] for k in ("train_seconds", "validation_seconds",
                                                       "peak_cuda_reserved_bytes")})), flush=True)
    if stopped():
        return False

    online = [row for row in rows if row["readout"] == "online"]
    totals = {name: sum(row[name] for row in online) for name in
              ("train_seconds", "validation_seconds", "exposure_rows", "enhanced_rows",
               "updates", "ema_updates", "backward_calls", "natural_forwards", "enhanced_forwards")}
    if (len(online) != config["epochs"] or len(rows) != 2 * len(online)
            or totals["exposure_rows"] != config["expected_exposure_rows"]
            or totals["enhanced_rows"] != config["epochs"] * config["expected_d0_rows_per_epoch"]
            or step != config["expected_updates"]
            or any(totals[name] != step for name in ("updates", "ema_updates", "backward_calls", "natural_forwards"))):
        raise AssertionError("Unexpected final epoch, optimizer, EMA or exposure budget")
    best = baseline.best_by_readout(rows)
    for row in rows:
        row["training_seconds"] = totals["train_seconds"]
        row["best_epoch"] = best[row["readout"]]["epoch"]
        row["selected"] = int(row["epoch"] == row["best_epoch"])
    for epoch, payload in epochs.items():
        baseline.write_json(output / f"epoch_{epoch:03d}.json", payload)
    write_csv(csv_path, rows)
    baseline.write_json(output / "_SUCCESS.json", dict(
        **identity, **totals, **runtime, **resources(device), complete=True, optimizer_steps=step,
        epochs=len(online), row_count=len(rows), readouts=list(readouts), csv_sha256=baseline.sha_file(csv_path),
        training_seconds=totals["train_seconds"], wall_seconds=time.perf_counter() - started,
        selected={name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
                  for name, row in best.items()},
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", choices=(step2.M3,), required=True)
    parser.add_argument("--seed", type=int, choices=baseline.SEEDS, required=True)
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
