"""Run a frozen Stage 2.1 KuaiRand trajectory and retain numerical receipts."""
import argparse
import json
import math
import os
import random
import resource
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import config as registered
from . import source
from .readouts import Shadow, ValidationReadouts

baseline = source.baseline


def rng_hash(device):
    return baseline.state_digest((random.getstate(), np.random.get_state(), torch.get_rng_state(),
                                  torch.cuda.get_rng_state(device) if device.type == "cuda" else None))


def optimizer_flags(optimizer):
    return [{key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups]


def optimizer_steps(optimizer):
    return Counter(int(state["step"].item()) for state in optimizer.state.values())


def cuda_memory(device):
    return dict(cuda_allocated_bytes=torch.cuda.memory_allocated(device),
                cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def batch_tensors(bundle, rows, device):
    return (torch.as_tensor(bundle.train_x[rows], device=device),
            torch.as_tensor(bundle.train_y[rows], device=device))


def e1_batches(bundle, order, device):
    batches, receipts = [], []
    for i in range(2):
        rows = order[i*registered.BATCH_SIZE:(i+1)*registered.BATCH_SIZE]
        batches.append(batch_tensors(bundle, rows, device))
        domain = bundle.train_x[rows, -1]
        receipts.append(dict(rows=len(rows), row_digest=baseline.bytes_sha(bundle.train_row_ids[rows]),
                             index_digest=baseline.bytes_sha(rows),
                             domain_counts=[int((domain == d).sum()) for d in range(3)]))
    return tuple(batches), receipts


def train_epoch(bundle, model, optimizer, shadows, config, seed, epoch, device, stopped, progress):
    start_step = (epoch - 1) * registered.UPDATES
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    batch_size = config["batch_size"]
    model.train()
    sums = {}
    exposure = 0
    batch = 0
    step = start_step
    start = time.perf_counter()
    events = None
    if device.type == "cuda":
        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        events[0].record()
    for offset in range(0, len(order), batch_size):
        if stopped():
            break
        rows = order[offset:offset+batch_size]
        progress.update(phase="training", epoch=epoch, attempted_batch=batch + 1, batch_rows=len(rows),
                        global_step=step, row_order_hash=order_hash, exposure_rows=exposure)
        x, y = batch_tensors(bundle, rows, device)
        step += 1
        if config["model"] == registered.HG:
            terms, _ = baseline.update(model, optimizer, shadows, x, y, baseline.HG, config, seed, step)
        else:
            terms = source.exp086.update(model, optimizer, shadows["fast"], x, y, config,
                                         None, None, seed, step)
            shadows["slow"].update()
        exposure += len(rows)
        batch += 1
        progress.update(phase="training", epoch=epoch, batch=batch, batch_rows=len(rows), global_step=step,
                        row_order_hash=order_hash, exposure_rows=exposure)
        values = torch.stack([value.detach() for value in terms.values()]).cpu().tolist()
        for name, value in zip(terms, values, strict=True):
            sums[name] = sums.get(name, 0.) + value * len(rows)
    if device.type == "cuda":
        events[1].record()
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if batch != registered.UPDATES:
        if stopped():
            return None, order
        raise ValueError(f"Unexpected optimizer update count in epoch {epoch}: {batch}")
    counts = optimizer_steps(optimizer)
    if (exposure != registered.TRAIN_ROWS or len(rows) != registered.TAIL_BATCH
            or any(shadow.updates != step for shadow in shadows.values()) or max(counts, default=0) != step):
        raise ValueError(f"Native tail batch, Adam, or EMA budget differs in epoch {epoch}")
    return dict(train_seconds=elapsed,
                train_cuda_seconds=events[0].elapsed_time(events[1]) / 1000 if events else None,
                updates=batch, optimizer_steps=step, forward_calls=batch,
                backward_calls=batch, ema_updates=batch, ema_fast_steps=shadows["fast"].updates,
                ema_slow_steps=shadows["slow"].updates, exposure_rows=exposure, tail_batch=len(rows),
                covered_rows=0, train_objective={name: value / exposure for name, value in sums.items()},
                row_order_hash=order_hash, adam_param_step_counts=dict(counts), rng_hash=rng_hash(device)), order


def replay_epoch(history, epoch, train, readings, runtime):
    if history is None:
        return {"status": "HG_WD_MATCHED_PROTOCOL"}
    comparisons = {}
    runtime_differences = source.runtime_differences(runtime, history.manifest)
    for name in ("online", "ema_fast"):
        row = readings[name]
        expected = history.epochs[epoch][name]
        for key in ("row_order_hash", "optimizer_steps", "updates", "ema_updates", "exposure_rows"):
            if train[key] != expected[key]:
                raise ValueError(f"Historical order or update budget differs at E{epoch}/{name}: {key}")
        metrics = source.metric_keys(expected)
        diff = {key: row[key] - expected[key] for key in metrics}
        if any(not math.isfinite(value) or abs(value) > 1e-6 for value in diff.values()):
            raise ValueError(f"Historical Validation metric tolerance exceeded at E{epoch}/{name}: {diff}")
        hashes_match = row["model_hash"] == expected["model_hash"]
        if not hashes_match and not runtime_differences:
            raise ValueError(f"Historical model hash differs on matching runtime at E{epoch}/{name}")
        for key, value in expected["train_objective"].items():
            if not math.isclose(train["train_objective"][key], value, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Historical training objective differs at E{epoch}/{name}: {key}")
        comparisons[name] = dict(status="EXACT_REPLAY" if hashes_match else "NUMERIC_REPLAY",
                                 historical_model_hash=expected["model_hash"], metric_differences=diff)
    return {"status": ("NUMERIC_REPLAY" if any(
        item["status"] == "NUMERIC_REPLAY" for item in comparisons.values()) else "EXACT_REPLAY"),
        "runtime_differences": runtime_differences, "readouts": comparisons}


def audit(bundle, model, optimizer, shadows, config, identity, device, train, epoch, fixed, output, stopped):
    from .diagnostics import audit_anchor

    train_batches, batch_receipts = fixed
    anchor_dir = output / "diagnostics" / f"e{epoch}"
    anchor_dir.mkdir(parents=True, exist_ok=False)

    def emit(filename, payload):
        baseline.write_json(anchor_dir / filename, payload)

    def evaluate_validation(estimator):
        return baseline.evaluate(estimator, bundle, baseline.A1, config, device)

    feature_names = tuple(bundle.features.columns)
    context = dict(**identity, epoch=epoch, global_step=train["optimizer_steps"],
                   row_digest=batch_receipts[0]["row_digest"], row_digest_b2=batch_receipts[1]["row_digest"],
                   output=anchor_dir, feature_names=feature_names, fixed_batches=batch_receipts,
                   source_identity={key: identity[key] for key in
                                    ("source_hash", "data_hash", "config_hash", "init_hash", "trajectory_id")},
                   optimizer_flags=optimizer_flags(optimizer), row_order_hash=train["row_order_hash"],
                   model_hash=baseline.state_digest(model.state_dict()), rng_hash=train["rng_hash"],
                   scope={field: member for field, member in model.field_slices.items()
                          if member in model.perturb_slices})
    result = audit_anchor(model, optimizer, shadows, train_batches, evaluate_validation, context, emit, stopped)
    status = result["status"] if isinstance(result, dict) else result
    if status not in ("COMPLETE", "S1_UNRESOLVED", "DEGENERATE", "STOPPED"):
        raise ValueError(f"Unexpected diagnostic status at E{epoch}: {status}")
    return status


def write_curves(output, rows):
    best = baseline.best_by_readout(rows)
    train_seconds = sum(row["train_seconds"] for row in rows if row["readout"] == "online")
    path = output / "validation_epochs.csv"
    baseline.write_csv(path, [
        dict(row, training_seconds=train_seconds, best_epoch=best[row["readout"]]["epoch"],
             selected=int(row["epoch"] == best[row["readout"]]["epoch"])) for row in rows
    ])
    return path, best


def run(args, config, device, stopped, progress):
    began = time.perf_counter()
    began_cpu = time.process_time()
    bundle, provenance = source.preflight(
        args.data_root, expected_run_closure=os.environ.get("SCHEME2_RUN_CLOSURE_SHA256")
    )
    base_arm = baseline.HG if config["model"] == registered.HG else baseline.A1
    history = source.historical_run(args.arm, args.seed) if args.arm in source.HISTORIES else None
    source_history = history or source.historical_run(registered.HG_WD0, args.seed)
    config.update(base_arm=base_arm, domains=(), regularizer="none", dombal=False)
    config["historical_config_hash"] = source_history.manifest["config_hash"]
    config["architecture"] = (source_history.manifest["hypergate"] if base_arm == baseline.HG
                              else source_history.manifest["config"]["architecture"])
    baseline.setup(args.seed, base_arm, device)
    model = baseline.build_model(bundle, base_arm).to(device)
    init_hash = baseline.state_digest(model.state_dict())
    if init_hash != source_history.manifest["init_hash"]:
        raise ValueError(f"Initialization differs from frozen history for {args.arm}/s{args.seed}")

    optimizer = baseline.make_optimizer(model, config)
    shadows = {"fast": Shadow(model, config["rho_fast"]), "slow": Shadow(model, config["rho_slow"])}
    evaluator = ValidationReadouts(model, shadows, config, device, base_arm == baseline.HG)
    identity = dict(arm=args.arm, seed=args.seed, dataset="kuairand", split="validation",
                    data_hash=baseline.LOCK["data"]["data_hash"], source_hash=provenance["source_hash"],
                    run_closure_sha256=provenance["run_closure_sha256"],
                    config_hash=baseline.digest(config), init_hash=init_hash, test_access_count=0)
    identity["trajectory_id"] = baseline.digest(identity)
    properties = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=properties.name, device_uuid=str(properties.uuid),
                   pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=str(torch.__version__))
    output = args.output
    baseline.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, provenance=provenance, optimizer_flags=optimizer_flags(optimizer),
        reference_source_hash=source_history.manifest["source_hash"],
        reference_manifest=str(source_history.path / "run_manifest.json"),
        old_ema_equiv_rho=registered.RHO_EQUIV, data_root=str(args.data_root), inputs=baseline.LOCK["data"],
        input_support=bundle.summaries, initial_rng_hash=rng_hash(device), readouts=list(evaluator.names),
        attempt=str(output), attempt_started=time.time(),
    ))
    rows = []
    fixed = None
    diagnostic_status = {}
    with torch.autocast(device_type="cuda", enabled=False):
        for epoch in range(1, config["epochs"] + 1):
            if stopped():
                return False
            epoch_start = time.perf_counter()
            epoch_cpu = time.process_time()
            train, order = train_epoch(bundle, model, optimizer, shadows, config, args.seed, epoch,
                                       device, stopped, progress)
            if train is None or stopped():
                return False
            expected = source_history.epochs[epoch]["online"]["row_order_hash"]
            if train["row_order_hash"] != expected:
                raise ValueError(f"Historical natural order differs at E{epoch}")
            if args.arm == registered.M3_ARM and epoch == 1:
                fixed = e1_batches(bundle, order, device)
            diagnostic_seconds = 0.
            if args.arm == registered.M3_ARM and epoch in registered.ANCHORS:
                progress.update(phase="diagnostics", anchor=f"e{epoch}")
                audit_start = time.perf_counter()
                status = audit(bundle, model, optimizer, shadows, config, identity, device, train,
                               epoch, fixed, output, stopped)
                diagnostic_seconds = time.perf_counter() - audit_start
                diagnostic_status[str(epoch)] = status
                if status == "STOPPED" or stopped():
                    return False

            progress.update(phase="validation")
            start = time.perf_counter()
            readings, evaluation_audit = evaluator.evaluate(bundle)
            elapsed = time.perf_counter() - start
            if rng_hash(device) != train["rng_hash"]:
                raise ValueError(f"Validation or diagnostics changed training RNG at E{epoch}")
            replay = replay_epoch(history, epoch, train, readings, runtime)
            epoch_rows = [
                dict(**identity, epoch=epoch, readout=name, **{k: v for k, v in train.items()
                     if k != "adam_param_step_counts"}, validation_seconds=elapsed,
                     diagnostic_seconds=diagnostic_seconds, wall_seconds=time.perf_counter() - epoch_start,
                     cpu_seconds=time.process_time() - epoch_cpu,
                     replay_status=replay["status"], **values)
                for name, values in readings.items()
            ]
            rows.extend(epoch_rows)
            baseline.write_json(output / f"epoch_{epoch:03d}.json", dict(
                rows=epoch_rows, replay=replay, validation_audit=evaluation_audit,
                diagnostic_status=diagnostic_status.get(str(epoch)), memory=cuda_memory(device),
                adam_param_step_counts=train["adam_param_step_counts"],
                fixed_e1_batches=fixed[1] if epoch == 1 and fixed is not None else None))
            csv_path, best = write_curves(output, rows)
            progress.update(phase="epoch_complete", validated_epochs=epoch)
            print(f"{args.arm} s{args.seed} E{epoch:02d} step={train['optimizer_steps']} "
                  f"train={train['train_seconds']:.2f}s validation={elapsed:.2f}s", flush=True)

    online = [row for row in rows if row["readout"] == "online"]
    step = online[-1]["optimizer_steps"]
    exposures = sum(row["exposure_rows"] for row in online)
    if (step != config["expected_updates"] or exposures != config["epochs"] * registered.TRAIN_ROWS
            or (args.arm == registered.M3_ARM and set(map(int, diagnostic_status)) != set(registered.ANCHORS))):
        raise ValueError("Incomplete Stage 2.1 update, exposure or diagnostic budget")
    if history and any(best[name]["epoch"] != history.success["selected"][name]["epoch"]
                       for name in ("online", "ema_fast")):
        raise ValueError("Independent Online/Fast historical peak epoch differs")
    cost = {key: sum(row[key] for row in online) for key in
            ("train_seconds", "train_cuda_seconds", "validation_seconds", "diagnostic_seconds",
             "forward_calls", "backward_calls")}
    baseline.write_json(output / "_SUCCESS.json", dict(
        **identity, **runtime, **cost, **cuda_memory(device), complete=True, epochs=len(online),
        row_count=len(rows), csv_sha256=baseline.sha_file(csv_path), training_seconds=cost["train_seconds"],
        wall_seconds=time.perf_counter()-began, cpu_seconds=time.process_time()-began_cpu,
        exposure_rows=exposures, optimizer_steps=step,
        diagnostics=diagnostic_status, readouts=list(evaluator.names),
        readout_seconds={name: sum(row["readout_seconds"] for row in rows if row["readout"] == name)
                         for name in evaluator.names},
        selected={name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
                  for name, row in best.items()},
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=registered.ARMS, required=True)
    parser.add_argument("--model", choices=(registered.M3, registered.HG), required=True)
    parser.add_argument("--seed", choices=registered.SEEDS, type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for key in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{key}", type=int, required=True)
    for key in ("lr", "weight-decay", "dropout", "rho-fast", "rho-slow", "alpha"):
        parser.add_argument(f"--{key}", type=float, required=True)
    args = parser.parse_args()
    try:
        config = registered.configuration(args)
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if not args.output.is_absolute():
        parser.error("--output must be an absolute attempt directory")
    if device.type != "cuda" or device.index is None or device.index >= torch.cuda.device_count():
        parser.error("--device requires an explicit available CUDA device such as cuda:0")

    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "STARTED.json").open("x") as stream:
        json.dump(dict(arm=args.arm, seed=args.seed, device=args.device, pid=os.getpid(),
                       started=time.time(), test_access_count=0), stream)
        stream.write("\n")
    progress = dict(phase="preflight", epoch=0, global_step=0, validated_epochs=0)
    try:
        completed = run(args, config, device, lambda: stop_signal is not None, progress)
    except Exception as error:
        baseline.write_json(args.output / "ERROR.json", dict(
            **progress, type=type(error).__name__, message=str(error), device=args.device, test_access_count=0,
            **cuda_memory(device)))
        raise
    if not completed:
        baseline.write_json(args.output / "STOP.json", dict(
            **progress, signal=stop_signal, device=args.device, test_access_count=0,
            **cuda_memory(device),
            resume="Recreate the complete trajectory from the seed in a fresh attempt directory."))
        return 128 + stop_signal if stop_signal is not None else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
