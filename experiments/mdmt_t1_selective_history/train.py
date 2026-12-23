"""Train a single registered T1 attempt; replay a frozen prefix in RAM."""
from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import provenance as p, selection
from experiments.va_hat_20261220 import models, worker as native
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_havat_r5_20261215 import worker as r5_worker


class ProcessMemory:
    """Sample full process GPU residency independently of the CUDA allocator.

    Requires an active broker lease before nvidia-smi can inspect the device.
    A synchronous initial/epoch/final sample supplements one-second sampling.
    """
    def __init__(self, interval=1.):
        self.interval = interval
        self.lease = p.require_lease()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.peak = 0.
        self.samples = 0
        self.process_samples = 0
        self.errors = 0
        self.latest = 0.
        self.thread = None

    def sample(self):
        with self.lock:
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                     "--format=csv,noheader,nounits"], text=True, timeout=10,
                    stderr=subprocess.DEVNULL)
                values = []
                for line in output.splitlines():
                    fields = [part.strip() for part in line.split(",")]
                    if len(fields) == 3 and fields[0] == str(os.getpid()) and fields[1] == self.lease["gpu_uuid"]:
                        values.append(float(fields[2]))
                self.latest = sum(values)
                self.peak = max(self.peak, self.latest)
                self.samples += 1
                self.process_samples += int(bool(values))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.errors += 1

    def _sample_loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.thread.start()
        return self

    def record(self, *, sample=True):
        if sample:
            self.sample()
        with self.lock:
            return dict(process_gpu_mib=self.latest, peak_process_gpu_mib=self.peak,
                        process_gpu_samples=self.samples, process_gpu_resident_samples=self.process_samples,
                        process_gpu_sample_errors=self.errors, sample_interval_seconds=self.interval)

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join()
        self.sample()


def cuda_device(profile=None):
    lease = p.require_lease(profile)
    p.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
              "Broker-assigned CUDA device unavailable")
    device = torch.device("cuda", 0)
    uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    p.require(uuid == lease["gpu_uuid"], "Actual CUDA device UUID differs from lease")
    return device


def resources(device, monitor):
    p.require_lease()
    torch.cuda.synchronize(device)
    return native.resources(device) | monitor.record()


def _gradient_guard(optimizer, _args, _kwargs):
    # Called by the native Adam pre-step hook, including the R5 clean path.
    # The infinity norms cover every populated gradient and propagate NaNs.
    gradients = [parameter.grad for group in optimizer.param_groups for parameter in group["params"]
                 if parameter.grad is not None]
    p.require(bool(gradients), "No gradients before Adam")
    finite = torch.isfinite(torch.stack(torch._foreach_norm(gradients, float("inf")))).all()
    p.require(bool(finite), "Nonfinite parameter gradient before Adam")


def training_epoch(cfg, epoch, step, bundle, model, optimizer, shadows, device, generator, engine, on_allocated=None):
    """Native clean routing, registered active objective and the exact update order."""
    p.require_lease()
    native_key = p.native_key(cfg)
    dataset = cfg["dataset"]
    expected_order = p.reference_epoch(cfg, epoch)["row_order_hash"]
    weight = models.consistency_weight(cfg, epoch)
    engine.begin_epoch(epoch)
    if dataset == p.va.KUAI and epoch <= 3:
        original_update = shadows.update
        if on_allocated is not None:
            def notify_after_update():
                original_update()
                on_allocated()
                shadows.update = original_update
            shadows.update = notify_after_update
        try:
            train = r5_worker.train_clean_fixed1(bundle, model, optimizer, shadows, cfg,
                                                cfg["seed"], epoch, step, device, expected_order)
        finally:
            shadows.update = original_update
        train.update(train_supervised_loss=train["train_sup_loss"], train_consistency_loss=None,
                     probe_target=None, consistency_target=None, dose=[],
                     **native.count_forwards(cfg, train["updates"], train["exposure_rows"], False))
        train["diagnostics"] = engine.end_epoch()
        p.assert_order(cfg, epoch, train["row_order_hash"])
        return train
    order = p.va.epoch_order(native_key, epoch, bundle, generator)
    order_hash = p.va.r7.ordered_row_hash(dataset, order, bundle)
    p.assert_order(cfg, epoch, order_hash)
    model.train()
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    dose = native.DoseAccumulator(device, True) if weight else None
    seen = 0
    started = time.perf_counter()
    for batch, offset in enumerate(range(0, len(order), cfg["batch_size"]), 1):
        window = order[offset:offset + cfg["batch_size"]]
        x_values = bundle.train_x[window]
        x = torch.as_tensor(x_values, device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = models.membership(x[:, -1])
        step += 1
        optimizer.zero_grad(set_to_none=True)
        if weight:
            row_ids = np.ascontiguousarray(bundle.train_row_ids[window])
            terms = engine.loss_terms(model, shadows.teacher.model, x, y, masks, epoch, step, row_ids,
                                      order_hash, domain_ids=np.ascontiguousarray(x_values[:, -1]))
        else:
            terms = models.loss_terms(model, shadows.teacher.model, cfg, x, y, masks, epoch, step)
        p.require(bool(torch.isfinite(terms.total)), f"Nonfinite training loss at step {step}")
        terms.total.backward()
        optimizer.step()
        shadows.update()
        if weight:
            engine.commit()
        if batch == 1 and on_allocated is not None:
            on_allocated()
        with torch.no_grad():
            count = len(window)
            sums[0].add_(terms.supervised.detach(), alpha=count)
            sums[2].add_(terms.total.detach(), alpha=count)
            sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
            if dose is not None:
                sums[1].add_(terms.consistency.detach(), alpha=count)
                dose.add(terms.dose, masks, terms.difference)
        seen += count
    values = sums.cpu().tolist()
    dose_rows = dose.records() if dose is not None else []
    p.require(seen == cfg["train_rows"] and len(window) == cfg["tail_rows"]
              and batch == cfg["steps_per_epoch"] and step == epoch * batch
              and all(math.isfinite(value) for value in values), f"Training geometry/loss differs: E{epoch}")
    supervised, consistency, total, norm = (value / seen for value in values)
    diagnostics = engine.end_epoch()
    counts = native.count_forwards(cfg, batch, seen, bool(weight))
    if weight:
        counts.update(teacher_forwards=diagnostics["teacher_clean_forwards"], teacher_rows=seen,
                      student_clean_forwards=diagnostics["student_clean_forwards"],
                      probe_forwards=diagnostics["probe_forwards"], perturbed_forwards=diagnostics["enhanced_forwards"],
                      forward_calls=batch + diagnostics["teacher_clean_forwards"] + diagnostics["student_clean_forwards"]
                      + diagnostics["probe_forwards"] + diagnostics["enhanced_forwards"],
                      autograd_grad_calls=diagnostics["vjp_calls"],
                      diagnostic_vjp_calls=diagnostics["diagnostic_vjp_calls"])
    return dict(train_seconds=time.perf_counter() - started,
                updates=batch, optimizer_steps=step, backward_calls=batch, ema_updates=batch,
                ema_fast_updates=batch, ema_teacher_updates=batch, exposure_rows=seen,
                covered_rows=seen if weight else 0, row_order_hash=order_hash,
                train_supervised_loss=supervised, train_consistency_loss=consistency if weight else None,
                train_sup_loss=supervised, train_vat_loss=consistency if weight else None,
                train_total_loss=total, lambda_max=cfg["lambda_max"], **{"lambda": weight},
                emb_nd_norm_mean=norm, dose=dose_rows, diagnostics=diagnostics, **counts)


def _verify_recovered_epoch(cfg, row):
    epoch = row["epoch"]
    expected = p.reference_epoch(cfg, epoch)
    actual = row["evaluations"][p.FAST]
    p.require(row["evaluation_kernel"] == expected["evaluation_kernel"]
              and actual["model_hash"] == expected["model_hash"]
              and all(actual[key] == float(expected[key]) for key in selection.METRIC_FIELDS),
              f"Zero-action A2 recovery differs: E{epoch}")


def _compare_replay_epoch(row, expected):
    epoch = row["epoch"]
    p.require(epoch == expected["epoch"] and row["train"]["row_order_hash"] == expected["train"]["row_order_hash"],
              f"Replay row order mismatch: E{epoch}")
    p.require(row["evaluation_kernel"] == expected["evaluation_kernel"], f"Replay kernel mismatch: E{epoch}")
    p.require(row["evaluations"] == expected["evaluations"], f"Replay state or Validation metric mismatch: E{epoch}")
    for field in ("action_prefix_digest", "source_prefix_digest", "total_slots", "action_slots"):
        p.require(row["train"]["diagnostics"].get(field) == expected["train"]["diagnostics"].get(field),
                  f"Replay {field} mismatch: E{epoch}")


def _run(entry, source_hash, monitor, cancelled, *, output=None, replay_rows=None):
    from .objective import Engine

    replaying = replay_rows is not None
    cfg = entry["config"]
    p.check_config(cfg)
    p.assert_running(training=not replaying)
    sources = p.verify_sources()
    p.require(p.canonical_hash(sources) == source_hash, "Registered sources changed before initialization")
    device = cuda_device("EVAL" if replaying else cfg["profile"])
    runtime = p.verify_environment(device=True)
    started = time.perf_counter()
    bundle = p.load_inputs(cfg["dataset"])
    model = models.initialize(bundle, cfg, device)
    p.require(sum(parameter.numel() for parameter in model.parameters()) == cfg["parameter_count"],
              "Native parameter count differs")
    init_hash = baseline.state_digest(model.state_dict())
    p.require(init_hash == p.va.expected_init(p.native_key(cfg)), "Native initialization hash differs")
    optimizer = baseline.make_optimizer(model, cfg)
    guard = optimizer.register_step_pre_hook(_gradient_guard)
    shadows = models.Shadows(model, cfg)
    readouts = shadows.readouts(model)
    p.require(all(baseline.state_digest(estimator.state_dict()) == init_hash for estimator in readouts.values()),
              "Initial shadow state differs")
    generator = p.va.order_generator(p.native_key(cfg))
    source_receipt = selection.validate_source(entry)
    identity = dict(study_id=p.STUDY_ID, track_id=p.TRACK_ID, protocol_version=p.PROTOCOL_VERSION,
                    design_sha256=p.DESIGN_SHA256, main_sha=p.MAIN_SHA, source_hash=source_hash,
                    key=entry["key"], phase=entry["phase"], profile=cfg["profile"], arm=cfg["arm"],
                    seed=cfg["seed"], h=cfg["h"], signal=cfg["signal"], split="validation",
                    config=cfg, config_hash=cfg["config_hash"], data_hash=p.DATA_HASH[cfg["dataset"]],
                    init_hash=init_hash, test_access_count=0, saved_weights=0)
    if not replaying:
        p.atomic_json(output / "manifest.json", dict(
            **identity, pid=os.getpid(), pid_start_ticks=p._start_ticks(os.getpid()),
            command=list(sys.argv), runtime=runtime, lease=monitor.lease,
            data_receipt=p.DATA_PINS[cfg["dataset"]], data_root=str(p.va.INPUT_ROOT),
            sources=sources, source_path=entry.get("source_path"),
            source_sha256=entry.get("source_sha256"), source_receipt_sha256=entry.get("source_receipt_sha256"),
            attempt=entry["attempt"], readouts=list(readouts), start_unix=time.time()))
    engine = Engine(cfg, device, source_path=entry.get("source_path"), action_path=output / "actions.jsonl.gz")
    rows, order_hashes, action_prefix_digests = [], [], []
    no_actions = True
    step = 0

    def allocated(epoch):
        measured = resources(device, monitor)
        if not replaying:
            p.atomic_json(output / f"allocated_e{epoch:03d}.json", measured)

    closed = False
    try:
        epochs = range(1, len(replay_rows) + 1) if replaying else p.EPOCHS
        for epoch in epochs:
            p.require(not cancelled(), "Stop/signal requested")
            p.assert_running(training=not replaying)
            p.require_lease("EVAL" if replaying else cfg["profile"])
            begun = time.perf_counter()
            train = training_epoch(cfg, epoch, step, bundle, model, optimizer, shadows, device, generator, engine,
                                   (lambda: allocated(epoch)) if epoch in (1, 4) else None)
            step = train["optimizer_steps"]
            order_hashes.append(train["row_order_hash"])
            diag = train["diagnostics"]
            action_prefix_digests.append(diag["action_prefix_digest"])
            if source_receipt is not None and epoch > 3:
                p.require(diag["source_prefix_digest"] == source_receipt["action_prefix_digests"][epoch - 1],
                          f"Source action prefix mismatch: E{epoch}")
            evaluation_started = time.perf_counter()
            evaluated = models.evaluate(readouts, cfg["dataset"], epoch, bundle.val_x, bundle.val_y,
                                        cfg["eval_batch_size"], device)
            evaluations = {}
            for role, values in evaluated.items():
                selection.validate_metrics(values, cfg["dataset"])
                evaluations[role] = dict(values, model_hash=baseline.state_digest(readouts[role].state_dict()))
            row = dict(epoch=epoch, train=train, evaluations=evaluations,
                       evaluation_kernel=models.eval_kernel(cfg["dataset"], epoch),
                       validation_seconds=time.perf_counter() - evaluation_started,
                       resources=resources(device, monitor), wall_seconds=time.perf_counter() - begun,
                       test_access_count=0)
            no_actions = no_actions and diag["action_slots"] == 0
            if no_actions:
                _verify_recovered_epoch(cfg, row)
            if replaying:
                _compare_replay_epoch(row, replay_rows[epoch - 1])
            else:
                row["selected_to_date"] = selection.select_endpoint([*rows, row], require_complete=False)
                p.atomic_json(output / f"epoch_{epoch:03d}.json", row)
            rows.append(row)
            print(f"{entry['key']} E{epoch} completed; full-process peak {monitor.peak:.0f} MiB", flush=True)
        p.require(not cancelled(), "Stop/signal requested")
        p.assert_running(training=not replaying)
        engine.close(require_complete=not replaying or len(rows) == 50)
        closed = True
    finally:
        guard.remove()
        if not closed:
            engine.close(require_complete=False)
    if replaying:
        result = shadows.fast.model.cpu().eval()
        del readouts, model, shadows, optimizer, engine
        p.require_lease("EVAL")
        torch.cuda.empty_cache()
        return result
    p.require(step == cfg["expected_updates"] and p.digest(order_hashes) == p.va.expected_order(p.native_key(cfg)),
              "Full trajectory order/update budget differs")
    p.require(len(rows) == 50, "Incomplete trajectory")
    p.require(p.canonical_hash(p.verify_sources()) == source_hash, "Registered sources changed mid-trajectory")
    measured = resources(device, monitor)
    p.require(measured["process_gpu_resident_samples"] > 0 and measured["peak_process_gpu_mib"] > 0,
              "No full-process GPU residency observed")
    with (output / "actions.jsonl.gz").open("rb") as tape:
        os.fsync(tape.fileno())
    receipt = dict(
        **identity, **selection.select_endpoint(rows), complete=True, epochs=len(rows),
        optimizer_steps=step, row_order_hashes=order_hashes, row_order_digest=p.digest(order_hashes),
        action_prefix_digests=action_prefix_digests,
        action_sha256=p.sha_file(output / "actions.jsonl.gz"),
        source_sha256=entry.get("source_sha256"), source_receipt_sha256=entry.get("source_receipt_sha256"),
        manifest_sha256=p.sha_file(output / "manifest.json"),
        epoch_sha256={str(e): p.sha_file(output / f"epoch_{e:03d}.json") for e in p.EPOCHS})
    costs = dict(**measured, wall_seconds=time.perf_counter() - started,
                 train_seconds=math.fsum(row["train"]["train_seconds"] for row in rows),
                 validation_seconds=math.fsum(row["validation_seconds"] for row in rows),
                 diagnostic_seconds=math.fsum(row["train"]["diagnostics"].get("diagnostic_seconds", 0.) for row in rows),
                 exit_code=0, test_access_count=0, saved_weights=0)
    del readouts, model, shadows, optimizer, engine
    p.require_lease(cfg["profile"])
    torch.cuda.empty_cache()
    p.atomic_json(output / "validation_selected.json", receipt)
    p.atomic_json(output / "costs.json", costs)
    p.atomic_json(output / "COMPLETE.json", dict(
        key=entry["key"], receipt_sha256=p.sha_file(output / "validation_selected.json"),
        costs_sha256=p.sha_file(output / "costs.json"), test_access_count=0, saved_weights=0))
    return receipt


def replay(entry, expected_receipt):
    """Reinitialize on a broker EVAL lease and verify every frozen prefix epoch."""
    p.require_lease("EVAL")
    p.assert_running(training=False)
    actual = selection.validate_completed(entry)
    p.require(actual == expected_receipt, "Live attempt receipt differs from frozen receipt")
    source_hash = p.canonical_hash(p.verify_sources())
    p.require(source_hash == actual["source_hash"], "Replay implementation differs")
    epochs = actual["selected_epoch"]
    expected_rows = selection.load_epochs(entry, epochs=epochs)
    with tempfile.TemporaryDirectory(prefix="replay-", dir=p.PRIVATE / "tmp") as temporary:
        with ProcessMemory() as monitor:
            model = _run(entry, source_hash, monitor, lambda: False, output=Path(temporary),
                         replay_rows=expected_rows)
    p.require(baseline.state_digest(model.state_dict()) == actual["selected_model_hash"], "Replay selected state hash differs")
    return model



def require_parity(source_hash):
    for profile in p.PROFILES:
        path = p.OUTPUT / f"parity_{profile}_2022_{source_hash}.json"
        p.require(path.is_file(), f"Missing reviewed device recovery receipt: {profile}")
        proof = p.read_json(path)
        p.require(proof["passed"] is True and proof["profile"] == profile and proof["seed"] == 2022
                  and proof["source_hash"] == source_hash and proof["saved_weights"] == proof["test_access_count"] == 0,
                  f"Device recovery receipt differs: {profile}")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args(argv)
    p.require_lease()
    p.assert_running()
    with selection.roster_lock(args.roster):
        roster = selection.load_roster(args.roster)
        entry = selection.active_entries(roster)[args.key]
        require_parity(roster["source_hash"])
        p.require(not entry.get("promoted_from"), "Promoted screen already completed")
        lease = p.require_lease(entry["profile"])
        output = Path(entry["output"])
        selection.validate_source(entry)
        output.mkdir(parents=True, exist_ok=False)
        p.atomic_json(output / "ATTEMPT.json", dict(key=entry["key"], pid=os.getpid(),
                                                   pid_start_ticks=p._start_ticks(os.getpid()), command=list(sys.argv),
                                                   config=entry["config"], source_hash=roster["source_hash"],
                                                   data_hash=p.DATA_HASH[entry["config"]["dataset"]],
                                                   lease=lease, start_unix=time.time(),
                                                   saved_weights=0, test_access_count=0))
    cancelled = None

    def stop(signum, _frame):
        nonlocal cancelled
        cancelled = signal.Signals(signum).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    monitor = None
    started = time.perf_counter()
    try:
        monitor = ProcessMemory()
        with monitor:
            _run(entry, roster["source_hash"], monitor, lambda: cancelled, output=output)
    except BaseException as exc:
        if not (output / "COMPLETE.json").exists():
            p.atomic_json(output / "FAILED.json", dict(
                key=entry["key"], reason=str(exc), exception=type(exc).__name__, signal=cancelled,
                wall_seconds=time.perf_counter() - started, exit_code=1,
                config_hash=entry["config"]["config_hash"], source_hash=roster["source_hash"],
                lease_id=lease["lease_id"], resources=monitor.record(sample=False) if monitor is not None else {},
                test_access_count=0, saved_weights=0))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
