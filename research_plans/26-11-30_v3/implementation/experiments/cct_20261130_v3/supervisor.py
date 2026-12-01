"""Foreground supervision with per-card live telemetry and epoch rollback."""

import os
from pathlib import Path
import resource
import signal
import subprocess
import time
import traceback
from uuid import uuid4

from experiments.conditional_history_shared_update_20261122.protocol import append, read, write
from experiments.three_directions_20261128.scheduler import (
    eligible, failed_allocation, host_memory, gpu_sample,
)

from .protocol import ARTIFACTS, M3OE, ORIGIN, PYTHON, ROOT, STUDY, canonical_trajectory, digest, execution_id, execution_source
from .runner import complete_run, run_worker
from .state import lock

MODULE = "experiments.cct_20261130_v3.cli"
CCT_RESIDENCY_LIMIT = 8 * 2**30


def stop_status(artifacts, *, reconstructing=False):
    roots = dict.fromkeys((Path(artifacts), ARTIFACTS, ORIGIN / "artifacts" / STUDY))
    for status in (("PAUSE_TRAINING",) if reconstructing else ("USER_STOPPED", "PAUSE_TRAINING")):
        for root in roots:
            if (path := root / status).exists():
                return dict(status=status, path=str(path))
    return None


def tracked_processes(telemetry, uuid, active_pids):
    rows = [row for row in telemetry["processes"] if row["uuid"] == uuid]
    included = [row for row in rows if row["pid"] in active_pids]
    excluded = [row for row in rows if row["pid"] not in active_pids]
    return dict(cct_pids=included, other_pids=excluded,
                cct_bytes=sum(row["bytes"] for row in included))


def admission(gpu, measurement, active, *, capacity=None, workload=None):
    """Return ready, quiescent measurement, or no launch using current measurements."""
    uuid = gpu["uuid"]
    running = [row for row in active if row["uuid"] == uuid]
    tracked = tracked_processes(measurement, uuid, {row["pid"] for row in active})
    if (not eligible(gpu, measurement["host"]["used_fraction"])
            or tracked["cct_bytes"] >= CCT_RESIDENCY_LIMIT
            or any(not row["allocated"] or row.get("measuring") for row in running)):
        return None, tracked
    if not capacity or not capacity.get("oom"):
        return "launch", tracked
    receipt = capacity["workloads"].get(workload)
    if receipt and receipt.get("complete") and eligible(
        gpu, measurement["host"]["used_fraction"], usable=receipt["cuda_usable"],
        full_process=receipt["peak_process"], physical_fit=True
    ):
        return "launch", tracked
    if receipt is None and not running and not tracked["other_pids"]:
        return "measure_isolated", tracked
    return None, tracked


def check_review(artifacts, job, plan, *, recheck=False):
    spec = job["spec"]
    external = spec["config"]["backbone"] != M3OE
    name = "BASELINE_IMPLEMENTATION_REVIEW.json" if external else "IMPLEMENTATION_REVIEW.json"
    receipt = read(Path(artifacts) / name)
    expected = execution_source(artifacts, plan, scope="external" if external else "cct")["source_hash"]
    if (receipt["study_id"] != STUDY or receipt["source_hash"] != expected
            or spec["source_hash"] != expected or receipt["verdict"] not in ("PASS", "PASS WITH FIXES")
            or receipt["blocking_issues"] or spec["method_id"] not in receipt["approved_methods"]):
        raise ValueError(f"Current source lacks a closed independent review for {spec['method_id']}")
    if recheck:
        return
    checks = read(Path(artifacts) / "CHECK_RESULTS.json")
    core_source = execution_source(artifacts, plan)["source_hash"]
    if (checks["source_hash"] != core_source or not checks["unit_passed"]
            or any(checks.get("validation_only", {}).get(dataset, {}).get("status") != "PASS"
                   for dataset in ("movielens", "kuairand"))):
        raise ValueError("Dispatch requires current unit checks and both reviewed Validation-only smoke receipts")


def _workload(job):
    config = job["spec"]["config"]
    return digest([job["spec"]["dataset"], canonical_trajectory(config)])


def _reconstruction_gate(artifacts, jobs, expected, test_gate):
    from .reporting import _authorized
    from .selection import physical_job

    roster, _, _ = _authorized(artifacts, **test_gate)
    listed = {execution_id(row["job"]): physical_job(row["job"]) for row in roster["jobs"]}
    if not jobs or set(expected) != {execution_id(job) for job in jobs}:
        raise ValueError("Authorized reconstruction requires all exact trajectory selections")
    for job in jobs:
        key = execution_id(job)
        original = listed[key]
        if job != dict(original, directory=f"{original['directory']}/reconstruction"):
            raise ValueError("Reconstruction target is outside the exact frozen trajectory")
        result = complete_run(artifacts, original, verify_ram=False)
        if result is None or result["selected"] != expected[key]:
            raise ValueError("Reconstruction lacks the original frozen Validation identities")


def worker_child(artifacts, launch_path):
    """Internal mechanical subprocess invoked only by the foreground supervisor."""
    import torch

    launch = read(launch_path)
    if launch["supervisor_pid"] != os.getppid():
        raise ValueError("Worker must have a live foreground supervisor")
    out = Path(launch_path).parent
    stopped = False

    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, stop)
    started = time.monotonic()
    test_gate = launch.get("test_gate")
    try:
        if test_gate:
            _reconstruction_gate(artifacts, [launch["job"]],
                                 {execution_id(launch["job"]): launch["reconstruction_expected"]}, test_gate)
        outcome = run_worker(
            artifacts, launch["job"], launch["uuid"], out, plan=launch["plan"],
            stopped=lambda: stopped or bool(stop_status(artifacts, reconstructing=bool(test_gate))),
            reconstruction_expected=launch.get("reconstruction_expected"),
        )
    except Exception as exc:
        error = "".join(traceback.format_exception(exc))
        oom = isinstance(exc, torch.cuda.OutOfMemoryError)
        outcome = dict(status="CUDA_OOM" if oom else "FAILED_TECHNICAL",
                       error=error, failed_allocation_bytes=failed_allocation(error))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write(out / "OUTCOME.json", dict(outcome, pid=os.getpid(), cpu_seconds=usage.ru_utime + usage.ru_stime,
                                     elapsed_seconds=time.monotonic() - started))
    return 0 if outcome["status"] in ("COMPLETE_VALIDATION", "REUSED_EXACT", "RECONSTRUCTED",
                                      "BOUNDARY_STOP", "THROUGHPUT_COMPLETE", "RECOVERY_CHECKPOINT",
                                      "RECOVERY_CHECK_COMPLETE") else 1


def _device_scope(gpus):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return gpus
    tokens = visible.split(",")
    return [gpu for gpu in gpus if str(gpu["index"]) in tokens or gpu["uuid"] in tokens]


def _allocation_rows(directory):
    import json

    path = directory / "ALLOCATIONS.jsonl"
    if not path.exists():
        return []
    # The child appends one line per observation. Ignore the current unfinished line.
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def supervise(artifacts, jobs, plan, *, recheck=False, reconstruction=None, test_gate=None):
    """Wait for queued foreground children and preserve the last verified epoch on stop."""
    artifacts = Path(artifacts).resolve()
    plan = Path(plan).resolve()
    root = artifacts / "supervision"
    root.mkdir(parents=True, exist_ok=True)
    events = root / "DISPATCH.jsonl"
    capacity_file = root / "CAPACITY.json"
    capacity = read(capacity_file) if capacity_file.exists() else {}
    active, queue, results, state = [], [], {}, None
    retries = set()
    reconstruction = reconstruction or {}
    if test_gate:
        test_gate = {key: str(value) for key, value in test_gate.items()}
        _reconstruction_gate(artifacts, jobs, reconstruction, test_gate)

    def on_signal(number, _frame):
        nonlocal state
        state = {"status": "USER_STOPPED", "signal": signal.Signals(number).name}

    def request_stop():
        for row in active:
            child = row["child"]
            if child.poll() is None and not row.get("stop_sent"):
                child.terminate()
                row["stop_sent"] = True

    with lock(ARTIFACTS / "SUPERVISION.lock", nonblocking=True):
        old = {n: signal.signal(n, on_signal) for n in (signal.SIGINT, signal.SIGTERM)}
        try:
            if state := stop_status(artifacts, reconstructing=bool(test_gate)):
                return state
            seen = set()
            for job in jobs:
                rid = execution_id(job)
                if rid in seen:
                    continue
                seen.add(rid)
                check_review(artifacts, job, plan, recheck=recheck)
                throughput = artifacts / job["directory"] / "THROUGHPUT.json"
                if job.get("throughput_batches") and throughput.exists():
                    results[rid] = read(throughput)
                elif complete_run(artifacts, job) is None:
                    queue.append(job)
                else:
                    results[rid] = dict(status="REUSED_EXACT")
            if queue:
                from torch import cuda

                if not cuda.is_available():
                    raise RuntimeError("The reviewed runtime lacks CUDA visibility")
            while queue or active:
                state = state or stop_status(artifacts, reconstructing=bool(test_gate))
                if state:
                    request_stop()
                for row in active[:]:
                    child, directory = row["child"], row["directory"]
                    samples = _allocation_rows(directory)
                    for sample in samples[row["allocations"]:]:
                        append(events, dict(event="ALLOCATION", run_id=execution_id(row["job"]), **sample))
                        if sample["site"] == "first_completed_batch":
                            row["allocated"] = True
                    row["allocations"] = len(samples)
                    if child.poll() is None:
                        continue
                    active.remove(row)
                    job, uuid = row["job"], row["uuid"]
                    rid, work = execution_id(job), _workload(job)
                    outcome_path = directory / "OUTCOME.json"
                    outcome = (read(outcome_path) if outcome_path.exists()
                               else dict(status="FAILED_TECHNICAL", returncode=child.returncode))
                    append(events, dict(event="OUTCOME", uuid=uuid, run_id=rid,
                                        invocation=str(directory), outcome=outcome))
                    if outcome["status"] == "CUDA_OOM":
                        info = capacity.setdefault(uuid, dict(oom=False, workloads={}, failures=[]))
                        info["oom"] = True
                        info["failures"].append(dict(run_id=rid, invocation=str(directory),
                                                     workload=work, **outcome))
                        if row["measuring"]:
                            info["workloads"][work] = dict(complete=False, isolated_oom=True)
                        if (row["measuring"] or (rid, uuid) not in retries) and not state:
                            retries.add((rid, uuid))
                            queue.append(job)
                        write(capacity_file, capacity)
                    elif outcome.get("measurement"):
                        info = capacity.setdefault(uuid, dict(oom=False, workloads={}, failures=[]))
                        observed = outcome["measurement"]
                        if previous := info["workloads"].get(work):
                            observed = dict(observed, peak_process=max(
                                observed["peak_process"], previous.get("peak_process", 0)))
                        info["workloads"][work] = observed
                        write(capacity_file, capacity)
                    results[rid] = outcome
                if state and not active:
                    break
                if queue and not state:
                    try:
                        measurement = dict(gpu_sample(), host=host_memory())
                        gpus = _device_scope(measurement["devices"])
                        if not gpus:
                            raise RuntimeError("No CUDA-visible card has usable telemetry")
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        append(events, dict(event="TELEMETRY_PAUSE", error=str(exc)))
                        time.sleep(5)
                        continue
                    for gpu in gpus:
                        if (marker := stop_status(artifacts, reconstructing=bool(test_gate))) is not None:
                            state = marker
                            break
                        uuid = gpu["uuid"]
                        for job in queue:
                            action, tracked = admission(gpu, measurement, active,
                                                        capacity=capacity.get(uuid), workload=_workload(job))
                            if action is None:
                                continue
                            directory = root / uuid4().hex
                            directory.mkdir()
                            launch_path = directory / "LAUNCH.json"
                            rid = execution_id(job)
                            launch = dict(plan=str(plan), supervisor_pid=os.getpid(), job=job, uuid=uuid,
                                          reconstruction_expected=reconstruction.get(rid), test_gate=test_gate)
                            write(launch_path, launch)
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE="1")
                            with (directory / "WORKER.log").open("w") as log:
                                child = subprocess.Popen([PYTHON, "-m", MODULE, "run", "--artifacts",
                                                          str(artifacts), "--_worker", str(launch_path)],
                                                         cwd=ROOT, env=env, stdout=log,
                                                         stderr=subprocess.STDOUT)
                            active.append(dict(child=child, pid=child.pid, uuid=uuid, allocated=False,
                                               measuring=action == "measure_isolated", allocations=0,
                                               job=job, directory=directory))
                            queue.remove(job)
                            append(events, dict(event="START", uuid=uuid, run_id=rid, pid=child.pid,
                                                invocation=str(directory), action=action,
                                                device=gpu, host=measurement["host"], **tracked))
                            break
                if queue and not active and all(
                    all(capacity.get(gpu["uuid"], {}).get("workloads", {}).get(_workload(job), {}).get(
                        "isolated_oom") for gpu in gpus) for job in queue
                ):
                    state = dict(status="PAUSED", reason="Original batch caused OOM on each isolated visible card")
                if queue or active:
                    time.sleep(2)
            failed = [rid for rid, row in results.items() if row["status"] in ("CUDA_OOM", "FAILED_TECHNICAL")]
            summary = dict(state or dict(status="PAUSED" if failed else "COMPLETE_VALIDATION"),
                           results=results, pending=[job["spec"]["slot_id"] for job in queue], failed=failed)
            write(root / "LATEST.json", summary)
            return summary
        finally:
            request_stop()
            for row in active:
                row["child"].wait()
            for number, previous in old.items():
                signal.signal(number, previous)
