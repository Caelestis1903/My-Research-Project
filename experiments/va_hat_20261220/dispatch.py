"""Foreground supervised scheduling, RAM custody and the frozen Test release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

from . import provenance as p, selection, test_evaluation
from experiments.kuairand_step2_20261207.dispatch import sample

RUNS = p.REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
ENV_PREFIX = os.pathsep.join(map(str, (p.DEPENDENCY_ROOT, p.HISTORICAL_ROOT, p.ROOT)))
EXAMPLES = p.HERE / "examples"
MIB = 1024 ** 2


def event(session, kind, **fields):
    record = json.dumps(dict(time=datetime.now().astimezone().isoformat(), session=session,
                             event=kind, **fields), allow_nan=False)
    with EVENTS.open("a", encoding="utf-8") as stream:
        stream.write(record + "\n")
    if kind != "sample":
        print(record, flush=True)


def current_ok(card, ram):
    return ram < .90 and card["used_mib"] < .85 * card["total_mib"] and card["power_w"] < .85 * card["limit_w"]


def measurements():
    cards, ram = sample()
    p.require(math.isfinite(ram) and 0 <= ram <= 1
              and all(math.isfinite(card["power_w"]) and 0 <= card["power_w"]
                      and 0 < card["limit_w"] < math.inf and card["total_mib"] > 0
                      and 0 <= card["used_mib"] <= card["total_mib"] for card in cards.values()),
              "Invalid current GPU or host RAM measurements")
    return cards, ram


def worker_env(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=ENV_PREFIX, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def cuda_preflight(cards):
    result = subprocess.check_output(
        [str(p.PYTHON), "-B", "-c",
         "import json,torch; print(json.dumps(dict(available=torch.cuda.is_available(),"
         "torch=torch.__version__,cuda=torch.version.cuda,uuids=["
         "'GPU-'+str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-') "
         "for i in range(torch.cuda.device_count())])))"],
        cwd=EXAMPLES, env=worker_env(",".join(cards)), timeout=60, text=True)
    receipt = json.loads(result)
    p.require(receipt["available"] and set(receipt["uuids"]) == set(cards), "CUDA visibility differs from telemetry")
    return receipt


@dataclass
class Lease:
    key: tuple
    gpu: str
    path: Path
    process: subprocess.Popen
    receiver: object
    resident_mib: int = 0
    peak_mib: int = 0
    context_mib: int = 0
    usable_mib: int = 0
    ready: bool = False
    last_epoch: int = 0
    release_reason: str | None = None
    started: float = field(default_factory=time.monotonic)

    @property
    def memory_class(self):
        return memory_class(self.key)

    def fields(self):
        return dict(key=list(self.key), gpu_uuid=self.gpu, path=str(self.path), pid=self.process.pid,
                    resident_mib=self.resident_mib, peak_mib=self.peak_mib,
                    context_mib=self.context_mib, cuda_usable_mib=self.usable_mib,
                    ready=self.ready, epoch=self.last_epoch)


def memory_class(key):
    profile, arm, _ = key
    # Within one profile every arm uses the same model and batch geometry.
    # Base classes include the full five-direction diagnostic.
    return profile, not arm.startswith("A0_"), arm.endswith("_BASE")


@dataclass
class Capacity:
    after_oom: bool = False
    measured: dict = field(default_factory=dict)
    usable: dict = field(default_factory=dict)

    def peak(self, gpu, key):
        profile, active, diagnostic = memory_class(key)
        # A full active BASE peak covers the same profile's models, batch,
        # perturbation and evaluation allocations, including diagnostics.
        # The smaller objective/no-diagnostic variants can use this observed
        # peak for physical fit until their own measurements arrive.
        return max((peak for (device, (candidate, adv, diag)), peak in self.measured.items()
                    if device == gpu and candidate == profile and adv >= active and diag >= diagnostic), default=0)

    def fit(self, gpu, card, neighbors, key):
        if not self.after_oom:
            return True
        needed = self.peak(gpu, key)
        usable = self.usable.get(gpu)
        # An unmeasured class needs a physical measurement on an otherwise idle
        # card, unless it can use a full measured peak of its class.
        if not needed or usable is None:
            return not neighbors
        if any(not self.peak(gpu, job.key) and job.last_epoch < 4 for job in neighbors):
            return False
        other = max(0, card["used_mib"] - sum(job.resident_mib for job in neighbors))
        existing = sum(max(job.resident_mib, job.peak_mib,
                           self.peak(gpu, job.key)) for job in neighbors)
        return other + existing + needed <= usable

    def observe(self, lease, card, session):
        lease.resident_mib = card["pids"].get(lease.process.pid, 0)
        lease.peak_mib = max(lease.peak_mib, lease.resident_mib)
        allocated = lease.path / "allocated.json"
        if not lease.ready and allocated.is_file() and lease.resident_mib > 0:
            receipt = p.read_json(allocated)
            p.require(receipt["key"] == list(lease.key) and receipt["session"] == session
                      and receipt["pid"] == lease.process.pid and receipt["gpu_uuid"] == lease.gpu,
                      "Worker readiness receipt identity differs")
            lease.usable_mib = receipt["cuda_usable_total_bytes"] // MIB
            lease.context_mib = max(0, lease.resident_mib - math.ceil(receipt["cuda_reserved_bytes"] / MIB))
            lease.ready = True
            self.usable[lease.gpu] = lease.usable_mib
            event(session, "allocation_ready", **lease.fields())
        if not lease.ready:
            return
        largest = next((epoch for epoch in reversed(p.EPOCHS) if epoch > lease.last_epoch
                        and (lease.path / f"epoch_{epoch:03d}.json").exists()), 0)
        if largest:
            resources = p.read_json(lease.path / f"epoch_{largest:03d}.json")["resources"]
            peak_reserved = math.ceil(resources["peak_cuda_reserved_bytes"] / MIB)
            # A full NVML process sample includes allocator and CUDA context.
            # Use a conservative observed context offset and allocator peak.
            lease.peak_mib = max(lease.peak_mib, lease.context_mib + peak_reserved)
            lease.last_epoch = largest
            if resources.get("cuda_usable_total_bytes"):
                lease.usable_mib = resources["cuda_usable_total_bytes"] // MIB
                self.usable[lease.gpu] = lease.usable_mib
        # Warmup differs from the active objective. E4 and later supply the
        # complete class residency observation, even before any OOM.
        binding = lease.gpu, lease.memory_class
        if lease.last_epoch >= 4 and lease.peak_mib > self.measured.get(binding, 0):
            self.measured[binding] = lease.peak_mib
            event(session, "full_residency_observed", class_peak_mib=lease.peak_mib, **lease.fields())


def pending_order(pending, launches):
    """Start long KR first and start all three A5 replay profiles early."""
    totals = {profile: launches.get(profile, 0) for profile in p.PROFILES}
    if totals["KR_R5"] < 2:
        prefer = "KR_R5"
    elif totals["ML_A00"] == 0:
        prefer = "ML_A00"
    elif totals["ML_7R"] == 0:
        prefer = "ML_7R"
    elif totals["KR_R5"] < 5 * totals["ML_7R"] and totals["KR_R5"] < 5 * totals["ML_A00"]:
        prefer = "KR_R5"
    elif totals["ML_7R"] <= totals["ML_A00"]:
        prefer = "ML_7R"
    else:
        prefer = "ML_A00"
    profiles = (prefer, *[profile for profile in ("KR_R5", "ML_7R", "ML_A00") if profile != prefer])
    # Seed order distributes repetitions across arms after A5 replay starts.
    return sorted(pending, key=lambda key: (profiles.index(key[0]), key[1] != "A5_BASE", key[2], key[1]))


def choose(cards, ram, leases, capacity, pending, launches):
    for gpu in sorted(cards, key=lambda uuid: (sum(job.gpu == uuid for job in leases), cards[uuid]["index"])):
        card = cards[gpu]
        if not current_ok(card, ram):
            continue
        neighbors = [job for job in leases if job.gpu == gpu]
        if any(not job.ready or not job.resident_mib or job.release_reason for job in neighbors):
            continue
        for key in pending_order(pending, launches):
            if capacity.fit(gpu, card, neighbors, key):
                return key, gpu
    return None


def attempt_path(key):
    root = p.run_root(key)
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while (directory := root / f"attempt{number}").exists():
        number += 1
    directory.mkdir()
    return directory


def launch(key, gpu, session, pool):
    path = attempt_path(key)
    read_fd, write_fd = os.pipe()
    config = p.config(key)
    command = [str(p.PYTHON), "-B", "-m", f"experiments.{p.VERSION}.examples.train",
               "--profile", key[0], "--arm", key[1], "--seed", str(key[2]), "--output", str(path),
               "--ram-fd", str(write_fd), "--session", session, "--gpu-uuid", gpu,
               "--data-root", str(p.INPUT_ROOT), "--model-config", json.dumps(config, sort_keys=True)]
    try:
        with (path / "execution.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=EXAMPLES, stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=(write_fd,), env=worker_env(gpu))
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    future = pool.submit(selection.receive, read_fd, config["parameter_count"])
    return Lease(key, gpu, path, process, future)


def ram_bytes(states):
    return sum(tensor.numel() * tensor.element_size() for selected in states.values()
               for entry in selected.values() for state in entry.states for tensor in state.values())


def failure_detail(lease):
    path = lease.path / "FAILED.json"
    detail = path.read_text() if path.exists() else ""
    with (lease.path / "execution.log").open("rb") as log:
        log.seek(max(0, log.seek(0, os.SEEK_END) - 16000))
        detail += log.read().decode(errors="replace")
    return detail


def finish(lease, paths, receipts, states, session, sources):
    code = lease.process.wait()
    if code:
        try:
            lease.receiver.result(timeout=30)
        except Exception:
            pass
        error = failure_detail(lease)
        event(session, "worker_failed", exit_code=code, error=error[-5000:], **lease.fields())
        return error
    selected = lease.receiver.result(timeout=60)
    receipt = p.read_json(lease.path / "validation_frozen.json")
    p.require(receipt["gpu_uuid"] == lease.gpu and receipt["pid"] == lease.process.pid,
              "Validation worker completion has different GPU or process identity")
    selection.verify_trajectory(lease.key, lease.path, receipt, selected, session, sources)
    paths[lease.key], receipts[lease.key], states[lease.key] = lease.path, receipt, selected
    event(session, "validation_deposited", completed=len(receipts), selected_state_bytes=ram_bytes(states),
          incumbent_parity=receipt["incumbent_parity"], **lease.fields())
    return None


def is_oom(error):
    return ("CUDA out of memory" in error or "CUDA error: out of memory" in error
            or "torch.OutOfMemoryError" in error or "torch.cuda.OutOfMemoryError" in error)


def oom_requeue(lease, error, capacity, session):
    capacity.after_oom = True
    request = re.search(r"Tried to allocate ([0-9.]+) (GiB|MiB|KiB|bytes)", error)
    additional = 0
    if request:
        additional = math.ceil(float(request[1]) * {"GiB": 1024, "MiB": 1, "KiB": 1 / 1024,
                                                    "bytes": 1 / MIB}[request[2]])
    binding = lease.gpu, lease.memory_class
    if lease.peak_mib > 0 and additional > 0:
        capacity.measured[binding] = max(capacity.measured.get(binding, 0), lease.peak_mib + additional)
    event(session, "cuda_oom_physical_capacity_enabled", requested_additional_mib=additional,
          class_peak_mib=capacity.measured.get(binding), **lease.fields())


def write_status(session, pending, leases, receipts, states, blocked):
    p.write_json(RUNS / "supervision_status.json", dict(
        session=session, pending=[list(key) for key in pending], workers=[lease.fields() for lease in leases],
        completed=len(receipts), selected_state_bytes=ram_bytes(states),
        blocked=[dict(key=list(key), reason=reason) for key, reason in blocked.items()]))


def retry_requests(session, paths, receipts, states, pending, blocked):
    """Runner-controlled retry requests remain in the same foreground RAM session."""
    directory = RUNS / "retry"
    if not directory.is_dir():
        return
    for request in sorted(directory.glob("*.json")):
        payload = p.read_json(request)
        key = tuple(payload["key"])
        if payload["session"] != session:
            continue
        p.require(key in blocked or (key in receipts and receipts[key]["incumbent_parity"] is not None
                                     and not receipts[key]["incumbent_parity"]["passed"]),
                  f"Retry request has no failed worker or A5 replay discrepancy: {key}")
        blocked.pop(key, None)
        paths.pop(key, None)
        receipts.pop(key, None)
        states.pop(key, None)
        if key not in pending:
            pending.insert(0, key)
        request.rename(request.with_suffix(".consumed"))
        event(session, "runner_retry", key=list(key), request=str(request))


def validation_phase(session, sources, stopped):
    pending = list(p.roster())
    leases = []
    paths, receipts, states, blocked, launches = {}, {}, {}, {}, {}
    capacity = Capacity()
    last_sample = 0.
    last_error = None
    oom_attempts = {}
    pool = ThreadPoolExecutor(max_workers=len(pending), thread_name_prefix="va-hat-ram-custody")
    try:
        while True:
            if reason := stopped():
                raise RuntimeError(f"Validation stopped by {reason}")
            retry_requests(session, paths, receipts, states, pending, blocked)
            exited = [job for job in leases if job.process.poll() is not None]
            for job in exited:
                leases.remove(job)
                try:
                    error = finish(job, paths, receipts, states, session, sources)
                except Exception as exc:
                    blocked[job.key] = f"receipt/pipe verification failed: {exc}"
                    event(session, "worker_verification_failed", error=str(exc), **job.fields())
                    continue
                if error is not None:
                    if job.release_reason == "host_ram_pressure":
                        pending.insert(0, job.key)
                    elif is_oom(error):
                        oom_requeue(job, error, capacity, session)
                        oom_attempts[job.key] = oom_attempts.get(job.key, 0) + 1
                        # A repeat OOM on a physically idle card requires
                        # diagnosis while preserving the other RAM selections.
                        if (oom_attempts[job.key] > 1 and not any(other.gpu == job.gpu for other in leases)
                                and job.ready):
                            blocked[job.key] = error[-4000:]
                        else:
                            pending.insert(0, job.key)
                    else:
                        blocked[job.key] = error[-4000:]
            if not pending and not leases and not blocked:
                missing_parity = []
                for key, receipt in receipts.items():
                    try:
                        selection.check_parity(key, receipt)
                    except (ValueError, RuntimeError, FileNotFoundError):
                        missing_parity.append(key)
                if not missing_parity:
                    break
                if time.monotonic() - last_sample >= 15:
                    event(session, "replay_disposition_pending", keys=[list(key) for key in missing_parity])
            try:
                cards, ram = measurements()
                p.require(all(job.gpu in cards for job in leases), "Missing leased GPU")
                last_error = None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                if last_error != str(exc):
                    event(session, "telemetry_unavailable", error=str(exc))
                    last_error = str(exc)
                time.sleep(2)
                continue
            for job in leases:
                capacity.observe(job, cards[job.gpu], session)
            if ram >= .90 and leases and not any(job.release_reason for job in leases):
                victim = max(leases, key=lambda job: job.started)
                victim.release_reason = "host_ram_pressure"
                event(session, "measured_host_ram_release", host_ram_used=ram, **victim.fields())
                victim.process.kill()
            if time.monotonic() - last_sample >= 15 or exited:
                event(session, "sample", host_ram_used=ram, cards=cards, workers=[job.fields() for job in leases],
                      completed=len(receipts), pending=len(pending), blocked=len(blocked),
                      selected_state_bytes=ram_bytes(states), physical_check=capacity.after_oom,
                      usable_cuda_mib=capacity.usable, measured_peaks=[
                          dict(gpu_uuid=gpu, memory_class=list(cls), full_residency_mib=peak)
                          for (gpu, cls), peak in capacity.measured.items()])
                write_status(session, pending, leases, receipts, states, blocked)
                last_sample = time.monotonic()
            if candidate := choose(cards, ram, leases, capacity, pending, launches):
                if stopped():
                    continue
                key, gpu = candidate
                try:
                    job = launch(key, gpu, session, pool)
                except OSError as exc:
                    blocked[key] = str(exc)
                    pending.remove(key)
                    event(session, "worker_launch_failed", key=list(key), gpu_uuid=gpu, error=str(exc))
                    continue
                leases.append(job)
                pending.remove(key)
                launches[key[0]] = launches.get(key[0], 0) + 1
                event(session, "validation_started", current_card=cards[gpu], host_ram_used=ram,
                      physical_check=capacity.after_oom, **job.fields())
                continue  # Independently re-sample the hardware after each launch.
            time.sleep(1 if leases else 5)
    finally:
        # Workers trap SIGTERM and check it at epoch boundaries.
        for job in leases:
            if job.process.poll() is None:
                job.process.terminate()
        for job in leases:
            job.process.wait()
            if job.process.returncode == 0:
                try:
                    finish(job, paths, receipts, states, session, sources)
                except Exception as exc:
                    event(session, "shutdown_deposit_failed", error=str(exc), **job.fields())
        pool.shutdown(wait=True)
        write_status(session, pending, [], receipts, states, blocked)
    p.require(set(states) == set(p.roster()), "Validation ended with incomplete RAM custody")
    return paths, receipts, states


def test_device(cards, stopped):
    import torch

    ids = ",".join(sorted(cards, key=lambda uuid: cards[uuid]["index"]))
    os.environ["CUDA_VISIBLE_DEVICES"] = ids
    torch.set_num_threads(1)
    while True:
        test_evaluation.assert_unstopped(stopped)
        current, ram = measurements()
        for index, uuid in enumerate(ids.split(",")):
            if uuid in current and current_ok(current[uuid], ram):
                device = torch.device("cuda", index)
                torch.cuda.set_device(device)
                p.require("GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-") == uuid,
                          "Test CUDA UUID differs from measured GPU")
                return device, uuid
        time.sleep(5)


def assert_no_weights():
    suffixes = {".pt", ".pth", ".ckpt", ".pkl", ".safetensors", ".npz"}
    p.require(not [str(path) for path in p.REPORT.rglob("*")
                   if path.is_file() and path.suffix.lower() in suffixes], "Unexpected saved weights")


def orphan_check():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = [os.fsdecode(value) for value in path.read_bytes().split(b"\0")]
        except OSError:
            continue
        for index, arg in enumerate(args[:-1]):
            if arg == "--output" and Path(args[index + 1]).is_relative_to(RUNS):
                raise RuntimeError(f"Existing supervised worker is active: PID {path.parent.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=datetime.fromisoformat, help="Optional UTC session deadline (ISO 8601)")
    args = parser.parse_args()
    if args.deadline is not None:
        p.require(args.deadline.tzinfo is not None, "Deadline must include its timezone")
    p.require(Path(sys.executable).resolve() == p.PYTHON.resolve(), "Use the cloned project Python")
    RUNS.mkdir(parents=True, exist_ok=True)
    reason = None

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stopped():
        return reason or p.stop_marker() or ("TASK_DEADLINE" if args.deadline and datetime.now(timezone.utc) >= args.deadline else None)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    session = uuid4().hex
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p.require(not stopped(), f"Dispatch stopped: {stopped()}")
        p.require(not p.GLOBAL_FREEZE.exists() and not (p.REPORT / "TEST_ACCESS.json").exists(),
                  "Existing freeze or Test claim requires its original RAM session")
        orphan_check()
        assert_no_weights()
        sources = p.preflight_inputs()
        cards, ram = measurements()
        runtime = p.runtime_identity()
        cuda = cuda_preflight(cards)
        p.require(runtime["python"] == "3.13.5" and runtime["torch"] == "2.9.0+cu126"
                  and runtime["cuda"] == "12.6", "Project runtime differs")
        selection.exclusive_json(RUNS / f"registered_{session}.json", dict(
            session=session, runtime=runtime, sources=sources, source_hash=p.digest(sources),
            design_sha256=p.sha_file(p.DESIGN), test_access_count=0,
            trajectories=[dict(key=list(key), config=p.config(key), init_hash=p.expected_init(key),
                               order_hash=p.expected_order(key)) for key in p.roster()]))
        event(session, "validation_preflight", gpu=cards, host_ram_used=ram, runtime=runtime, cuda=cuda,
              source_hash=p.digest(sources), roster=len(p.roster()), test_access_count=0)
        paths, receipts, states = validation_phase(session, sources, stopped)
        assert_no_weights()
        frozen = selection.freeze(sources, session, paths, receipts, states, stopped)
        event(session, "validation_frozen", freeze_hash=frozen["freeze_hash"], selected_readouts=585, test_access_count=0)
        auth = test_evaluation.authorize(p.GLOBAL_FREEZE, frozen, paths, receipts, states, stopped)
        device, gpu = test_device(cards, stopped)
        claim = test_evaluation.claim_test(auth, frozen, stopped)
        event(session, "test_claimed", gpu_uuid=gpu, freeze_hash=auth.freeze_hash)
        import torch
        from experiments.kuairand_diagnosis_20261205 import train as baseline

        baseline.setup(p.SEEDS[0], baseline.A1, device)
        historical = test_evaluation.historical_rows(auth, claim, stopped)
        results = {}
        for dataset in p.DATASETS:
            test_evaluation.assert_unstopped(stopped)
            try:
                results[dataset] = test_evaluation.evaluate_dataset(dataset, auth, claim, frozen, paths, receipts,
                                                                   states, device, stopped, historical)
            except Exception as exc:
                results[dataset] = dict(logical=0, failed=True, error=str(exc))
                event(session, "test_dataset_interrupted", dataset=dataset, error=str(exc))
            torch.cuda.empty_cache()
            event(session, "test_dataset_complete", dataset=dataset, **results[dataset])
        p.write_json(p.REPORT / "TEST_COMPLETION.json", dict(session=session, freeze_hash=auth.freeze_hash,
                     datasets=results, saved_weights=0, remaining_states=[list(key) for key in states]))
        if sum(row["logical"] for row in results.values()) != 585 or states:
            event(session, "test_incomplete_ram_retained", remaining_states=[list(key) for key in states],
                  selected_state_bytes=ram_bytes(states))
            # Keep the foreground custody process available while the runner
            # inspects the one-shot failure receipts and remaining endpoints.
            while not stopped():
                time.sleep(5)
            raise RuntimeError("Selected Test evaluation incomplete; once-only endpoint claims preserved")
        assert_no_weights()
        event(session, "complete", trajectories=len(receipts), test_selected_readouts=585,
              validation_freeze_hash=auth.freeze_hash, saved_weights=0)
        return 0
    except Exception as exc:
        event(session, "technical_stop", reason=str(exc), exception=type(exc).__name__)
        raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
