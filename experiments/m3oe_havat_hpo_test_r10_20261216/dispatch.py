"""Run all Validation workers and authorized selected Test in one foreground supervisor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from . import provenance as p, selection, test_evaluation
from experiments.kuairand_step2_20261207.dispatch import sample

RUNS = p.REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
BUDGET = 8192
MIB = 1024 ** 2
CALIBRATION_EPOCH = 4


def event(session, kind, **fields):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(), session=session, event=kind, **fields),
                      allow_nan=False)
    with EVENTS.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    if kind != "sample":
        print(line, flush=True)


def measurements():
    cards, ram = sample()
    p.require(math.isfinite(ram) and 0 <= ram <= 1
              and all(math.isfinite(card["power_w"]) and 0 <= card["power_w"]
                      and 0 < card["limit_w"] < math.inf and 0 < card["total_mib"]
                      and 0 <= card["used_mib"] <= card["total_mib"] for card in cards.values()),
              "Missing or invalid GPU/RAM telemetry")
    return cards, ram


def current_ok(card, ram):
    return ram < .90 and card["used_mib"] < .85 * card["total_mib"] and card["power_w"] < .85 * card["limit_w"]


def cuda_preflight(cards):
    devices = ",".join(cards)
    probe = subprocess.check_output(
        [str(p.PYTHON), "-B", "-c", "import json,torch; print(json.dumps(dict(available=torch.cuda.is_available(),"
         " torch=torch.__version__, cuda=torch.version.cuda, uuids=["
         "'GPU-'+str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-') "
         "for i in range(torch.cuda.device_count())])))"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices, PYTHONDONTWRITEBYTECODE="1",
                 PYTHONPATH=p.ENV_PREFIX), timeout=60, text=True,
    )
    result = json.loads(probe)
    p.require(result["available"] and set(result["uuids"]) == set(cards), "CUDA device visibility differs from NVML")
    return result


@dataclass
class Lease:
    key: tuple
    gpu: str
    path: Path
    process: subprocess.Popen
    receive: object
    probe: bool
    reservation: int
    sampled_peak: int = 0
    resident: int = 0
    calibrated: bool = False
    release_reason: str | None = None

    @property
    def bind(self):
        return (*p.memory_class(self.key), self.gpu)

    def event_fields(self):
        return dict(key=list(self.key), gpu_uuid=self.gpu, pid=self.process.pid,
                    path=str(self.path), memory_class=self.bind[:2], reservation_mib=self.reservation,
                    resident_mib=self.resident, sampled_peak_mib=self.sampled_peak)


def orphan_check():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            arguments = [os.fsdecode(value) for value in path.read_bytes().split(b"\0")]
        except OSError:
            continue
        for index, argument in enumerate(arguments[:-1]):
            if argument == "--output" and Path(arguments[index + 1]).is_relative_to(RUNS):
                raise RuntimeError(f"R10 worker still active: PID {path.parent.name}")


def attempt_path(key):
    root = p.run_root(key)
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while (path := root / f"attempt{number}").exists():
        number += 1
    path.mkdir()
    return path


def launch(key, gpu, session, reservation, receiver_pool):
    path = attempt_path(key)
    read_fd, write_fd = os.pipe()
    command = [
        str(p.PYTHON), "-B", "-m", f"experiments.{p.VERSION}.examples.train",
        "--dataset", key[0], "--arm", key[1], "--seed", str(key[2]), "--output", str(path),
        "--ram-fd", str(write_fd), "--session", session, "--gpu-uuid", gpu,
    ]
    try:
        with (path / "execution.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=p.ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(write_fd,),
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                         PYTHONPATH=p.ENV_PREFIX, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"),
            )
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    future = receiver_pool.submit(selection.receive, read_fd, p.PARAM_COUNTS[key[0]])
    return Lease(key, gpu, path, process, future, not reservation, reservation)


def observe(lease, neighbors, peaks, sources, session):
    if lease.release_reason:
        return
    if lease.probe and not lease.calibrated:
        receipt_path = lease.path / f"epoch_{CALIBRATION_EPOCH:03d}.json"
        if lease.process.poll() is not None or not receipt_path.is_file() or not lease.resident:
            return
        p.require(len(neighbors) == 1, "Active-E4 calibration worker is not isolated on this GPU UUID")
        manifest = p.read_json(lease.path / "run_manifest.json")
        epoch = p.read_json(receipt_path)
        memory = epoch["resources"]
        expected = p.config(lease.key)
        p.require(manifest["session"] == session and manifest["source_hash"] == p.digest(sources)
                  and manifest["pid"] == lease.process.pid and manifest["key"] == list(lease.key)
                  and manifest["gpu_uuid"] == lease.gpu and epoch["epoch"] == CALIBRATION_EPOCH
                  and epoch["test_access_count"] == 0 and set(epoch["evaluations"]) == set(p.READOUTS)
                  and epoch["train"]["optimizer_steps"] == CALIBRATION_EPOCH * expected["steps_per_epoch"]
                  and epoch["train"]["lambda"] > 0.0
                  and epoch["train"]["teacher_forwards"] == expected["steps_per_epoch"]
                  and epoch["train"]["probe_forwards"] == expected["steps_per_epoch"]
                  and epoch["train"]["perturbed_forwards"] == expected["steps_per_epoch"],
                  "E4 calibration receipt is missing active training or complete Validation")
        if memory["cuda_reserved_bytes"] > lease.resident * MIB:
            # Wait for a NVML sample that reflects the post-E4 reservation.
            return
        growth = math.ceil(max(0, memory["peak_cuda_reserved_bytes"] - memory["cuda_reserved_bytes"]) / MIB)
        estimate = lease.sampled_peak + growth
        p.require(0 < estimate <= BUDGET, f"Active-E4 class exceeds the session cap: {lease.bind}, {estimate} MiB")
        lease.calibrated = True
        lease.reservation = estimate
        peaks[lease.bind] = estimate
        event(session, "active_e4_calibrated", class_peak_mib=estimate, allocator_extra_mib=growth,
              epoch_sha256=p.sha_file(receipt_path), **lease.event_fields())
    elif lease.resident > peaks.get(lease.bind, 0):
        peaks[lease.bind] = lease.resident
        event(session, "observed_peak", class_peak_mib=lease.resident, **lease.event_fields())


def reservation_total(neighbors, peaks):
    return sum(max(job.resident, job.reservation, peaks.get(job.bind, 0)) for job in neighbors)


def choose(cards, ram, leases, peaks, pending, isolated):
    """Assess current card eligibility independently against only measured usage thresholds."""
    for gpu in sorted(cards, key=lambda uuid: (sum(x.gpu == uuid for x in leases), cards[uuid]["index"])):
        card = cards[gpu]
        if not current_ok(card, ram):
            continue
        neighbors = [job for job in leases if job.gpu == gpu]
        if any(job.release_reason or (job.probe and not job.calibrated) or not job.resident for job in neighbors):
            continue
        prefer = p.ML if any(job.key[0] == p.KUAI for job in leases) or not leases else p.KUAI
        ordered = sorted(pending, key=lambda key: (key[0] != prefer, key[1] != p.A00, key))
        for key in ordered:
            peak = peaks.get((*p.memory_class(key), gpu), 0)
            if not neighbors and (peak == 0 or peak <= BUDGET):
                return key, gpu, peak
            if key not in isolated and peak and reservation_total(neighbors, peaks) + peak <= BUDGET:
                return key, gpu, peak
    return None


def finish(lease, receipts, paths, states, session, sources):
    code = lease.process.wait()
    if lease.release_reason and code:
        try:
            lease.receive.result(timeout=30)
        except (EOFError, OSError):
            pass
        event(session, "released", exit_code=code, reason=lease.release_reason, **lease.event_fields())
        return False
    if code:
        error_file = lease.path / "FAILED.json"
        detail = p.read_json(error_file) if error_file.exists() else (lease.path / "execution.log").read_text()[-4000:]
        raise RuntimeError(f"Validation worker exited {code} ({p.key_id(lease.key)}): {detail}")
    receipt = p.read_json(lease.path / "validation_frozen.json")
    selected = lease.receive.result(timeout=60)
    selection.verify_deposit(lease.key, receipt, selected)
    p.require(receipt["session"] == session and receipt["source_hash"] == p.digest(sources)
              and receipt["gpu_uuid"] == lease.gpu and receipt["pid"] == lease.process.pid
              and receipt["manifest_sha256"] == p.sha_file(lease.path / "run_manifest.json"),
              f"Invalid Validation worker completion: {p.key_id(lease.key)}")
    if lease.probe:
        p.require(lease.calibrated, "Active-E4 worker completed before a valid CUDA residency measurement")
    receipts[lease.key], paths[lease.key], states[lease.key] = receipt, lease.path, selected
    event(session, "validation_deposited", completed=len(receipts),
          state_bytes=sum(6 * p.PARAM_COUNTS[key[0]] * 4 for key in states), **lease.event_fields())
    return True


def release_budget_victim(victim, session, reason, **measurement):
    """Release allocations at a hard cap without waiting for an epoch boundary."""
    victim.release_reason = reason
    victim.process.kill()
    event(session, "release_requested", reason=reason, signal=signal.SIGKILL.name,
          **measurement, **victim.event_fields())


def enforce_hard_caps(cards, ram, leases, session):
    active = [job for job in leases if job.process.poll() is None]
    for job in active:
        job.resident = cards[job.gpu]["pids"].get(job.process.pid, 0)
        job.sampled_peak = max(job.sampled_peak, job.resident)
    for gpu in cards:
        neighbors = [job for job in active if job.gpu == gpu]
        resident = sum(job.resident for job in neighbors)
        if resident > BUDGET:
            if not any(job.release_reason for job in neighbors):
                release_budget_victim(neighbors[-1], session, "session_gpu_over_budget",
                                      card_session_resident_mib=resident, card_session_budget_mib=BUDGET)
            p.require(len(neighbors) > 1, f"Single worker exceeds session budget on {gpu}")
    if ram >= .90 and active and not any(job.release_reason for job in active):
        release_budget_victim(active[-1], session, "host_ram_over_budget",
                              host_ram_used=ram, host_ram_limit=.90)


def validation_phase(session, sources, stopped):
    pending = list(p.roster())
    leases = []
    paths, receipts, states, peaks = {}, {}, {}, {}
    isolated = set()
    sample_at = None
    ram_poll_failed_at = None
    receiver_pool = ThreadPoolExecutor(max_workers=len(pending), thread_name_prefix="r10-ram-custody")
    try:
        while pending or leases:
            if reason := stopped():
                raise RuntimeError(f"Validation stopped by {reason}")
            try:
                cards, ram = measurements()
                p.require(all(job.gpu in cards for job in leases), "A leased GPU is missing from telemetry")
                ram_poll_failed_at = None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                if ram_poll_failed_at is None:
                    ram_poll_failed_at = time.monotonic()
                    event(session, "telemetry_unavailable", error=str(exc))
                if time.monotonic() - ram_poll_failed_at >= 60:
                    raise RuntimeError("GPU or host telemetry unavailable for one minute") from exc
                time.sleep(1)
                continue
            enforce_hard_caps(cards, ram, leases, session)
            exited = [job for job in leases if job.process.poll() is not None]
            if exited:
                for job in exited:
                    leases.remove(job)
                    if not finish(job, receipts, paths, states, session, sources):
                        pending.append(job.key)
                        if job.release_reason == "session_gpu_over_budget":
                            isolated.add(job.key)
                continue
            for job in leases:
                observe(job, [item for item in leases if item.gpu == job.gpu], peaks, sources, session)
            if sample_at is None or time.monotonic() - sample_at >= 15:
                event(session, "sample", host_ram_used=ram, cards=cards,
                      workers=[worker.event_fields() for worker in leases],
                      completed=len(receipts), pending=len(pending))
                sample_at = time.monotonic()
            candidate = choose(cards, ram, leases, peaks, pending, isolated)
            if candidate is not None and not stopped():
                key, gpu, reservation = candidate
                job = launch(key, gpu, session, reservation, receiver_pool)
                leases.append(job)
                pending.remove(key)
                event(session, "validation_started", probe=job.probe, card=cards[gpu],
                      card_session_reserved_mib=reservation_total([w for w in leases if w.gpu == gpu], peaks),
                      host_ram_used=ram, **job.event_fields())
                continue  # Each admission requires a new hardware sample.
            time.sleep(1 if leases else 5)
    finally:
        for job in leases:
            if job.process.poll() is None and not job.release_reason:
                job.process.terminate()
        for job in leases:
            try:
                job.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                job.process.kill()
                job.process.wait()
        receiver_pool.shutdown(wait=True)
    p.require(len(states) == len(p.roster()), "Validation ended with incomplete RAM custody")
    return paths, receipts, states


def test_device(cards, stopped):
    import torch

    # CUDA has not been initialized in the supervisor. Bind the Test context once.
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
                visible = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
                p.require(visible == uuid, "Test CUDA device UUID differs from admission telemetry")
                return device, uuid
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    p.require(Path(sys.executable).resolve() == p.PYTHON.resolve(), "Use the project Python interpreter")
    RUNS.mkdir(parents=True, exist_ok=True)
    reason = None

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stopped():
        return reason or p.stop_marker()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    session = uuid4().hex
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if why := stopped():
            raise RuntimeError(f"R10 stopped by {why}")
        p.require(not p.GLOBAL_FREEZE.exists() and not (p.REPORT / "TEST_ACCESS.json").exists(),
                  "An R10 freeze or Test claim already exists. Keep the original session receipts.")
        orphan_check()
        p.assert_no_weights()
        sources = p.preflight_inputs()
        cards, ram = measurements()
        cuda = cuda_preflight(cards)
        event(session, "validation_preflight", gpu=cards, host_ram_used=ram, runtime=cuda,
              source_hash=p.digest(sources), test_access_count=0, roster=len(p.roster()))
        paths, receipts, states = validation_phase(session, sources, stopped)
        if why := stopped():
            raise RuntimeError(f"R10 stopped by {why} before global Validation freeze")
        p.assert_no_weights()
        frozen = selection.freeze(sources, session, paths, receipts, states)
        event(session, "validation_frozen", freeze_hash=frozen["freeze_hash"],
              selected_readouts=len(receipts) * len(p.READOUTS), test_access_count=0, winners=frozen["winners"])
        auth = test_evaluation.authorize(p.GLOBAL_FREEZE, frozen, paths, receipts, states, stopped)
        device, gpu = test_device(cards, stopped)
        claim = test_evaluation.claim_test(auth, frozen, stopped)
        event(session, "test_claimed", gpu_uuid=gpu, freeze_hash=auth.freeze_hash)
        # Match the historical precision settings, including Test forward kernels.
        import torch
        from .models import baseline

        baseline.setup(p.SEEDS[0], baseline.A1, device)
        test_count = 0
        for dataset in p.DATASETS:
            test_count += test_evaluation.evaluate_dataset(
                dataset, auth, claim, frozen, paths, receipts, states, device, stopped,
            )
            torch.cuda.empty_cache()
            event(session, "test_dataset_complete", dataset=dataset, selected_readouts_total=test_count)
        p.require(test_count == 175 and not states, "Incomplete selected Test evaluation or unreleased RAM states")
        p.assert_no_weights()
        event(session, "complete", trajectories=len(receipts), test_selected_readouts=test_count,
              validation_freeze_hash=frozen["freeze_hash"], saved_weights=0)
        return 0
    except Exception as exc:
        event(session, "technical_stop", reason=str(exc), exception=type(exc).__name__)
        raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
