"""Supervise the 20 Stage 1.1 workers in the foreground with per-GPU resource accounting."""

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from experiments.direction_a_phase1_20261208.dispatch import cuda_usable_mib
from experiments.kuairand_step2_20261207.dispatch import sample

from . import provenance as p
from .build_tables import checked_attempt

RUNS = p.REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
REFERENCES = p.REPORT / "reference_manifest.json"
EXAMPLES = p.HERE / "examples"
PYTHON = Path("/home_new/xzf/envs/scheme1_decoupled_anchor_20261209/phase0-3-env/bin/python")
CONTROL = Path("/home/xzf/Code/phase0-3")
STOP_MARKERS = tuple(
    directory / name for root in (p.REPO, CONTROL)
    for directory in (root, root / "artifacts" / p.HERE.name, root / "research_report" / p.HERE.name,
                      root / "research_reports" / p.HERE.name)
    for name in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
)
MIB = 1024 ** 2
BUDGET = 8192
ROSTER = [(arm, seed) for seed in p.SEEDS for arm in p.ARMS]


@dataclass
class Worker:
    arm: str
    seed: int
    path: Path
    gpu: str
    proc: subprocess.Popen
    current_mib: int = 0
    peak_mib: int = 0
    last_epoch: int = 0
    full_peak_mib: int = 0

    @property
    def key(self):
        return self.arm, self.seed

    def record(self):
        return dict(arm=self.arm, seed=self.seed, attempt=self.path.name, gpu_uuid=self.gpu, pid=self.proc.pid,
                    current_mib=self.current_mib, sampled_peak_mib=self.peak_mib, peak_mib=self.full_peak_mib,
                    observed_epochs=self.last_epoch)


def event(kind, **fields):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), event=kind, **fields),
                      allow_nan=False)
    with EVENTS.open("a") as stream:
        stream.write(line + "\n")
    if kind != "sample":
        print(line, flush=True)


def command(arm, seed, output):
    return [
        str(PYTHON), "-B", "train.py", "--arm", arm, "--model", p.MODEL, "--seed", str(seed),
        "--device", "cuda:0", "--data-root", str(p.INPUT_ROOT), "--output", str(output),
        "--reference-manifest", str(REFERENCES), "--epochs", "50", "--batch-size", "1024",
        "--eval-batch-size", "40960", "--lr", "0.001", "--weight-decay", "0.00001",
        "--dropout", "0.30", "--rho", "0.999",
    ]


def launch(key, uuid, lock):
    arm, seed = key
    seed_dir = RUNS / arm / f"s{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    numbers = [int(match[1]) for path in seed_dir.iterdir()
               if (match := re.fullmatch(r"attempt(\d+)(?:\.execution\.log)?", path.name))]
    path = seed_dir / f"attempt{max(numbers, default=0) + 1}"
    cmd = command(arm, seed, path)
    with (seed_dir / (path.name + ".execution.log")).open("x") as stream:
        stream.write(json.dumps(dict(gpu_uuid=uuid, cmd=cmd)) + "\n")
        stream.flush()
        # Inherit the run lock through cleanup even if the supervisor exits.
        proc = subprocess.Popen(["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1"),
                                pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    return Worker(arm, seed, path, uuid, proc)


def admission(uuid, card, ram, workers, peaks, key, retry_mib=0, usable_mib=None):
    on_card = [w for w in workers if w.gpu == uuid]
    resident = sum(w.current_mib for w in on_card)
    reserved = reserved_mib(on_card, peaks)
    needed = max(peaks.get((uuid, key[0]), 0), retry_mib)
    if ram >= .90:
        reason = "host_ram"
    elif card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_card_memory_or_power"
    elif any(not w.current_mib or ((uuid, w.arm) not in peaks and not w.last_epoch) for w in on_card):
        reason = "waiting_for_worker_startup_or_first_train_and_validation"
    elif on_card and (not needed or retry_mib):
        reason = "isolated_measurement_or_retry"
    elif reserved + needed > BUDGET:
        reason = "session_residency_fit"
    elif retry_mib and (needed > card["free_mib"] or card["used_mib"] + needed > usable_mib):
        reason = "physical_residency_fit_after_oom"
    else:
        reason = "admit"
    return dict(reason=reason, session_mib=resident, session_reserved_mib=reserved, candidate_mib=needed)


def observe(worker, card, peaks, code_hash):
    worker.current_mib = card["pids"].get(worker.proc.pid, 0)
    worker.peak_mib = max(worker.peak_mib, worker.current_mib)
    worker.full_peak_mib = max(worker.full_peak_mib, worker.peak_mib)
    previous_epoch = worker.last_epoch
    # Accounting for the CUDA context uses full PID residency and the allocator high-water mark
    # captured across both training and validation between nvidia-smi polls.
    for epoch in range(previous_epoch + 1, len(p.EPOCHS) + 1):
        path = worker.path / f"epoch_{epoch:03d}.json"
        if not path.is_file():
            break
        info = p.read_json(path)["resources"]
        growth = math.ceil((info["peak_cuda_reserved_bytes"] - info["cuda_reserved_bytes"]) / MIB)
        worker.full_peak_mib = max(worker.full_peak_mib, worker.peak_mib + growth)
        worker.last_epoch = epoch
    key = worker.gpu, worker.arm
    if worker.last_epoch and worker.peak_mib and peaks.get(key, 0) < worker.full_peak_mib:
        peaks[key] = worker.full_peak_mib
        event("measured_peak", code_hash=code_hash, first_train_and_validation=not previous_epoch, **worker.record())


def read_peaks(code_hash):
    peaks = {}
    if EVENTS.exists():
        with EVENTS.open() as stream:
            for line in stream:
                record = json.loads(line)
                if record["event"] == "measured_peak" and record["code_hash"] == code_hash:
                    key = record["gpu_uuid"], record["arm"]
                    peaks[key] = max(peaks.get(key, 0), record["peak_mib"])
    return peaks


def reserved_mib(workers, peaks):
    return sum(max(w.full_peak_mib, peaks.get((w.gpu, w.arm), 0)) for w in workers)


def oom_demand(message, measured):
    def size(pattern):
        match = re.search(pattern + r"\s*([\d.]+)\s*(KiB|MiB|GiB)", message, flags=re.I)
        return (math.ceil(float(match[1]) * {"kib": 1 / 1024, "mib": 1, "gib": 1024}[match[2].lower()])
                if match else 0)
    return max(measured, size(r"this process has")) + size(r"(?:tried|trying) to allocate")


def validated_telemetry():
    cards, ram = sample()
    p.require(math.isfinite(ram) and 0 <= ram <= 1, "Invalid host RAM telemetry")
    p.require(all(card["total_mib"] > 0 and card["limit_w"] > 0 and math.isfinite(card["power_w"])
                  and 0 <= card["used_mib"] <= card["total_mib"] and card["power_w"] >= 0
                  for card in cards.values()), "Invalid GPU telemetry")
    return cards, ram


def supervise(lock, document, sources):
    code_hash = p.digest(sources)
    pending = [key for key in ROSTER if checked_attempt(RUNS, *key, document, sources) is None]
    peaks = read_peaks(code_hash)
    workers, retries, isolated, failures = [], {}, set(), []
    capacities = None
    reason = None

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stopped():
        nonlocal reason
        if not reason:
            reason = next((str(path) for path in STOP_MARKERS if path.exists()), None)
        return reason

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    event("phase", stage="1.1", scheduled=len(ROSTER), pending=len(pending),
          budget_mib=BUDGET, reference_hash=p.digest(document), code_hash=code_hash)
    telemetry_lost = last_summary = None
    try:
        while (pending or workers) and not stopped():
            try:
                cards, ram = validated_telemetry()
                p.require(all(w.gpu in cards for w in workers), "A leased GPU is missing from telemetry")
                telemetry_lost = None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                if telemetry_lost is None:
                    telemetry_lost = time.monotonic()
                    event("telemetry_unavailable", error=str(error))
                if time.monotonic() - telemetry_lost >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(1)
                continue

            for w in workers.copy():
                observe(w, cards[w.gpu], peaks, code_hash)
                code = w.proc.poll()
                if code is None:
                    continue
                workers.remove(w)
                if checked_attempt(RUNS, *w.key, document, sources) is not None:
                    event("completed", exit_code=code, **w.record())
                    continue
                failure = w.path / "FAILED.json"
                message = failure.read_text() if failure.exists() else f"exit {code}; inspect execution log"
                if "out of memory" in message.lower() and ("cuda" in message.lower() or "outofmemoryerror" in message.lower()):
                    if capacities is None:
                        capacities = cuda_usable_mib()
                    measured = max(w.full_peak_mib, peaks.get((w.gpu, w.arm), 0))
                    needed = oom_demand(message, measured)
                    if 0 < needed <= min(BUDGET, max(capacities.values())) and w.key not in retries:
                        retries[w.key] = needed
                        pending.insert(0, w.key)
                        event("cuda_oom_retry", expected_mib=needed, error=message, **w.record())
                        continue
                failures.append(w.key)
                event("failed", exit_code=code, error=message, **w.record())

            by_gpu = {uuid: [w for w in workers if w.gpu == uuid] for uuid in cards}
            over_budget = [group for group in by_gpu.values()
                           if sum(w.current_mib for w in group) > BUDGET or reserved_mib(group, peaks) > BUDGET]
            if over_budget or (workers and ram >= .90):
                affected = over_budget[0] if over_budget else workers
                w = affected[-1]
                release = "session_gpu_over_budget" if over_budget else "host_ram_over_budget"
                event("sample", ram_used=ram, cards=cards, jobs=[job.record() for job in workers],
                      remaining=len(pending), decisions=release)
                event("release", reason=release, **w.record())
                w.proc.kill()
                w.proc.wait()
                workers.remove(w)
                if checked_attempt(RUNS, *w.key, document, sources) is not None:
                    event("completed", **w.record())
                elif over_budget and len(affected) == 1:
                    failures.append(w.key)
                    event("failed", error="Single worker exceeds the session GPU residency budget", **w.record())
                else:
                    isolated.add(w.key)
                    pending.append(w.key)
                continue

            for key in pending.copy():
                if all(max(peaks.get((uuid, key[0]), 0), retries.get(key, 0)) > BUDGET for uuid in cards):
                    pending.remove(key)
                    failures.append(key)
                    event("unschedulable", arm=key[0], seed=key[1], reason="session_gpu_peak_exceeds_budget")

            active_arms = {w.arm for w in workers}
            ordered = sorted(pending, key=lambda key: (key not in retries, key[0] in active_arms))
            decisions, candidate = {}, None
            for uuid in sorted(cards, key=lambda key: (sum(w.current_mib for w in by_gpu[key]), cards[key]["index"])):
                decisions[uuid] = {}
                for key in ordered:
                    if key in isolated and by_gpu[uuid]:
                        continue
                    decision = admission(uuid, cards[uuid], ram, workers, peaks, key, retries.get(key, 0),
                                         capacities.get(uuid, 0) if capacities else None)
                    decisions[uuid][f"{key[0]}/s{key[1]}"] = decision
                    if decision["reason"] == "admit":
                        candidate = key, uuid, decision
                        break
                if candidate:
                    break
            if candidate or last_summary is None or time.monotonic() - last_summary >= 15:
                event("sample", ram_used=ram, cards=cards, jobs=[w.record() for w in workers],
                      decisions=decisions, remaining=len(pending))
                last_summary = time.monotonic()
            if candidate and not stopped():
                key, uuid, decision = candidate
                w = launch(key, uuid, lock)
                workers.append(w)
                pending.remove(key)
                event("started", ram_used=ram, card=cards[uuid], **decision, **w.record())
                continue
            if pending or workers:
                time.sleep(1 if workers else 10)
    except BaseException as error:
        reason = str(error)
        raise
    finally:
        for w in workers:
            if w.proc.poll() is None:
                w.proc.terminate()
        for w in workers:
            event("cleanup", exit_code=w.proc.wait(), **w.record())
        event("phase_end", stage="1.1", reason=reason or ("failed" if failures else "complete"), failures=failures)
    return int(bool(reason or failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("1.1",))
    parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        parser.error(f"Use the version environment {PYTHON}")
    if stop := next((path for path in STOP_MARKERS if path.exists()), None):
        print(f"Stage 1.1 paused by {stop}", flush=True)
        return 1
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cards, _ = validated_telemetry()
        cuda_check = subprocess.check_output(
            [str(PYTHON), "-B", "-c",
             "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"],
            text=True, timeout=60,
        ).strip()
        event("hardware_preflight", gpu_uuids=list(cards), torch_cuda_devices=cuda_check)
        document, _, _ = p.preflight()
        if REFERENCES.exists():
            p.require(p.read_json(REFERENCES) == document, f"Existing historical receipt differs: {REFERENCES}")
        else:
            p.write_json(REFERENCES, document)
        for name in ("output", "model_para"):
            (EXAMPLES / name).mkdir(exist_ok=True)
        return supervise(lock, document, p.verify_local_sources())
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
