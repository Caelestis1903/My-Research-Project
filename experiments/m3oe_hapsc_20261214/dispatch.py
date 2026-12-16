"""Run the ten reviewed HA-PSC trajectories under one foreground supervisor."""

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
from uuid import uuid4

from . import provenance as p

from experiments.direction_a_phase1_20261208.dispatch import cuda_usable_mib
from experiments.kuairand_step2_20261207.dispatch import sample

# Direction A prepends its own checkout again during import.
p.prioritize_dependency()

RUNS = p.REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
EXAMPLES = p.HERE / "examples"
ROSTER = tuple((arm, seed) for seed in p.SEEDS for arm in p.ARMS)
MIB, BUDGET = 1024 ** 2, 8192
CONTROL_ROOTS = (p.REPO, Path("/home/xzf/Code/phase0-3_tvg_rm_20261116"))
ROUND = p.INSTANCE / "rounds/r003_85c046"
STOP_MARKERS = tuple(
    root / directory / marker
    for root in CONTROL_ROOTS
    for directory in (Path("."), Path("artifacts") / p.HERE.name, p.REPORT.relative_to(p.REPO),
                      Path("research_reports") / p.HERE.name, p.HERE.relative_to(p.REPO),
                      p.INSTANCE.relative_to(p.REPO), ROUND.relative_to(p.REPO),
                      (ROUND / "artifacts").relative_to(p.REPO))
    for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
)


@dataclass
class Worker:
    arm: str
    seed: int
    path: Path
    gpu: str
    proc: subprocess.Popen
    probe: bool
    launch_mib: int
    launch_headroom_mib: int
    current_mib: int = 0
    sampled_peak_mib: int = 0
    growth_mib: int = 0
    last_epoch: int = 0
    release: str | None = None

    @property
    def key(self):
        return self.arm, self.seed

    @property
    def full_peak_mib(self):
        return self.sampled_peak_mib + self.growth_mib

    def record(self):
        return dict(arm=self.arm, seed=self.seed, attempt=self.path.name, gpu_uuid=self.gpu,
                    pid=self.proc.pid, current_mib=self.current_mib, sampled_peak_mib=self.sampled_peak_mib,
                    peak_mib=self.full_peak_mib, allocator_growth_mib=self.growth_mib,
                    observed_epochs=self.last_epoch)


def event(session_id, kind, **fields):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                           session_id=session_id, event=kind, **fields), allow_nan=False)
    with EVENTS.open("a") as stream:
        stream.write(line + "\n")
    if kind != "sample":
        print(line, flush=True)


def command(arm, seed, output):
    return [
        str(p.PYTHON), "-B", "train.py", "--arm", arm, "--model", p.MODEL, "--seed", str(seed),
        "--device", "cuda:0", "--data-root", str(p.INPUT_ROOT), "--output", str(output),
        "--reference-manifest", str(p.REFERENCE_MANIFEST), "--epochs", "50", "--batch-size", "1024",
        "--eval-batch-size", "40960", "--lr", "0.001", "--weight-decay", "0.00001",
        "--dropout", "0.30", "--rho", "0.999",
    ]


def launch(key, uuid, lock, probe, decision):
    arm, seed = key
    directory = RUNS / arm / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(match[1]) for path in directory.iterdir()
               if (match := re.fullmatch(r"attempt(\d+)(?:\.execution\.log)?", path.name))]
    path = directory / f"attempt{max(numbers, default=0) + 1}"
    cmd = command(arm, seed, path)
    with (directory / (path.name + ".execution.log")).open("x") as stream:
        stream.write(json.dumps(dict(gpu_uuid=uuid, cmd=cmd)) + "\n")
        stream.flush()
        # The inherited lock also protects the worker's graceful cleanup on parent death.
        proc = subprocess.Popen(
            ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1",
                     PYTHONPATH=os.pathsep.join(p.PATH_PREFIX)),
            pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT,
        )
    return Worker(arm, seed, path, uuid, proc, probe, decision["candidate_mib"], decision["physical_headroom_mib"])


def observe(worker, card, peaks, session_id, code_hash):
    worker.current_mib = card["pids"].get(worker.proc.pid, 0)
    worker.sampled_peak_mib = max(worker.sampled_peak_mib, worker.current_mib)
    for epoch in range(worker.last_epoch + 1, len(p.EPOCHS) + 1):
        path = worker.path / f"epoch_{epoch:03d}.json"
        if not path.is_file():
            break
        info = p.read_json(path)["resources"]
        reserved, high = info["cuda_reserved_bytes"], info["peak_cuda_reserved_bytes"]
        p.require(0 < reserved <= high, f"Invalid allocator residency receipt: {path}")
        worker.growth_mib = max(worker.growth_mib, math.ceil((high - reserved) / MIB))
        worker.last_epoch = epoch
    key = worker.gpu, worker.arm
    if worker.last_epoch >= 2 and worker.sampled_peak_mib and peaks.get(key, 0) < worker.full_peak_mib:
        peaks[key] = worker.full_peak_mib
        event(session_id, "measured_peak", code_hash=code_hash, calibrated_through_epoch=2, **worker.record())


def reserved_mib(workers, peaks):
    return sum(max(worker.full_peak_mib, peaks.get((worker.gpu, worker.arm), 0)) for worker in workers)


def admission(uuid, card, ram, workers, peaks, key, oom_demands, failed_placements, usable=None):
    group = [worker for worker in workers if worker.gpu == uuid]
    resident = sum(worker.current_mib for worker in group)
    reserved = reserved_mib(group, peaks)
    calibrated = peaks.get((uuid, key[0]), 0)
    needed = max(calibrated, oom_demands.get(key, 0))
    if usable is not None and not calibrated:
        # An isolated probe can use a measured same-arm bound for the physical fit on another card.
        needed = max(needed, *(peak for (_, arm), peak in peaks.items() if arm == key[0]), 0)
    growth = reserved - resident
    headroom = min(card["free_mib"], usable - card["used_mib"]) - growth if usable is not None else 0
    previous = failed_placements.get((key, uuid))
    if ram >= .90:
        reason = "host_ram"
    elif card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_card_memory_or_power"
    elif any(worker.release or not worker.current_mib or not (worker.path / "run_manifest.json").is_file()
             or (worker.probe and worker.last_epoch < 2) for worker in group):
        reason = "waiting_for_startup_or_epoch_2_train_and_validation"
    elif group and not calibrated:
        reason = "isolated_epoch_2_measurement"
    elif reserved + needed > BUDGET:
        reason = "session_residency_fit"
    elif usable is not None and not needed:
        reason = "unknown_full_process_residency_after_oom"
    elif usable is not None and needed > headroom:
        reason = "physical_residency_fit_after_oom"
    elif previous is not None and needed <= previous[0] and headroom <= previous[1]:
        reason = "oom_retry_needs_improved_placement"
    else:
        reason = "admit"
    return dict(reason=reason, session_mib=resident, session_reserved_mib=reserved,
                candidate_mib=needed, physical_headroom_mib=headroom)


def oom_demand(message, measured):
    def size(pattern):
        match = re.search(pattern + r"\s*([\d.]+)\s*(KiB|MiB|GiB)", message, flags=re.I)
        if not match:
            return 0
        return math.ceil(float(match[1]) * {"kib": 1 / 1024, "mib": 1, "gib": 1024}[match[2].lower()])

    failed = size(r"(?:tried|trying) to allocate")
    residency = max(measured, size(r"this process has"))
    return residency + failed if residency and failed else 0


def restore_measurements(code_hash):
    peaks, demands, failed = {}, {}, {}
    saw_oom = False
    if EVENTS.exists():
        with EVENTS.open() as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("code_hash") != code_hash:
                    continue
                if record["event"] == "measured_peak" and record["calibrated_through_epoch"] >= 2:
                    key = record["gpu_uuid"], record["arm"]
                    peaks[key] = max(peaks.get(key, 0), record["peak_mib"])
                if record["event"] == "cuda_oom":
                    saw_oom = True
                    key = record["arm"], record["seed"]
                    demands[key] = max(demands.get(key, 0), record["required_mib"])
                    failed[key, record["gpu_uuid"]] = record["launch_mib"], record["launch_headroom_mib"]
    return peaks, demands, failed, saw_oom


def validated_telemetry():
    cards, ram = sample()
    p.require(math.isfinite(ram) and 0 <= ram <= 1, "Invalid host RAM telemetry")
    p.require(all(card["total_mib"] > 0 and card["limit_w"] > 0 and math.isfinite(card["power_w"])
                  and 0 <= card["used_mib"] <= card["total_mib"]
                  and 0 <= card["free_mib"] <= card["total_mib"] and card["power_w"] >= 0
                  for card in cards.values()), "Invalid GPU telemetry")
    return cards, ram


def usable_capacities(cards):
    capacities = cuda_usable_mib()
    p.require(all(0 < capacities.get(uuid, 0) <= card["total_mib"] for uuid, card in cards.items()),
              "CUDA-usable capacity unavailable for a visible card")
    return capacities


def stop_marker():
    return next((str(path) for path in STOP_MARKERS if path.exists()), None)


def require_no_orphan_worker():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command_line = path.read_bytes().split(b"\0")
        except OSError:
            continue
        output_values = [arg.split(b"=", 1)[1] for arg in command_line if arg.startswith(b"--output=")]
        output_values.extend(command_line[i + 1] for i, arg in enumerate(command_line[:-1]) if arg == b"--output")
        p.require(not any(Path(os.fsdecode(value)).is_relative_to(RUNS) for value in output_values),
                  f"An HA-PSC process is already active: {path.parent.name}")


def failure_message(worker, code):
    failure = worker.path / "FAILED.json"
    if failure.is_file():
        return failure.read_text()
    log = worker.path.with_name(worker.path.name + ".execution.log")
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        message = stream.read().decode(errors="replace").strip()
    message = f"Worker exit {code}; {message}"
    if not (worker.path / "INTERRUPTED.json").is_file():
        p.write_json(failure, dict(arm=worker.arm, seed=worker.seed, exit_code=code,
                                   error=message, finished_epochs=worker.last_epoch))
    return message


def choose(cards, ram, workers, peaks, pending, oom_demands, failed_placements, capacities, isolated):
    decisions = {}
    active_arms = {worker.arm for worker in workers}
    ordered = sorted(pending, key=lambda key: (key not in oom_demands, key[0] in active_arms))
    for uuid in sorted(cards, key=lambda card: (
        sum(worker.current_mib for worker in workers if worker.gpu == card), cards[card]["index"],
    )):
        decisions[uuid] = {}
        for key in ordered:
            if key in isolated and any(worker.gpu == uuid for worker in workers):
                continue
            decision = admission(uuid, cards[uuid], ram, workers, peaks, key, oom_demands, failed_placements,
                                 None if capacities is None else capacities[uuid])
            decisions[uuid][f"{key[0]}/s{key[1]}"] = decision
            if decision["reason"] == "admit":
                return (key, uuid, decision), decisions
    return None, decisions


def supervise(lock, document, sources, session_id):
    from .build_tables import checked_attempt

    code_hash = p.digest(sources)
    pending = [key for key in ROSTER if checked_attempt(RUNS, *key, document, sources) is None]
    peaks, oom_demands, failed_placements, saw_oom = restore_measurements(code_hash)
    workers, isolated, failures = [], set(), []
    reason, capacities = None, None

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stopped():
        nonlocal reason
        reason = reason or stop_marker()
        return reason

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    event(session_id, "phase", scheduled=len(ROSTER), pending=len(pending), budget_mib=BUDGET,
          reference_hash=p.digest(document), code_hash=code_hash)
    telemetry_lost = last_summary = None
    try:
        while (pending or workers) and not stopped():
            try:
                cards, ram = validated_telemetry()
                p.require(all(worker.gpu in cards for worker in workers), "A leased GPU is missing from telemetry")
                telemetry_lost = None
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                if telemetry_lost is None:
                    telemetry_lost = time.monotonic()
                    event(session_id, "telemetry_unavailable", error=str(error))
                if time.monotonic() - telemetry_lost >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(1)
                continue

            reaped = False
            for worker in workers.copy():
                observe(worker, cards[worker.gpu], peaks, session_id, code_hash)
                code = worker.proc.poll()
                if code is None:
                    continue
                workers.remove(worker)
                reaped = True
                if checked_attempt(RUNS, *worker.key, document, sources) is not None:
                    event(session_id, "completed", exit_code=code, **worker.record())
                    continue
                message = failure_message(worker, code)
                lower = message.lower()
                if "out of memory" in lower and ("cuda" in lower or "outofmemoryerror" in lower):
                    saw_oom = True
                    measured = max(worker.full_peak_mib, peaks.get((worker.gpu, worker.arm), 0))
                    needed = oom_demand(message, measured)
                    event(session_id, "cuda_oom", code_hash=code_hash, required_mib=needed, error=message,
                          launch_mib=worker.launch_mib, launch_headroom_mib=worker.launch_headroom_mib,
                          **worker.record())
                    if needed:
                        oom_demands[worker.key] = max(needed, oom_demands.get(worker.key, 0))
                        failed_placements[worker.key, worker.gpu] = worker.launch_mib, worker.launch_headroom_mib
                        pending.insert(0, worker.key)
                        continue
                if worker.release:
                    isolated.add(worker.key)
                    pending.append(worker.key)
                    event(session_id, "released", reason=worker.release, exit_code=code, **worker.record())
                    continue
                failures.append(worker.key)
                event(session_id, "failed", exit_code=code, error=message, **worker.record())
                reason = f"Technical failure at {worker.arm}/s{worker.seed}/{worker.path.name}"
                break

            if reason:
                break

            if saw_oom and capacities is None:
                capacities = usable_capacities(cards)
                event(session_id, "cuda_usable_capacity", capacities=capacities)
            if reaped:
                # Refresh residency after child exit before assessing a retry or admitting a queue entry.
                continue

            for uuid in cards:
                group = [worker for worker in workers if worker.gpu == uuid]
                if sum(worker.current_mib for worker in group) > BUDGET:
                    if len(group) == 1:
                        raise RuntimeError(f"{group[0].key} exceeds the single-worker session GPU budget")
                    if not any(worker.release for worker in group):
                        group[-1].release = "session_gpu_over_budget"
                        event(session_id, "release", reason=group[-1].release, **group[-1].record())
                        group[-1].proc.terminate()
            if workers and ram >= .90 and not any(worker.release for worker in workers):
                worker = workers[-1]
                worker.release = "host_ram_over_budget"
                event(session_id, "release", reason=worker.release, **worker.record())
                worker.proc.terminate()

            candidate, decisions = choose(cards, ram, workers, peaks, pending, oom_demands,
                                          failed_placements, capacities, isolated)
            if candidate or last_summary is None or time.monotonic() - last_summary >= 15:
                event(session_id, "sample", ram_used=ram, cards=cards, jobs=[worker.record() for worker in workers],
                      decisions=decisions, remaining=len(pending))
                last_summary = time.monotonic()
            if candidate and not stopped():
                key, uuid, decision = candidate
                worker = launch(key, uuid, lock, (uuid, key[0]) not in peaks, decision)
                workers.append(worker)
                pending.remove(key)
                event(session_id, "started", ram_used=ram, card=cards[uuid], calibration_probe=worker.probe,
                      **decision, **worker.record())
                # Refresh current telemetry before a second admission, including on the other GPU.
                continue
            if pending and not workers:
                reasons = {decision["reason"] for group in decisions.values() for decision in group.values()}
                if reasons and reasons.isdisjoint({"host_ram", "current_card_memory_or_power"}):
                    reason = "No queued worker has verified session or physical GPU fit"
                    event(session_id, "dispatch_paused", reason=reason, decisions=decisions, pending=pending)
                    break
            if pending or workers:
                time.sleep(1 if workers else 10)
    except BaseException as error:
        reason = str(error)
        raise
    finally:
        for worker in workers:
            if worker.proc.poll() is None and not worker.release:
                worker.proc.terminate()
        for worker in workers:
            code = worker.proc.wait()
            observe(worker, {"pids": {}}, peaks, session_id, code_hash)
            event(session_id, "cleanup", exit_code=code, **worker.record())
        event(session_id, "phase_end", reason=reason or ("failed" if failures else "complete"),
              failures=failures, pending=pending)
    return int(bool(reason or failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if Path(sys.executable).resolve() != p.PYTHON.resolve():
        parser.error(f"Use the project environment {p.PYTHON}")
    if stop := stop_marker():
        print(f"HA-PSC dispatch paused by {stop}", flush=True)
        return 1

    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An HA-PSC supervisor or worker holds the run lock")
        require_no_orphan_worker()
        cards, ram = validated_telemetry()
        cuda = subprocess.check_output(
            [str(p.PYTHON), "-B", "-c",
             "import torch; assert torch.cuda.is_available(); "
             "print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"],
            text=True, timeout=60,
        ).strip()
        session_id = uuid4().hex
        event(session_id, "hardware_preflight", cards=cards, ram_used=ram, torch_cuda=cuda)
        document, _, _ = p.preflight()
        sources = p.verify_local_sources()
        return supervise(lock, document, sources, session_id)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
