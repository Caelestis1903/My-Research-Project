"""Run one supervised Direction A stage. Reissue the same command to resume it."""
import argparse
import ctypes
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
from uuid import UUID

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.kuairand_step2_20261207.dispatch import sample, successful

CONTROL = Path("/home/xzf/Code/phase0-3")
REPORT = ROOT / "research_report" / VERSION.name
RUNS = REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
REFERENCES = REPORT / "reference_manifest.json"
EXAMPLES = VERSION / "examples"
PYTHON = Path("/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python")
DATA = CONTROL / "artifacts/history_information_20261124"
ARMS = ("D1_M3_NO_EMB_WD", "D2_M3_LOWRANK_STAR", "D3_M3_SHARED_HEAD",
        "D4_HG_NO_AUX", "D5_HG_FUSION_ONLY")
HG = ARMS[3:]
MIB = 1024 ** 2
# Round up the largest full-run peak RSS among the five paired EXP086/085 workers.
HISTORICAL_RSS = {arm: math.ceil((1753747456 if arm in HG else 1764622336) / MIB) for arm in ARMS}
STOP_MARKERS = [directory / name
                for root in (ROOT, CONTROL)
                for directory in (root, root / "artifacts" / VERSION.name,
                                  root / "research_report" / VERSION.name,
                                  root / "research_reports" / VERSION.name)
                for name in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")]


def roster(stage, ruling=None):
    if stage == "1a":
        return [(arm, seed) for seed in (2022, 2023, 2024) for arm in ARMS]
    if stage != "1b" or not ruling or ruling.get("stage") != "1a" or ruling.get("matching_complete") is not True:
        raise ValueError("Stage 1B requires a complete validated Stage 1A release")
    arms = ruling["eligible_arms"]
    if (not isinstance(arms, list) or len(arms) != len(set(arms)) or set(arms) - set(ARMS)
            or ruling["add_seeds"] != [2025, 2026]):
        raise ValueError("Invalid Stage 1B roster")
    return [(arm, seed) for seed in (2025, 2026) for arm in arms]


def verified_queue(stage):
    prior_stage = "references" if stage == "1a" else "1a"
    subprocess.run([str(PYTHON), "-B", "-m", f"experiments.{VERSION.name}.build_tables",
                    "--stage", prior_stage, "--report-root", str(REPORT)], cwd=ROOT, check=True)
    ruling = json.loads((REPORT / "tables/stage1a/ruling.json").read_text()) if stage == "1b" else None
    return roster(stage, ruling)


def command(arm, seed, output):
    hg = arm in HG
    return [str(PYTHON), "-B", str(EXAMPLES / "train.py"), "--arm", arm, "--model",
            "hypergate-a2" if hg else "m3oe-fixed1-a1", "--seed", str(seed), "--device", "cuda:0",
            "--data-root", str(DATA), "--output", str(output), "--references", str(REFERENCES),
            "--epochs", "50", "--batch-size", "1024", "--eval-batch-size", "512" if hg else "40960",
            "--lr", "0.001", "--weight-decay", "0" if hg else "0.00001", "--dropout", "0.3", "--rho", "0.999"]


def event(kind, **fields):
    row = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"), "event": kind, **fields}
    line = json.dumps(row, allow_nan=False)
    with EVENTS.open("a") as stream:
        stream.write(line + "\n")
    if kind not in ("sample", "peak"):
        print(line, flush=True)


def attempt_paths(arm, seed):
    return [p for p in (RUNS / arm / f"s{seed}").glob("attempt*")
            if p.is_dir() and re.fullmatch(r"attempt[1-9]\d*", p.name)]


def pending_tasks(tasks):
    pending = []
    for arm, seed in tasks:
        completed = [p for p in attempt_paths(arm, seed) if successful(p, arm, seed)]
        if len(completed) > 1:
            raise ValueError(f"Duplicate completed attempts: {arm}/{seed}")
        if not completed:
            pending.append((arm, seed))
    return pending


@dataclass
class Worker:
    arm: str
    seed: int
    path: Path
    gpu: str
    proc: subprocess.Popen
    needs_probe: bool
    gpu_mib: int = 0
    gpu_peak: int = 0
    rss_mib: int = 0
    rss_peak: int = 0

    def record(self):
        return dict(arm=self.arm, seed=self.seed, attempt=self.path.name, gpu_uuid=self.gpu, pid=self.proc.pid,
                    gpu_mib=self.gpu_mib, gpu_peak=self.gpu_peak, rss_mib=self.rss_mib, rss_peak=self.rss_peak)


def launch(arm, seed, uuid, needs_probe, lock):
    number = 1 + max((int(p.name[7:]) for p in attempt_paths(arm, seed)), default=0)
    path = RUNS / arm / f"s{seed}" / f"attempt{number}"
    path.mkdir(parents=True)
    cmd = command(arm, seed, path)
    with path.with_suffix(".execution.log").open("x") as stream:
        stream.write(json.dumps(dict(gpu_uuid=uuid, cmd=cmd)) + "\n")
        stream.flush()
        proc = subprocess.Popen(["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1"),
                                pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    return Worker(arm, seed, path, uuid, proc, needs_probe)


def rss_sample(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except (ProcessLookupError, FileNotFoundError):
        return 0, 0
    sizes = {p[0]: int(p[1]) for line in lines if (p := line.split()) and p[0] in ("VmRSS:", "VmHWM:")}
    return sizes.get("VmRSS:", 0) // 1024, math.ceil(sizes.get("VmHWM:", 0) / 1024)


def gpu_demand(arm, peaks, calibrated, retries):
    measured = peaks.get(arm, 0)
    if arm not in calibrated:
        measured = max(measured, 436 if arm in HG else 976)
    oom_peak = max((peak for (name, _), peak in retries.items() if name == arm), default=0)
    return max(measured, oom_peak)


def cuda_usable_mib():
    # The CUDA driver can query capacities by device without allocating a context.
    lib = ctypes.CDLL("libcuda.so.1")

    def query(name, *args):
        if getattr(lib, name)(*args):
            raise RuntimeError(f"CUDA hardware query failed: {name}")

    count = ctypes.c_int()
    query("cuInit", ctypes.c_uint(0))
    query("cuDeviceGetCount", ctypes.byref(count))
    capacities = {}
    for index in range(count.value):
        device, total = ctypes.c_int(), ctypes.c_size_t()
        uuid = ctypes.create_string_buffer(16)
        query("cuDeviceGet", ctypes.byref(device), ctypes.c_int(index))
        query("cuDeviceGetUuid_v2", ctypes.byref(uuid), device)
        query("cuDeviceTotalMem_v2", ctypes.byref(total), device)
        capacities[f"GPU-{UUID(bytes=uuid.raw)}"] = total.value // MIB
    return capacities


def admission(uuid, card, ram_used, ram_total, workers, gpu_peaks, calibrated, rss_peaks, key, retries):
    arm, _ = key
    group = [w for w in workers if w.gpu == uuid]
    session_mib = sum(w.gpu_mib for w in group)
    growth = sum(max(0, max(w.gpu_peak, gpu_demand(w.arm, gpu_peaks, calibrated, retries))
                     - w.gpu_mib) for w in group)
    needed = gpu_demand(arm, gpu_peaks, calibrated, retries)
    rss_growth = sum(max(0, max(w.rss_peak, rss_peaks[w.arm]) - w.rss_mib) for w in workers)
    projected_ram = ram_used + rss_growth + rss_peaks[arm]
    if ram_used >= .9 * ram_total or projected_ram >= .9 * ram_total:
        reason = "host_ram"
    elif card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_card_memory_or_power"
    elif growth + needed > card["free_mib"]:
        reason = "physical_fit"
    elif key in retries and card["used_mib"] + growth + needed > card["cuda_usable_mib"]:
        reason = "physical_fit"
    elif any(w.gpu_mib == 0 or w.needs_probe for w in group):
        reason = "pending_pid_allocation_or_first_train_and_validation"
    elif key in retries and group:
        reason = "isolated_oom_retry"
    else:
        reason = "admit"
    return dict(reason=reason, session_gpu_mib=session_mib, gpu_growth_mib=growth, candidate_mib=needed,
                rss_growth_mib=rss_growth, candidate_rss_mib=rss_peaks[arm], projected_ram_mib=projected_ram)


def recover_estimates():
    gpu_peaks, calibrated, rss_peaks, retries = {}, set(), HISTORICAL_RSS.copy(), {}
    if EVENTS.exists():
        with EVENTS.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] == "peak":
                    arm = row["arm"]
                    rss_peaks[arm] = max(rss_peaks[arm], row["rss_peak"])
                    gpu_peaks[arm] = max(gpu_peaks.get(arm, 0), row["gpu_peak"])
                    if row["calibrated"]:
                        calibrated.add(arm)
                elif row["event"] == "cuda_oom_retry":
                    retries[row["arm"], row["seed"]] = row["expected_mib"]
    return gpu_peaks, calibrated, rss_peaks, retries


def observe(w, card, gpu_peaks, calibrated, rss_peaks):
    w.gpu_mib = card["pids"].get(w.proc.pid, 0)
    w.rss_mib, hwm = rss_sample(w.proc.pid)
    w.gpu_peak = max(w.gpu_peak, w.gpu_mib)
    w.rss_peak = max(w.rss_peak, hwm)
    first = w.needs_probe and w.gpu_mib and (w.path / "epoch_001.json").is_file()
    if first:
        w.needs_probe = False
        calibrated.add(w.arm)
    if first or w.gpu_peak > gpu_peaks.get(w.arm, 0) or w.rss_peak > rss_peaks[w.arm]:
        rss_peaks[w.arm] = max(rss_peaks[w.arm], w.rss_peak)
        gpu_peaks[w.arm] = max(gpu_peaks.get(w.arm, 0), w.gpu_peak)
        event("peak", calibrated=w.arm in calibrated, first_train_and_validation=bool(first), **w.record())


def oom_demand(message, w, previous):
    def mib(pattern):
        match = re.search(pattern + r"\s*([\d.]+)\s*(KiB|MiB|GiB)", message, re.I)
        if match is None:
            return 0
        return math.ceil(float(match[1]) * {"kib": 1 / 1024, "mib": 1, "gib": 1024}[match[2].lower()])
    process = mib(r"this process has")
    requested = mib(r"(?:tried|trying) to allocate")
    return max(previous, max(process, w.gpu_peak) + requested)


def supervise(stage, lock):
    stop_reason = None

    def stop(signum, _frame):
        nonlocal stop_reason
        stop_reason = signal.Signals(signum).name

    def stopped():
        nonlocal stop_reason
        if not stop_reason:
            stop_reason = next((str(p) for p in STOP_MARKERS if p.exists()), None)
        return stop_reason

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    if stopped():
        event("phase_end", stage=stage, reason=stop_reason)
        return 1
    tasks = verified_queue(stage)
    pending = pending_tasks(tasks)
    gpu_peaks, calibrated, rss_peaks, retries = recover_estimates()
    workers, failures = [], []
    total_kib = int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines()
                         if s.startswith("MemTotal:")))
    total_mib = total_kib / 1024
    event("phase", stage=stage, scheduled=len(tasks), pending=len(pending))
    capacities = {}
    telemetry_failure = None
    try:
        while (pending or workers) and not stopped():
            try:
                cards, ram = sample()
                if cards.keys() - capacities.keys():
                    capacities = cuda_usable_mib()
                for uuid, card in cards.items():
                    card["cuda_usable_mib"] = capacities.get(uuid, 0)
                if not all(c["total_mib"] > 0 and c["limit_w"] > 0 and math.isfinite(c["power_w"])
                           and c["cuda_usable_mib"] > 0
                           for c in cards.values()):
                    raise ValueError("Invalid card telemetry")
                telemetry_failure = None
            except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
                event("telemetry_unavailable", error=str(error))
                if telemetry_failure is None:
                    telemetry_failure = time.monotonic()
                if time.monotonic() - telemetry_failure >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(2)
                continue
            max_capacity = max(c["cuda_usable_mib"] for c in cards.values())
            for w in workers.copy():
                observe(w, cards[w.gpu], gpu_peaks, calibrated, rss_peaks)
                code = w.proc.poll()
                if code is None:
                    continue
                workers.remove(w)
                if code == 0 and successful(w.path, w.arm, w.seed):
                    event("completed", **w.record())
                    continue
                failure = w.path / "FAILED.json"
                message = failure.read_text() if failure.exists() else f"worker exit {code}, see execution log"
                key = w.arm, w.seed
                if "out of memory" in message.lower():
                    needed = oom_demand(message, w, gpu_demand(w.arm, gpu_peaks, calibrated, retries))
                    if needed <= max_capacity and needed > retries.get(key, 0):
                        retries[key] = needed
                        event("cuda_oom_retry", expected_mib=needed, error=message, **w.record())
                        pending.insert(0, key)
                        continue
                failures.append(key)
                event("failed", exit_code=code, error=message, **w.record())
            ram_used = total_mib * ram
            if workers and ram >= .90:
                w = workers[-1]
                event("sample", ram_used=ram, ram_total_mib=total_mib, cards=cards,
                      jobs=[w.record() for w in workers], decisions="release_and_resample")
                event("release", reason="host_ram_over_budget", **w.record())
                if w.proc.poll() is None:
                    w.proc.kill()
                w.proc.wait()
                workers.remove(w)
                if successful(w.path, w.arm, w.seed):
                    event("completed", **w.record())
                elif w.rss_peak >= .9 * total_mib:
                    failures.append((w.arm, w.seed))
                    event("failed", error="measured single-worker demand exceeds host RAM ceiling", **w.record())
                else:
                    pending.append((w.arm, w.seed))
                time.sleep(2)
                continue

            for key in pending.copy():
                arm, seed = key
                if (gpu_demand(arm, gpu_peaks, calibrated, retries) > max_capacity
                        or rss_peaks[arm] >= .9 * total_mib):
                    pending.remove(key)
                    failures.append(key)
                    event("unschedulable", arm=arm, seed=seed, gpu_peak=gpu_peaks.get(arm), rss_peak=rss_peaks[arm])
            decisions, candidate = {}, None
            active = {w.arm for w in workers}
            order = sorted(pending, key=lambda k: (k not in retries, k[0] in active or k[0] in calibrated))
            session_mib = {uuid: sum(w.gpu_mib for w in workers if w.gpu == uuid) for uuid in cards}
            for uuid in sorted(cards, key=lambda u: (session_mib[u], cards[u]["index"])):
                decisions[uuid] = {}
                for key in order:
                    arm, seed = key
                    decision_key = f"{arm}/s{seed}" if key in retries else arm
                    if decision_key in decisions[uuid]:
                        continue
                    decision = admission(uuid, cards[uuid], ram_used, total_mib, workers, gpu_peaks, calibrated,
                                         rss_peaks, key, retries)
                    decisions[uuid][decision_key] = decision
                    if decision["reason"] == "admit" and candidate is None:
                        candidate = (key, uuid, decision)
                        break
                if candidate:
                    break
            event("sample", ram_used=ram, ram_total_mib=total_mib, cards=cards,
                  jobs=[w.record() for w in workers], decisions=decisions)
            if candidate and not stopped():
                key, uuid, decision = candidate
                w = launch(*key, uuid, key[0] not in calibrated or key in retries, lock)
                workers.append(w)
                pending.remove(key)
                event("started", ram_used=ram, card=cards[uuid], **decision, **w.record())
            elif pending or workers:
                time.sleep(2 if workers else 15)
    except BaseException as exc:
        stop_reason = str(exc)
        raise
    finally:
        for w in workers:
            if w.proc.poll() is None:
                w.proc.terminate()
        for w in workers:
            event("cleanup", exit_code=w.proc.wait(), **w.record())
        event("phase_end", stage=stage, reason=stop_reason or ("failed" if failures else "complete"),
              failures=failures)
    return int(bool(stop_reason or failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("1a", "1b"))
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        parser.error(f"use the version environment {PYTHON}")
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("output", "model_para"):
            (EXAMPLES / name).mkdir(exist_ok=True)
        return supervise(args.stage, lock)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
