"""Foreground admission and accounting for the three separately authorized Step 2 queues."""
import argparse
import csv
import fcntl
import hashlib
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

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
CONTROL = Path("/home/xzf/Code/phase0-3")
REPORT = ROOT / "research_report" / VERSION.name
RUNS = REPORT / "runs"
PYTHON = Path("/home_new/xzf/envs/kuairand_step2_20261207/phase0-3-env/bin/python")
EXAMPLES = VERSION / "examples"
DATA = CONTROL / "artifacts/history_information_20261124"
BUDGET = 8192
CORE = ["S2_M3_WD", "S2_M3_TRUST", "S2_M3_PERTURB", "S2_M3_DOMBAL_TRUST"]
HG = ["S2_HG_BEST_REG", "S2_HG_DOMBAL_BEST"]
STOP_MARKERS = [
    directory / name
    for root in (ROOT, CONTROL)
    for directory in (root, root / "artifacts" / VERSION.name, root / "research_report" / VERSION.name,
                      root / "research_reports" / VERSION.name)
    for name in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
]


def stage_queue(stage):
    hg_regularizer = None
    if stage == "core":
        arms = CORE
    elif stage == "optional":
        route = json.loads((REPORT / "preoptional/routing.json").read_text())
        if type(route["run_dombal_perturb"]) is not bool:
            raise ValueError("Invalid optional-stage decision")
        arms = ["S2_M3_DOMBAL_PERTURB"] if route["run_dombal_perturb"] else []
    else:
        route = json.loads((REPORT / "stage21/routing.json").read_text())
        hg_regularizer = route["regularizer"]
        if hg_regularizer not in ("trust", "perturb") or type(route["run_hg_dombal"]) is not bool:
            raise ValueError("Invalid HyperGate routing configuration")
        arms = HG if route["run_hg_dombal"] else HG[:1]
        if route["stage22_arms"] != arms:
            raise ValueError("HyperGate arm list disagrees with routing gate")
    return [(arm, seed) for seed in range(2022, 2027) for arm in arms], hg_regularizer


def command(arm, seed, output, hg_regularizer):
    hg = arm in HG
    regularizer = hg_regularizer if hg else arm.split("_")[-1].lower()
    if regularizer == "wd":
        regularizer = "none"
    cmd = [str(PYTHON), "-B", "train.py", "--arm", arm, "--model",
           "hypergate-a2" if hg else "m3oe-fixed1-a1", "--seed", str(seed),
           "--device", "cuda:0", "--data-root", str(DATA), "--epochs", "50",
           "--batch-size", "1024", "--eval-batch-size", "512" if hg else "40960",
           "--lr", "0.001", "--weight-decay", "0" if hg else "0.00001", "--dropout", "0.3",
           "--rho", "0.999", "--regularizer", regularizer, "--output", str(output)]
    if regularizer == "trust":
        cmd += ["--lambda-tr", "0.05"]
    if regularizer == "perturb":
        cmd += ["--kappa", "0.1", "--lambda-p", "0.5"]
    if "DOMBAL" in arm:
        cmd.append("--dombal")
    return cmd


def sample():
    def query(option):
        raw = subprocess.check_output(["nvidia-smi", option, "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        return csv.reader(raw.splitlines(), skipinitialspace=True)
    cards = {}
    for row in query("--query-gpu=index,uuid,memory.used,memory.total,memory.free,power.draw,power.limit"):
        index, uuid, used, total, free, power, limit = row
        cards[uuid] = dict(index=int(index), used_mib=int(used), total_mib=int(total), free_mib=int(free),
                           power_w=float(power), limit_w=float(limit), pids={})
    for uuid, pid, used in query("--query-compute-apps=gpu_uuid,pid,used_gpu_memory"):
        cards[uuid]["pids"][int(pid)] = int(used)
    if not cards:
        raise RuntimeError("nvidia-smi returned no GPUs")
    mem = {line.split()[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
    return cards, 1 - mem["MemAvailable:"] / mem["MemTotal:"]


def event(kind, **values):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                           event=kind, **values), allow_nan=False)
    with (RUNS / "dispatch.events.jsonl").open("a") as stream:
        stream.write(line + "\n")
    if kind != "sample":
        print(line, flush=True)


def estimate(arm, peaks):
    return peaks.get(arm, 436 if arm in HG else 976)


@dataclass
class Worker:
    arm: str
    seed: int
    path: Path
    gpu: str
    proc: subprocess.Popen
    peak: int = 0
    current: int = 0
    first_epoch: bool = False
    retry_mib: int = 0

    def record(self):
        return dict(arm=self.arm, seed=self.seed, attempt=self.path.name, gpu_uuid=self.gpu,
                    pid=self.proc.pid, current_mib=self.current, peak_mib=self.peak)


def admission(card, ram, workers, peaks, arm, retry_peak):
    resident = sum(w.current for w in workers)
    growth = sum(max(0, max(estimate(w.arm, peaks), w.retry_mib) - w.current) for w in workers)
    needed = max(estimate(arm, peaks), retry_peak)
    if ram >= .90 or card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_resource_gate"
    elif any(not w.current or ((w.arm not in peaks or w.retry_mib) and not w.first_epoch) for w in workers):
        reason = "pending_driver_allocation_or_first_train_eval_measurement"
    elif retry_peak and workers:
        reason = "cuda_oom_retry_needs_less_overlap"
    elif resident + growth + needed > BUDGET:
        reason = "session_residency_fit"
    elif growth + needed > card["free_mib"]:
        reason = "physical_residency_fit"
    else:
        reason = "admit"
    return dict(reason=reason, session_mib=resident, expected_growth_mib=growth, candidate_mib=needed)


def successful(path, arm, seed):
    success = path / "_SUCCESS.json"
    if not success.exists():
        return False
    receipt = json.loads(success.read_text())
    table = path / "validation_epochs.csv"
    if not (receipt["complete"] is True and receipt["arm"] == arm and receipt["seed"] == seed
            and receipt["epochs"] == 50 and receipt["row_count"] == 100
            and receipt["test_access_count"] == 0
            and receipt["csv_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()):
        raise ValueError(f"Invalid completed trajectory at {path}")
    return True


def launch(key, uuid, route, lock):
    arm, seed = key
    seed_dir = RUNS / arm / f"s{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[7:]) for p in seed_dir.glob("attempt*") if re.fullmatch(r"attempt\d+", p.name)]
    path = seed_dir / f"attempt{max(numbers, default=0) + 1}"
    path.mkdir()
    cmd = command(arm, seed, path, route)
    with (path.parent / (path.name + ".execution.log")).open("x") as stream:
        stream.write(json.dumps(dict(gpu_uuid=uuid, cmd=cmd)) + "\n")
        stream.flush()
        # The child holds the run lock through epoch cleanup even on sudden supervisor death.
        proc = subprocess.Popen(["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1"),
                                pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    return Worker(arm, seed, path, uuid, proc)


def supervise(stage, lock):
    tasks, route = stage_queue(stage)
    pending = []
    for arm, seed in tasks:
        paths = (RUNS / arm / f"s{seed}").glob("attempt[0-9]*")
        complete = [p for p in paths if p.is_dir() and successful(p, arm, seed)]
        if len(complete) > 1:
            raise ValueError(f"Multiple completed attempts for {arm}/{seed}")
        if not complete:
            pending.append((arm, seed))
    event("phase", stage=stage, scheduled=len(tasks), pending=len(pending), budget_mib=BUDGET)
    workers, peaks, retry_peaks = [], {}, {}
    history = RUNS / "dispatch.events.jsonl"
    if history.exists():
        with history.open() as stream:
            for line in stream:
                if '"event": "measured_first_epoch"' in line or '"event": "completed"' in line:
                    row = json.loads(line)
                    peaks[row["arm"]] = max(peaks.get(row["arm"], 0), row["peak_mib"])
                elif '"event": "cuda_oom_retry"' in line:
                    row = json.loads(line)
                    retry_peaks[row["arm"], row["seed"]] = row["expected_mib"]
    reason = None

    def stop(signum, _frame):
        nonlocal reason
        reason = f"signal {signal.Signals(signum).name}"

    def check_stop():
        nonlocal reason
        if not reason:
            reason = next((str(p) for p in STOP_MARKERS if p.is_file()), None)
        return reason

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    last_summary = 0
    last_decisions = None
    unavailable_since = None
    try:
        while (pending or workers) and not check_stop():
            try:
                cards, ram = sample()
                unavailable_since = None
            except (subprocess.SubprocessError, ValueError) as error:
                if unavailable_since is None:
                    unavailable_since = time.monotonic()
                    event("telemetry_unavailable", error=str(error))
                if time.monotonic() - unavailable_since >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(2)
                continue
            for w in workers.copy():
                w.current = cards[w.gpu]["pids"].get(w.proc.pid, 0)
                w.peak = max(w.peak, w.current)
                if not w.first_epoch and (w.path / "epoch_001.json").is_file() and w.peak:
                    w.first_epoch = True
                    event("measured_first_epoch", **w.record())
                if w.first_epoch or w.arm in peaks:
                    peaks[w.arm] = max(peaks.get(w.arm, 0), w.peak)
                code = w.proc.poll()
                if code is None:
                    continue
                workers.remove(w)
                if code == 0 and successful(w.path, w.arm, w.seed):
                    event("completed", **w.record())
                    continue
                failure = w.path / "FAILED.json"
                message = failure.read_text() if failure.exists() else f"worker exit {code}; inspect execution.log"
                key = w.arm, w.seed
                if "out of memory" in message.lower() and key not in retry_peaks:
                    demand = re.search(r"(?:tried|trying) to allocate ([\d.]+) (MiB|GiB)", message, re.I)
                    extra = 0
                    if demand:
                        scale = 1024 if demand[2].lower() == "gib" else 1
                        extra = math.ceil(float(demand[1]) * scale)
                    retry_peaks[key] = max(estimate(w.arm, peaks), w.peak + extra)
                    if retry_peaks[key] <= BUDGET:
                        event("cuda_oom_retry", **w.record(), expected_mib=retry_peaks[key], error=message)
                        pending.insert(0, key)
                        continue
                raise RuntimeError(f"{w.arm}/{w.seed}/{w.path.name}: {message}")
            by_gpu = {uuid: [w for w in workers if w.gpu == uuid] for uuid in cards}
            for uuid, group in by_gpu.items():
                if sum(w.current for w in group) > BUDGET:
                    raise RuntimeError(f"Measured session residency exceeds {BUDGET} MiB on {uuid}")
            sampled_workers = [w.record() for w in workers]
            decisions = {}
            launched = False
            # Start distinct unmeasured paths early, and use headroom on either card immediately.
            active_arms = {w.arm for w in workers}
            ordered = sorted(pending, key=lambda k: (k not in retry_peaks, k[0] in active_arms or k[0] in peaks))
            for uuid in sorted(cards, key=lambda u: (sum(w.current for w in by_gpu[u]), cards[u]["index"])):
                for key in ordered:
                    decision = admission(cards[uuid], ram, by_gpu[uuid], peaks, key[0], retry_peaks.get(key, 0))
                    decisions.setdefault(uuid, {})[key[0]] = decision["reason"]
                    if decision["reason"] == "admit" and not check_stop():
                        w = launch(key, uuid, route, lock)
                        workers.append(w)
                        w.retry_mib = retry_peaks.get(key, 0)
                        pending.remove(key)
                        event("started", **w.record(), ram_used=ram, card=cards[uuid], **decision)
                        launched = True
                        break
                if launched:
                    break  # Every startup forces a new global resource and PID sample.
            if last_decisions != decisions or time.monotonic() - last_summary >= 15:
                event("sample", ram_used=ram, cards=cards, jobs=sampled_workers,
                      candidate_decisions=decisions, remaining=len(pending))
                last_summary, last_decisions = time.monotonic(), decisions
            if not launched and (pending or workers) and not reason:
                time.sleep(2)
    except BaseException as exc:
        reason = str(exc)
        raise
    finally:
        if workers:
            for w in workers:
                if w.proc.poll() is None:
                    w.proc.terminate()
            for w in workers:
                event("cleanup", **w.record(), exit_code=w.proc.wait())
        event("phase_end", stage=stage, reason=reason or "complete")
    return 1 if reason else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("core", "optional", "hg"))
    stage = parser.parse_args().stage
    if Path(sys.executable).resolve() != PYTHON.resolve():
        parser.error(f"use the version environment {PYTHON}")
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("output", "model_para"):
            (EXAMPLES / name).mkdir(exist_ok=True)
        return supervise(stage, lock)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
