"""Foreground admission and accounting for Scheme 2 Stage 2.1."""
import argparse
import csv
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

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
CONTROL = Path("/home/xzf/Code/phase0-3")
REPORT = ROOT / "research_report" / VERSION.name
RUNS = REPORT / "runs"
PYTHON = Path("/home_new/xzf/envs") / VERSION.name / "phase0-3-env/bin/python"
EXAMPLES = VERSION / "examples"
DATA = CONTROL / "artifacts/history_information_20261124"
BUDGET = 8192
M3 = "S2_M3_WD_MS"
HG0 = "S2_HG_WD0_MS"
HG1 = "S2_HG_WD1E5_MS"
ARMS = (M3, HG0, HG1)
SEEDS = tuple(range(2022, 2027))
DIAGNOSTIC_STAGES = ("s1_allocated", "after_s1", "s2_first_validation", "after_s2")
STOP_MARKERS = [
    directory / name
    for root in (ROOT, CONTROL)
    for directory in (root, root / "artifacts" / VERSION.name, root / "research_report" / VERSION.name,
                      root / "research_reports" / VERSION.name)
    for name in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
]


def command(arm, seed, output):
    return [str(PYTHON), "-B", "train.py", "--arm", arm, "--model",
            "m3oe-fixed1-a1" if arm == M3 else "hypergate-a2", "--seed", str(seed),
            "--device", "cuda:0", "--data-root", str(DATA), "--epochs", "50",
            "--batch-size", "1024", "--eval-batch-size", "40960" if arm == M3 else "512",
            "--lr", "0.001", "--weight-decay", "0" if arm == HG0 else "0.00001",
            "--dropout", "0.3", "--rho-fast", "0.999", "--rho-slow", "0.999875",
            "--alpha", "0.5", "--output", str(output)]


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


# Startup estimates include the historical process footprints, new readout tensors,
# and an allowance for M3 diagnostic buffers and allocator workspace.
def estimate(arm, peaks):
    mib = 1024 ** 2
    m3 = arm == M3
    model_bytes = 6457016 if m3 else 5067592
    added = 2 * model_bytes + 2 * 6 * (40960 if m3 else 512) * 4
    if m3:
        added += 64 * model_bytes * 2 + 692060160
    initial = (976 if m3 else 502) + math.ceil(added / mib)
    return max(initial, peaks.get(arm, 0))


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


def admission(card, ram, workers, peaks, arm, retry_peak, *, diagnostic_measured=False):
    resident = sum(w.current for w in workers)
    growth = sum(max(0, max(estimate(w.arm, peaks), w.retry_mib) - w.current) for w in workers)
    needed = max(estimate(arm, peaks), retry_peak)
    if ram >= .90 or card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_resource_gate"
    elif any(not w.current for w in workers):
        reason = "pending_driver_allocation"
    elif not diagnostic_measured and (any(w.arm == M3 for w in workers) or (arm == M3 and workers)):
        reason = "pending_m3_diagnostic_measurement"
    elif resident + growth + needed > BUDGET:
        reason = "session_residency_fit"
    elif growth + needed > min(card["free_mib"], card["cuda_usable_mib"] - card["used_mib"]):
        reason = "physical_residency_fit"
    else:
        reason = "admit"
    return dict(reason=reason, session_mib=resident, expected_growth_mib=growth, candidate_mib=needed)


def diagnostic_measurement(worker, run_closure_sha256):
    path = worker.path / "diagnostics" / "e5" / "receipt.json"
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text())
    if receipt["status"] != "COMPLETE":
        return None
    manifest = json.loads((worker.path / "run_manifest.json").read_text())
    anchor = receipt["anchor"]
    if ((anchor["seed"], anchor["epoch"], anchor["global_step"]) != (worker.seed, 5, 9800)
            or not receipt["state_equal"] or manifest["pid"] != worker.proc.pid
            or manifest["cuda_visible_devices"] != worker.gpu
            or manifest["run_closure_sha256"] != run_closure_sha256):
        raise ValueError(f"M3 diagnostic measurement identity differs: {path}")
    stages = receipt["resources"]["stages"]
    samples = {stage: stages.get(stage, {}).get("process_gpu_mib", {}).get(worker.gpu)
               for stage in DIAGNOSTIC_STAGES}
    if any(type(mib) is not int or mib <= 0 for mib in samples.values()):
        raise RuntimeError(f"Missing full-process S1/S2 residency samples: {path}: {samples}")
    return dict(receipt=str(path), diagnostic_epoch=5, stage_process_mib=samples,
                measured_process_peak_mib=max(worker.peak, *samples.values()))


def successful(path, arm, seed, run_closure_sha256):
    success = path / "_SUCCESS.json"
    if not success.exists():
        return False
    from experiments.scheme2_agnostic_noise_multiscale_20261209.build_tables import load_attempt
    load_attempt(path, arm, seed, run_closure_sha256=run_closure_sha256)
    return True


def launch(key, uuid, lock, run_closure_sha256):
    from experiments.scheme2_agnostic_noise_multiscale_20261209.source import verified_run_closure
    if verified_run_closure() != run_closure_sha256:
        raise ValueError("Approved run closure changed since scheduler preflight")
    arm, seed = key
    seed_dir = RUNS / arm / f"s{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[7:]) for p in seed_dir.glob("attempt*") if re.fullmatch(r"attempt\d+", p.name)]
    path = seed_dir / f"attempt{max(numbers, default=0) + 1}"
    path.mkdir()
    cmd = command(arm, seed, path)
    with (path.parent / (path.name + ".execution.log")).open("x") as stream:
        stream.write(json.dumps(dict(gpu_uuid=uuid, cmd=cmd, run_closure_sha256=run_closure_sha256)) + "\n")
        stream.flush()
        # The child holds the run lock through epoch cleanup even on sudden supervisor death.
        proc = subprocess.Popen(["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1",
                                         SCHEME2_RUN_CLOSURE_SHA256=run_closure_sha256),
                                pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)
    return Worker(arm, seed, path, uuid, proc)


def supervise(lock, usable, run_closure_sha256):
    tasks = [(arm, seed) for seed in SEEDS for arm in ARMS]
    pending = []
    for arm, seed in tasks:
        paths = (RUNS / arm / f"s{seed}").glob("attempt[0-9]*")
        complete = [p for p in paths if p.is_dir() and successful(p, arm, seed, run_closure_sha256)]
        if len(complete) > 1:
            raise ValueError(f"Multiple completed attempts for {arm}/{seed}")
        if not complete:
            pending.append((arm, seed))
    event("phase", stage="2.1", scheduled=len(tasks), pending=len(pending), budget_mib=BUDGET,
          run_closure_sha256=run_closure_sha256)
    workers, peaks, retry_peaks = [], {}, {}
    diagnostic_measured = False
    history = RUNS / "dispatch.events.jsonl"
    if history.exists():
        with history.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("run_closure_sha256") != run_closure_sha256:
                    continue
                if row["event"] in ("measured_first_epoch", "completed"):
                    peaks[row["arm"]] = max(peaks.get(row["arm"], 0), row["peak_mib"])
                elif row["event"] == "measured_diagnostic_peak":
                    diagnostic_measured = True
                    peaks[M3] = max(peaks.get(M3, 0), row["measured_process_peak_mib"])
                elif row["event"] == "cuda_oom_retry":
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
                for uuid, card in cards.items():
                    card["cuda_usable_mib"] = usable[uuid]
                unavailable_since = None
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                if unavailable_since is None:
                    unavailable_since = time.monotonic()
                    event("telemetry_unavailable", error=str(error))
                if time.monotonic() - unavailable_since >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(2)
                continue
            measured_now = False
            for w in workers.copy():
                w.current = cards[w.gpu]["pids"].get(w.proc.pid, 0)
                w.peak = max(w.peak, w.current)
                if w.arm == M3 and not diagnostic_measured:
                    measured = diagnostic_measurement(w, run_closure_sha256)
                    if measured:
                        measured_peak = measured["measured_process_peak_mib"]
                        if measured_peak > BUDGET:
                            raise RuntimeError(f"Measured diagnostic residency exceeds {BUDGET} MiB on {w.gpu}")
                        diagnostic_measured = True
                        measured_now = True
                        peaks[M3] = max(peaks.get(M3, 0), measured_peak)
                        event("measured_diagnostic_peak", **w.record(), **measured, card=cards[w.gpu],
                              run_closure_sha256=run_closure_sha256)
                if not w.first_epoch and (w.path / "epoch_001.json").is_file() and w.peak:
                    w.first_epoch = True
                    event("measured_first_epoch", **w.record(), run_closure_sha256=run_closure_sha256)
                peaks[w.arm] = max(peaks.get(w.arm, 0), w.peak)
                code = w.proc.poll()
                if code is None:
                    continue
                workers.remove(w)
                if code == 0 and successful(w.path, w.arm, w.seed, run_closure_sha256):
                    if w.arm == M3 and not diagnostic_measured:
                        raise RuntimeError(f"M3 completed without the required diagnostic measurement: {w.path}")
                    event("completed", **w.record(), run_closure_sha256=run_closure_sha256)
                    continue
                failure = w.path / "ERROR.json"
                if (w.path / "STOP.json").is_file():
                    reason = f"worker stopped: {w.path}"
                    break
                message = failure.read_text() if failure.exists() else (w.path.parent / (w.path.name + ".execution.log")).read_text()[-8192:]
                key = w.arm, w.seed
                if "out of memory" in message.lower() and key not in retry_peaks:
                    demand = re.search(r"(?:tried|trying) to allocate ([\d.]+) (MiB|GiB)", message, re.I)
                    extra = 0
                    if demand:
                        scale = 1024 if demand[2].lower() == "gib" else 1
                        extra = math.ceil(float(demand[1]) * scale)
                    retry_peaks[key] = max(estimate(w.arm, peaks), w.peak + extra)
                    if retry_peaks[key] <= BUDGET:
                        event("cuda_oom_retry", **w.record(), expected_mib=retry_peaks[key], error=message,
                              card=cards[w.gpu], run_closure_sha256=run_closure_sha256)
                        pending.insert(0, key)
                        continue
                raise RuntimeError(f"{w.arm}/{w.seed}/{w.path.name}: {message}")
            if reason:
                break
            by_gpu = {uuid: [w for w in workers if w.gpu == uuid] for uuid in cards}
            for uuid, group in by_gpu.items():
                if sum(w.current for w in group) > BUDGET:
                    raise RuntimeError(f"Measured session residency exceeds {BUDGET} MiB on {uuid}")
            if measured_now:
                continue  # Re-sample after diagnostic allocation before allowing overlap.
            sampled_workers = [w.record() for w in workers]
            decisions = {}
            launched = False
            # Keep the other card available for HG while the first M3 diagnostic is pending.
            active_arms = {w.arm for w in workers}
            measuring_m3 = not diagnostic_measured and M3 in active_arms
            ordered = sorted(pending, key=lambda k: (measuring_m3 and k[0] == M3, k not in retry_peaks,
                                                     k[0] in active_arms or k[0] in peaks))
            for uuid in sorted(cards, key=lambda u: (sum(w.current for w in by_gpu[u]), cards[u]["index"])):
                for key in ordered:
                    decision = admission(cards[uuid], ram, by_gpu[uuid], peaks, key[0], retry_peaks.get(key, 0),
                                         diagnostic_measured=diagnostic_measured)
                    decisions.setdefault(uuid, {})[key[0]] = decision["reason"]
                    if decision["reason"] == "admit" and not check_stop():
                        w = launch(key, uuid, lock, run_closure_sha256)
                        workers.append(w)
                        w.retry_mib = retry_peaks.get(key, 0)
                        pending.remove(key)
                        event("started", **w.record(), ram_used=ram, card=cards[uuid], **decision,
                              run_closure_sha256=run_closure_sha256)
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
        event("phase_end", stage="2.1", reason=reason or "complete")
    return 1 if reason else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage21",))
    parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        parser.error(f"use the version environment {PYTHON}")
    for p in STOP_MARKERS:
        if p.is_file():
            print(f"Stopped by {p}", flush=True)
            return 1
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("output", "model_para"):
            (EXAMPLES / name).mkdir(exist_ok=True)
        sys.path.insert(0, str(ROOT))
        from experiments.scheme2_agnostic_noise_multiscale_20261209.source import preflight
        bundle, provenance = preflight(DATA, expected_run_closure=os.environ.get("SCHEME2_RUN_CLOSURE_SHA256"))
        del bundle
        run_closure_sha256 = provenance["run_closure_sha256"]
        event("provenance", data_manifest_sha256=provenance["data_manifest_sha256"],
              worker_source_hash=provenance["source_hash"], worktree_commits=provenance["worktree_commits"],
              dedicated_validation_references=provenance["dedicated_validation_references"],
              cpu_count=os.cpu_count(), torch_python=str(PYTHON), run_closure_sha256=run_closure_sha256)
        cards, _ = sample()
        probe = ("import torch; print(torch.cuda.mem_get_info(0)[1])")
        usable = {uuid: int(subprocess.check_output(
            [str(PYTHON), "-B", "-c", probe], text=True, timeout=30,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))) / 1024**2 for uuid in cards}
        event("preflight", cuda_usable_mib=usable, projected_full_process_mib={
            arm: estimate(arm, {}) for arm in ARMS})
        return supervise(lock, usable, run_closure_sha256)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
