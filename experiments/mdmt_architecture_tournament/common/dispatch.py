"""Run one registered stage in the foreground under the current runner."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from .config import (
    BASELINES, BATCH_SIZE, CONTROL, DATA_HASHES, DATA_MANIFEST, FAMILIES, HOLDOUT, NO_CONDITION,
    OFFICIAL, ORIGINAL_ROOT, PRIMARY, REPORT_ROOT, SEEDS, SUITE_ROOT, WORKSPACE_ROOT,
)

PYTHON = Path("/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python")
MATRIX = SUITE_ROOT / "tournament/run_matrix.json"
PREFLIGHT = REPORT_ROOT / "stage_0_preflight.json"
STOP_FILES = tuple(root / "experiments" / SUITE_ROOT.name / "tournament/STOP.json"
                   for root in (ORIGINAL_ROOT, WORKSPACE_ROOT))
MIB = 1024 ** 2
SESSION_MIB = 8192
HOST_RAM_LIMIT = .90
# The failed Stage 1 dispatch saw a 4,088 MiB rise between logged host samples.
HOST_PRESSURE_KIB = 4096 * 1024
ROWS = {
    ("kuairand", HOLDOUT): (1905825, 100307),
    ("kuairand", OFFICIAL): (2006132, 250767),
    ("movielens", OFFICIAL): (800167, 100021),
}
OOM = re.compile(r"CUDA.{0,50}out of memory|OutOfMemoryError", re.IGNORECASE)
RECEIPT_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def source_id():
    sources = [MATRIX, MATRIX.with_name("tournament_routing.json")]
    for owner in ("common", "scheme_1"):
        root = SUITE_ROOT / owner
        for pattern in ("*.py", "*.yaml", "*lock.json", "examples/*.py", "tests/*.py"):
            sources.extend(root.glob(pattern))
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(os.fsencode(path.relative_to(SUITE_ROOT)))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class Job:
    stage: int
    dataset: str
    arm: str
    seed: int
    split_protocol: str
    reuse_stage1: bool = False
    mode: str = "formal"

    @property
    def kind(self):
        return self.dataset, self.arm

    @property
    def examples(self):
        owner = "scheme_1" if FAMILIES[self.arm] == "scheme_1" else "common"
        return SUITE_ROOT / owner / "examples"

    @property
    def seed_path(self):
        return (self.examples.parent / "runs" / self.split_protocol / self.dataset
                / self.arm / f"s{self.seed}")

    def row(self):
        return {name: getattr(self, name) for name in
                ("stage", "dataset", "arm", "seed", "split_protocol", "reuse_stage1")}

    @property
    def execution_stem(self):
        return "formal" if self.mode == "formal" else f"stage0_{self.mode}"

    def paths(self):
        stem = self.execution_stem
        latest = 0
        for path in self.seed_path.glob("attempt*"):
            if match := re.fullmatch(rf"attempt(\d+)\.{stem}\.execution\.log", path.name):
                latest = max(latest, int(match[1]))
            elif match := re.fullmatch(r"attempt(\d+)", path.name):
                if self.mode == "formal":
                    children = list(path.iterdir()) if path.is_dir() else []
                    used = not children or any(not item.is_dir() or item.is_symlink() or
                                               item.name not in ("stage0_bench", "stage0_smoke") for item in children)
                else:
                    used = (path / stem).exists()
                if used:
                    latest = max(latest, int(match[1]))
        number = latest + 1
        attempt = self.seed_path / f"attempt{number}"
        out = attempt if self.mode == "formal" else attempt / stem
        return number, out, attempt.with_suffix(f".{stem}.execution.log")

    def command(self, out, reason):
        command = [
            str(PYTHON), "-B", "train.py", "--dataset", self.dataset, "--arm", self.arm,
            "--stage", str(self.stage), "--seed", str(self.seed), "--device", "cuda:0",
            "--epochs", "50", "--batch-size", "1024", "--lr", "1e-3", "--ema-rho", "0.999",
            "--precision", "fp32", "--disable-amp", "--disable-tf32", "--data-manifest",
            str(DATA_MANIFEST), "--output", str(out),
        ]
        if self.mode == "smoke":
            command.append("--smoke")
        elif self.mode == "bench":
            command.extend(("--preflight-steps", "200"))
        if reason:
            command.extend(("--attempt-reason", reason))
        return command


def jobs_for_stage(stage):
    if stage == 0:
        return [
            Job(0, dataset, arm, SEEDS[0], HOLDOUT if dataset == "kuairand" else OFFICIAL, mode=mode)
            for mode, arms in (("smoke", FAMILIES), ("bench", (PRIMARY,)))
            for dataset in DATA_HASHES for arm in arms
        ]
    jobs = [Job(**row) for row in read_json(MATRIX)[f"stage{stage}"]]
    arms = (PRIMARY, CONTROL, *BASELINES) if stage == 1 else (PRIMARY, CONTROL, NO_CONDITION)
    registered = {
        Job(stage, dataset, arm, seed,
            HOLDOUT if dataset == "kuairand" and stage == 1 else OFFICIAL,
            stage == 2 and dataset == "movielens" and arm in (PRIMARY, CONTROL))
        for dataset in DATA_HASHES for arm in arms for seed in SEEDS
    }
    if len(jobs) != len(registered) or set(jobs) != registered:
        raise ValueError(f"Stage {stage} matrix differs from the registered five-seed panel")
    return jobs


@dataclass(frozen=True)
class HostRam:
    total_kib: int
    available_kib: int

    @property
    def fraction(self):
        return 1 - self.available_kib / self.total_kib

    @property
    def headroom_kib(self):
        return self.available_kib - self.total_kib / 10

    def fits(self, demand_kib):
        return HOST_PRESSURE_KIB + demand_kib < self.headroom_kib


def host_ram():
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return HostRam(*(int(memory[key].split()[0]) for key in ("MemTotal", "MemAvailable")))


def sample():
    def query(fields, group):
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-{group}={fields}", "--format=csv,noheader,nounits"],
            encoding="utf-8", timeout=10,
        )
        return csv.reader(raw.splitlines(), skipinitialspace=True)

    cards = {}
    for uuid, name, used, total, free, power, limit in query(
        "uuid,name,memory.used,memory.total,memory.free,power.draw,power.limit", "gpu",
    ):
        if not name.endswith("RTX 3090"):
            continue
        used, total, free, power, limit = int(used), int(total), int(free), float(power), float(limit)
        if not (0 <= used <= total and 0 <= free <= total and total > 0
                and 0 <= power < math.inf and 0 < limit < math.inf):
            raise RuntimeError(f"Invalid GPU telemetry for {uuid}")
        cards[uuid] = dict(name=name, used_mib=used, total_mib=total, free_mib=free,
                           power_w=power, limit_w=limit, pids={})
    for uuid, pid, used in query("gpu_uuid,pid,used_gpu_memory", "compute-apps"):
        if uuid in cards:
            cards[uuid]["pids"][int(pid)] = int(used)
    if not cards:
        raise RuntimeError("nvidia-smi found no RTX 3090")
    return cards


def admission(card, ram, current_mib, reserved_mib, candidate_mib, starting, active, usable_mib):
    if ram >= HOST_RAM_LIMIT:
        return "host_ram"
    if card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        return "current_gpu_memory_or_power"
    if starting or (candidate_mib == 0 and active):
        return "startup_or_isolated_calibration"
    if max(current_mib, reserved_mib) + candidate_mib > SESSION_MIB or current_mib >= SESSION_MIB:
        return "session_gpu_memory"
    if usable_mib and (card["used_mib"] + candidate_mib > usable_mib or candidate_mib > card["free_mib"]):
        return "cuda_usable_memory_after_oom"
    return "admit"


def full_peak_mib(memory, sampled_mib):
    # A synchronized allocator high-water mark covers growth between PID samples.
    extra = max(0, memory["peak_cuda_reserved_bytes"] - memory["current_cuda_reserved_bytes"])
    accounted = math.ceil((memory["nvml_process_bytes"] + extra) / MIB)
    return max(sampled_mib, accounted)


def previous_oom(job, observed_peaks=None):
    observed_peaks = observed_peaks or {}
    failed = 0
    for path in job.seed_path.glob(f"attempt*.{job.execution_stem}.execution.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if text.startswith('{"cwd": '):
            text = text.partition("\n")[2]
        match = OOM.search(text)
        if match:
            details = text[match.start():]
            amounts = []
            for pattern in (r"this process has ([\d.]+) (KiB|MiB|GiB)",
                            r"tried to allocate ([\d.]+) (KiB|MiB|GiB)"):
                size = re.search(pattern, details, re.IGNORECASE)
                amounts.append(float(size[1]) * {"kib": 1 / 1024, "mib": 1, "gib": 1024}[size[2].lower()]
                               if size else 0)
            process_mib, requested_mib = amounts
            sampled_mib = observed_peaks.get(str(path), 0)
            if requested_mib <= 0 or max(process_mib, sampled_mib) <= 0:
                raise RuntimeError(f"CUDA OOM lacks measured process demand at {path}")
            failed = max(failed, sampled_mib, math.ceil((process_mib or sampled_mib) + requested_mib))
    return failed


@dataclass
class Active:
    job: Job
    path: Path
    log: Path
    gpu: str
    process: subprocess.Popen
    current_mib: int = 0
    sampled_mib: int = 0
    peak_mib: int = 0
    epoch: int = 0
    host_current_kib: int = 0
    host_peak_kib: int = 0
    host_stop: bool = False

    def observe(self, card):
        self.current_mib = card["pids"].get(self.process.pid, 0)
        self.sampled_mib = max(self.sampled_mib, self.current_mib)
        self.peak_mib = max(self.peak_mib, self.sampled_mib)
        if self.job.mode == "formal":
            while (path := self.path / f"epoch_{self.epoch + 1:03d}.json").is_file():
                self.epoch += 1
                self.peak_mib = max(self.peak_mib, full_peak_mib(read_json(path)["memory"], self.sampled_mib))

        try:
            lines = Path(f"/proc/{self.process.pid}/status").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            return
        rss = {key: int(line.split()[1]) for line in lines
               if (key := line.partition(":")[0]) in ("VmRSS", "VmHWM")}
        self.host_current_kib = rss.get("VmRSS", 0)
        self.host_peak_kib = max(self.host_peak_kib, self.host_current_kib, rss.get("VmHWM", 0))

    def poll(self):
        if self.process.returncode is None:
            # Reap here to capture validation peaks even if the worker exits between samples.
            pid, status, usage = os.wait4(self.process.pid, os.WNOHANG)
            if pid:
                self.process.returncode = os.waitstatus_to_exitcode(status)
                self.host_peak_kib = max(self.host_peak_kib, usage.ru_maxrss)
        return self.process.returncode


class Stopped(Exception):
    pass


class Supervisor:
    def __init__(self, directory, lock):
        self.directory = directory
        self.lock = lock
        self.signal = None

    def on_signal(self, signum, _frame):
        self.signal = signal.Signals(signum).name

    def check_stop(self):
        if self.signal:
            raise Stopped(self.signal)
        for path in STOP_FILES:
            if path.is_file() and read_json(path).get("stop") is True:
                raise Stopped(str(path))

    def event(self, event, **fields):
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        if event != "sample":
            print(json.dumps(record, allow_nan=False), flush=True)

    def start_process(self, command, cwd, log, gpu, extra_env=None):
        self.check_stop()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu or "", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(map(str, (WORKSPACE_ROOT, SUITE_ROOT))))
        env.pop("SCHEME1_CUDA_SMOKE", None)
        env.update(extra_env or {})
        with log.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps({"cwd": str(cwd), "gpu_uuid": gpu, "command": command}) + "\n")
            stream.flush()
            # The worker keeps the suite lock until it exits even if the runner is killed.
            return subprocess.Popen(
                ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *command], cwd=cwd,
                env=env, pass_fds=(self.lock,), process_group=0, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
            )

    def finish_processes(self, processes):
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            self.event("joined", pid=process.pid, exit_code=process.wait())

    def check(self, name, arguments, *, gpu=None, extra_env=None):
        log = self.directory / f"{name}.log"
        while True:
            self.check_stop()
            cards = sample() if gpu else {}
            ram = host_ram()
            if ram.fits(HOST_PRESSURE_KIB) and (
                    not gpu or admission(cards[gpu], ram.fraction, 0, 0, 0, False, False, 0) == "admit"):
                break
            time.sleep(2)
        process = self.start_process([str(PYTHON), "-B", *arguments], SUITE_ROOT, log, gpu, extra_env)
        peak = 0
        try:
            while process.poll() is None:
                self.check_stop()
                if gpu:
                    cards = sample()
                    peak = max(peak, cards[gpu]["pids"].get(process.pid, 0))
                    if peak > SESSION_MIB:
                        raise RuntimeError(f"{name} exceeded the GPU residency budget")
                if host_ram().fraction >= HOST_RAM_LIMIT:
                    raise RuntimeError(f"{name} reached the host RAM limit")
                time.sleep(.5)
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}. See {log}")
        finally:
            if process.poll() is None:
                self.finish_processes([process])
        result = {"path": str(log), "exit_code": process.returncode, "peak_sampled_mib": peak}
        self.event("check", name=name, **result)
        return result

    def supervise(self, pending, footprints, usable, reason, demands=None, host_peaks=None):
        active, completed = [], []
        requeued = set()
        host_peaks = dict(host_peaks or dict.fromkeys(DATA_HASHES, HOST_PRESSURE_KIB))
        demands = demands or {}
        require_physical_fit = bool(demands)
        last_sample = 0.0
        try:
            while pending or active:
                self.check_stop()
                cards = sample()
                for worker in active:
                    worker.observe(cards[worker.gpu])
                    footprints[worker.job.kind] = max(footprints.get(worker.job.kind, 0), worker.peak_mib)
                    dataset = worker.job.dataset
                    host_peaks[dataset] = max(host_peaks[dataset], worker.host_peak_kib)
                for uuid, card in cards.items():
                    group = [w for w in active if w.gpu == uuid]
                    resident = sum(w.current_mib for w in group)
                    if resident > SESSION_MIB:
                        raise RuntimeError(f"GPU {uuid} reached {resident} MiB of session residency")
                    if sum(w.peak_mib for w in group) > SESSION_MIB:
                        raise RuntimeError(f"GPU {uuid} exceeded the combined measured residency budget")
                for worker in active.copy():
                    code = worker.poll()
                    if code is None:
                        continue
                    job, path = worker.job, worker.path
                    host_peaks[job.dataset] = max(host_peaks[job.dataset], worker.host_peak_kib)
                    if worker.host_stop and code in (-signal.SIGTERM, 130):
                        pending.append(job)
                        requeued.add(job)
                        active.remove(worker)
                        self.event("host_ram_requeued", job=job.row(), output=str(path), log=str(worker.log),
                                   pid=worker.process.pid, exit_code=code, host_peak_kib=worker.host_peak_kib)
                        continue
                    if code:
                        self.event("failed", job=worker.job.row(), output=str(worker.path), log=str(worker.log),
                                   exit_code=code, gpu_uuid=worker.gpu, full_peak_mib=worker.peak_mib,
                                   host_peak_kib=worker.host_peak_kib)
                        raise RuntimeError(f"{worker.job.row()} exited {code}. See {worker.log}")
                    if job.mode == "formal":
                        from .tournament import audit_row
                        run = audit_row(job.row())
                        if run.path != path:
                            raise RuntimeError(f"Audit selected {run.path} instead of the new attempt {path}")
                        evidence = {"trajectory_id": run.identity["trajectory_id"]}
                    else:
                        record = checked_smoke(job, path)
                        worker.peak_mib = full_peak_mib(record, worker.sampled_mib)
                        footprints[job.kind] = max(footprints[job.kind], worker.peak_mib)
                        evidence = record
                    if footprints[job.kind] > SESSION_MIB:
                        raise RuntimeError(f"{job.kind} measured above the session GPU limit")
                    evidence = {**evidence, "job": job.row(), "worker_mode": job.mode, "output": str(path),
                                "log": str(worker.log), "gpu_uuid": worker.gpu,
                                "sampled_peak_mib": worker.sampled_mib, "full_peak_mib": worker.peak_mib,
                                "host_peak_kib": worker.host_peak_kib}
                    completed.append(evidence)
                    self.event("completed", **evidence)
                    active.remove(worker)

                ram = host_ram()
                stopping_for_ram = any(w.host_stop for w in active)
                if active and ram.fraction >= HOST_RAM_LIMIT and not stopping_for_ram:
                    worker = active[-1]
                    worker.host_stop = stopping_for_ram = True
                    self.event("host_ram_shed", job=worker.job.row(), output=str(worker.path),
                               log=str(worker.log), gpu_uuid=worker.gpu, pid=worker.process.pid,
                               host_ram_fraction=ram.fraction, host_current_kib=worker.host_current_kib,
                               host_peak_kib=worker.host_peak_kib, reason="host RAM reached 90%")
                    worker.process.terminate()
                host_reserved = sum(max(0, host_peaks[w.job.dataset] - w.host_current_kib) for w in active)
                candidate, decisions = None, {}
                for uuid, card in cards.items():
                    group = [w for w in active if w.gpu == uuid]
                    current = sum(w.current_mib for w in group)
                    reserved = sum(max(w.current_mib, footprints[w.job.kind]) for w in group)
                    startup = any(not w.current_mib or not (w.path / "run_manifest.json").is_file()
                                  for w in group)
                    for job in pending:
                        physical_fit = require_physical_fit and (job.mode == "formal" or job in demands)
                        demand = max(footprints.get(job.kind, 0), demands.get(job, 0)) if (
                            job.mode == "formal" or physical_fit
                        ) else 0
                        if demand > SESSION_MIB:
                            raise RuntimeError(f"{job.kind} needs {demand} MiB under an {SESSION_MIB} MiB limit")
                        host_demand = host_peaks[job.dataset]
                        decision = admission(card, ram.fraction, current, reserved, demand, startup, bool(group),
                                             usable[uuid] if physical_fit else 0)
                        if decision == "admit" and (stopping_for_ram or not ram.fits(host_reserved + host_demand)):
                            decision = "host_ram_headroom"
                        decisions[uuid] = {"job": job.row(), "decision": decision, "session_mib": current,
                                           "reserved_mib": reserved, "candidate_mib": demand,
                                           "candidate_host_peak_kib": host_demand}
                        if decision == "admit":
                            candidate = job, uuid
                            break
                    if candidate:
                        break
                if candidate or time.monotonic() - last_sample >= 15:
                    self.event("sample", host_ram_fraction=ram.fraction, host_total_kib=ram.total_kib,
                               host_available_kib=ram.available_kib, host_reserved_kib=host_reserved,
                               host_pressure_kib=HOST_PRESSURE_KIB, host_peaks_kib=host_peaks,
                               pending=len(pending), decisions=decisions,
                               cards={uuid: {k: v for k, v in card.items() if k != "pids"}
                                      for uuid, card in cards.items()})
                    last_sample = time.monotonic()
                if candidate:
                    job, uuid = candidate
                    number, path, log = job.paths()
                    explanation = "retry after host RAM pressure at 90%" if job in requeued else reason
                    if job.mode != "formal" and job not in demands and not explanation:
                        explanation = "repeat bounded Stage 0 preflight"
                    if number > 1 and not explanation:
                        raise RuntimeError(f"Supply --attempt-reason for {path}")
                    if path.resolve() != path or log.resolve() != log:
                        raise ValueError(f"Noncanonical attempt path {path}")
                    log.parent.mkdir(parents=True, exist_ok=True)
                    for name in ("output", "model_para"):
                        (job.examples / name).mkdir(exist_ok=True)
                    proc = self.start_process(job.command(path, explanation if number > 1 else None),
                                              job.examples, log, uuid)
                    active.append(Active(job, path, log, uuid, proc))
                    pending.remove(job)
                    self.event("started", job=job.row(), mode=job.mode, output=str(path), log=str(log),
                               gpu_uuid=uuid, pid=proc.pid)
                    continue
                if pending or active:
                    time.sleep(1 if active else 5)
        finally:
            self.finish_processes([worker.process for worker in active])
        return completed


def checked_smoke(job, path):
    from .tournament import _current_sources

    if (path.resolve() != path or path.name != job.execution_stem or path.parent.parent != job.seed_path
            or not re.fullmatch(r"attempt[1-9][0-9]*", path.parent.name)):
        raise ValueError(f"Unregistered bounded Stage 0 output {path}")
    record = read_json(path / "preflight.json")
    manifest = read_json(path / "run_manifest.json")
    steps = 1 if job.mode == "smoke" else 200
    eval_rows = BATCH_SIZE if job.mode == "smoke" else ROWS[job.dataset, job.split_protocol][1]
    identity = {**{key: getattr(job, key) for key in ("dataset", "arm", "seed", "split_protocol")},
                "device": "cuda:0", "test_access_count": 0}
    config = {**identity, "stage": 0, "batch_size": BATCH_SIZE, "output": str(path),
              "smoke": job.mode == "smoke", "preflight_steps": None if job.mode == "smoke" else steps}
    counts = {"steps": steps, "rows": BATCH_SIZE * steps, "validation_rows": 2 * eval_rows}
    times = ("setup_seconds", "warmup_seconds", "train_seconds", "validation_seconds", "wall_seconds",
             "train_rows_per_second", "validation_rows_per_second", "metric_seconds", "logging_seconds")
    memory = ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "current_cuda_reserved_bytes",
              "nvml_process_bytes")
    if (record["mode"] != ("smoke" if job.mode == "smoke" else "benchmark")
            or any(record[key] != value for key, value in identity.items())
            or any(manifest[key] != value for key, value in config.items())
            or manifest["source_hashes"] != _current_sources(FAMILIES[job.arm])
            or any(type(record[key]) is not int or record[key] != value for key, value in counts.items())
            or not all(type(record[key]) in (int, float) and 0 < record[key] < math.inf for key in times)
            or not all(type(record[key]) is int and record[key] > 0 for key in memory)
            or record["peak_cuda_reserved_bytes"] < max(record["peak_cuda_allocated_bytes"],
                                                       record["current_cuda_reserved_bytes"])
            or not math.isclose(record["train_rows_per_second"], record["rows"] / record["train_seconds"])
            or not math.isclose(record["validation_rows_per_second"],
                                record["validation_rows"] / record["validation_seconds"])):
        raise ValueError(f"Invalid bounded Stage 0 record at {path}")
    return record


def checked_bounded_worker(job, entry, devices):
    path = Path(entry["output"])
    record = checked_smoke(job, path)
    uuid = entry["gpu_uuid"]
    log = path.parent.with_suffix(f".{job.execution_stem}.execution.log")
    sampled = entry["sampled_peak_mib"]
    if (uuid not in devices or entry["log"] != str(log) or log.resolve() != log
            or type(sampled) is not int or sampled < 0
            or type(entry["host_peak_kib"]) is not int or entry["host_peak_kib"] <= 0
            or any(entry[key] != value for key, value in record.items())):
        raise ValueError(f"Invalid bounded Stage 0 worker evidence at {path}")
    with log.open(encoding="utf-8") as stream:
        if json.loads(stream.readline())["gpu_uuid"] != uuid:
            raise ValueError(f"Bounded Stage 0 launch GPU differs at {path}")
    peak = full_peak_mib(record, sampled)
    if peak != entry["full_peak_mib"] or not 0 < peak <= SESSION_MIB:
        raise ValueError(f"Invalid bounded Stage 0 full-process residency at {path}")
    return record, peak


def bounded_summary(entries, devices):
    missing = set(jobs_for_stage(0))
    footprints, host_peaks, per_dataset = {}, {}, {}
    for entry in entries:
        job = Job(**entry["job"], mode=entry["worker_mode"])
        if job not in missing:
            raise ValueError(f"Unexpected or duplicate bounded Stage 0 job {job}")
        item, peak = checked_bounded_worker(job, entry, devices)
        missing.remove(job)
        footprints[job.kind] = max(footprints.get(job.kind, 0), peak)
        host_peaks[job.dataset] = max(host_peaks.get(job.dataset, 0), entry["host_peak_kib"])
        if job.mode == "bench":
            fit_rows, eval_rows = ROWS[job.dataset, job.split_protocol]
            epoch = (fit_rows / item["train_rows_per_second"] + 2 * eval_rows / item["validation_rows_per_second"]
                     + item["metric_seconds"] + item["logging_seconds"])
            per_dataset[job.dataset] = item["setup_seconds"] + epoch * 50
    if missing:
        raise ValueError("Stage 0 receipt lacks required benchmarks or CUDA smokes")
    serial = sum(per_dataset[job.dataset] for job in jobs_for_stage(1))
    return (
        {dataset: {arm: footprints[dataset, arm] for arm in FAMILIES} for dataset in DATA_HASHES},
        host_peaks,
        {"per_run_seconds_by_dataset": per_dataset, "serial_gpu_seconds": serial,
         "balanced_seconds": serial / len(devices),
         "assumptions": "Stage 0 primary rate applied to each same-dataset arm; "
                        "one worker per card for the balanced estimate."},
    )


def checked_preflight(evidence, fingerprint, cards):
    devices = evidence["devices"]
    if (evidence["status"] != "PASS" or evidence["source_id"] != fingerprint
            or evidence["test_access_count"] != 0 or evidence["python"] != str(PYTHON)
            or set(devices) != cards.keys()):
        raise ValueError("Stage 0 receipt source or device identity differs")
    for check in (evidence["cpu_pytest"], evidence["cuda_deterministic_pytest"]):
        if check["exit_code"] != 0 or not Path(check["path"]).is_file():
            raise ValueError("Stage 0 receipt lacks a passing pytest check")
    for uuid, device in devices.items():
        probe = device["probe"]
        lines = Path(probe["path"]).read_text().splitlines()
        measured = json.loads(lines[-1]) if len(lines) >= 2 else {}
        if (probe["exit_code"] != 0 or not measured or json.loads(lines[0])["gpu_uuid"] != uuid
                or {key: value for key, value in device.items() if key != "probe"} != measured
                or device["name"] != cards[uuid]["name"]
                or not 0 < device["usable_mib"] <= cards[uuid]["total_mib"]):
            raise ValueError(f"Invalid CUDA capacity evidence for {uuid}")
    footprints, host_peaks, eta = bounded_summary(evidence["bounded_workers"], devices)
    if (evidence["footprints_mib"] != footprints or evidence["host_peaks_kib"] != host_peaks
            or evidence["stage1_eta"] != eta):
        raise ValueError("Stage 0 footprint or timing summary differs from the bounded evidence")


CUDA_PROBE = """
import json
import torch

assert torch.cuda.is_available() and torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
print(json.dumps(dict(name=properties.name, usable_mib=properties.total_memory // 1024**2,
                      torch=torch.__version__, cuda=torch.version.cuda)))
"""


def preflight(sup, fingerprint, cards, ram, reason=None):
    cpu = sup.check("cpu-pytest", ["-m", "pytest", "-q", "-p", "no:cacheprovider",
                                   "common/tests", "scheme_1/tests"])
    devices = {}
    for uuid in cards:
        result = sup.check(f"cuda-probe-{uuid}", ["-c", CUDA_PROBE], gpu=uuid)
        device = json.loads(Path(result["path"]).read_text().splitlines()[-1])
        if device["name"] != cards[uuid]["name"] or not 0 < device["usable_mib"] <= cards[uuid]["total_mib"]:
            raise RuntimeError(f"Unexpected CUDA device identity for {uuid}: {device}")
        devices[uuid] = {**device, "probe": result}
    deterministic = sup.check("cuda-deterministic-pytest", [
        "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "scheme_1/tests/test_scheme_1.py::test_seed_reproducibility_and_eval_rng_isolation[cuda:0]",
    ], gpu=next(iter(devices)), extra_env={"SCHEME1_CUDA_SMOKE": "1"})
    if "1 passed" not in Path(deterministic["path"]).read_text():
        raise RuntimeError("The opt-in CUDA deterministic pytest did not report a passing case")

    footprints = {}
    pending = jobs_for_stage(0)
    bounded = []
    observed_peaks = {}
    inputs = {"source_id": fingerprint, "gpu_uuids": sorted(cards)}
    for directory in sorted(sup.directory.parent.glob("stage0-*")):
        metadata = directory / "preflight-inputs.json"
        events = directory / "events.jsonl"
        if not metadata.is_file() or read_json(metadata) != inputs or not events.is_file():
            continue
        for line in events.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            entry = json.loads(line)
            if entry["event"] == "failed":
                observed_peaks[entry["log"]] = entry["full_peak_mib"]
            if entry["event"] != "completed":
                continue
            job = Job(**entry["job"], mode=entry["worker_mode"])
            if job in pending:
                try:
                    _, peak = checked_bounded_worker(job, entry, devices)
                except RECEIPT_ERRORS:
                    continue
                footprints[job.kind] = max(footprints.get(job.kind, 0), peak)
                bounded.append(entry)
                pending.remove(job)
    write_json(sup.directory / "preflight-inputs.json", inputs)
    usable = {uuid: device["usable_mib"] for uuid, device in devices.items()}
    demands = {job: demand for job in pending if (demand := previous_oom(job, observed_peaks))}
    if demands:
        if not reason:
            raise RuntimeError("Supply --attempt-reason for a fresh Stage 0 attempt after CUDA OOM")
        sup.event("physical_fit_required", cuda_usable_mib=usable, measured_oom_demand_mib=[
            {**job.row(), "worker_mode": job.mode, "demand_mib": demand} for job, demand in demands.items()
        ])
    bounded.extend(sup.supervise(pending, footprints, usable, reason, demands))
    footprints, host_peaks, eta = bounded_summary(bounded, devices)
    receipt = {
        "status": "PASS", "source_id": fingerprint, "test_access_count": 0, "python": str(PYTHON),
        "cpu_pytest": cpu, "cuda_deterministic_pytest": deterministic, "devices": devices,
        "initial_host_ram_fraction": ram.fraction, "initial_cards": {
            uuid: {key: value for key, value in card.items() if key != "pids"} for uuid, card in cards.items()
        },
        "bounded_workers": bounded,
        "enforcement": {"current_gpu_memory_below": .85, "current_gpu_power_below": .85,
                        "current_host_ram_below": HOST_RAM_LIMIT, "host_pressure_kib": HOST_PRESSURE_KIB,
                        "session_pid_mib_per_gpu": SESSION_MIB,
                        "startup_resample": True, "events": str(sup.directory / "events.jsonl")},
        "footprints_mib": footprints, "host_peaks_kib": host_peaks, "stage1_eta": eta,
    }
    sup.check_stop()
    if source_id() != fingerprint:
        raise RuntimeError("Sources changed during Stage 0")
    write_json(sup.directory / PREFLIGHT.name, receipt)
    write_json(PREFLIGHT, receipt)


def formal_roster(sup, stage, reason):
    from .tournament import _load_routing, _panels, _receipt, audit_row

    jobs = jobs_for_stage(stage)
    previous = []
    if stage == 2:
        route = REPORT_ROOT / "stage_1_screening_summary.json"
        route = read_json(route) if route.is_file() else {}
        if route.get("status") != "ADVANCE":
            raise RuntimeError("Stage 2 requires the Stage 1 ADVANCE routing receipt")
        panels, issues = _panels(job.row() for job in jobs_for_stage(1))
        current, _, _ = _receipt(1, _load_routing(), panels, issues)
        if current["status"] != "ADVANCE":
            raise RuntimeError(f"Stage 2 requires current Stage 1 ADVANCE. Replay returned {current['status']}")
        if current != route:
            raise RuntimeError("Stage 1 ADVANCE receipt differs from the current replay")
        previous = [run for panel in panels.values() for run in panel.values()]
    pending, reused = [], []
    for job in jobs:
        try:
            run = audit_row(job.row())
        except ValueError as error:
            if job.reuse_stage1:
                sup.event("carry_forward_identity_mismatch", job=job.row(), error=str(error))
                if not reason:
                    raise RuntimeError("Stage 2 carry-forward requires an audited trajectory or reviewed --attempt-reason") from error
            if job.paths()[0] > 1 and not reason:
                raise RuntimeError(f"Supply --attempt-reason for a fresh attempt of {job.row()}") from error
            pending.append(job)
        else:
            reused.append({"job": job.row(), "path": str(run.path), "trajectory_id": run.identity["trajectory_id"],
                           "reused_stage1": run.reused_stage1})
    return pending, reused, previous


def stage2_eta(pending, previous, gpu_count):
    estimates = {}
    for dataset in DATA_HASHES:
        for arm in (PRIMARY, CONTROL, NO_CONDITION):
            target_fit, target_eval = ROWS[dataset, OFFICIAL]
            sizes = []
            for run in previous:
                if run.identity["dataset"] != dataset or run.identity["arm"] != (PRIMARY if arm == NO_CONDITION else arm):
                    continue
                old_fit, old_eval = ROWS[dataset, run.identity["split_protocol"]]
                seconds = 0.0
                for epoch in run.epochs:
                    times = epoch["timing"]
                    overhead = max(0, times["wall_seconds"] - times["train_seconds"] -
                                   times["eval_seconds"] - times["metric_seconds"])
                    seconds += (times["train_seconds"] * target_fit / old_fit
                                + (times["eval_seconds"] + times["metric_seconds"]) * target_eval / old_eval + overhead)
                sizes.append(seconds)
            estimates[dataset, arm] = statistics.mean(sizes)
    serial = sum(estimates[job.kind] for job in pending)
    return {"serial_gpu_seconds": serial, "balanced_seconds": serial / gpu_count,
            "assumptions": "Five-seed Stage 1 epoch timing, scaled to official row counts. "
                           "Primary timing estimates the no-condition arm."}


def formal_footprints(evidence, stage):
    primary = {(entry["job"]["dataset"], entry["worker_mode"]): entry["full_peak_mib"]
               for entry in evidence["bounded_workers"] if entry["job"]["arm"] == PRIMARY}
    footprints = {}
    for dataset, arms in evidence["footprints_mib"].items():
        bounded_protocol = HOLDOUT if dataset == "kuairand" else OFFICIAL
        bounded_rows = ROWS[dataset, bounded_protocol][1]
        target_rows = ROWS[dataset, OFFICIAL if stage == 2 else bounded_protocol][1]
        # The two float32 scores per validation row share a batched GPU allocation per pass.
        smoke_growth = max(primary[dataset, "bench"] - primary[dataset, "smoke"],
                           math.ceil((bounded_rows - BATCH_SIZE) * 8 / MIB))
        extra_rows_mib = math.ceil((target_rows - bounded_rows) * 8 / MIB)
        for arm, value in arms.items():
            footprints[dataset, arm] = value + (0 if arm == PRIMARY else smoke_growth) + extra_rows_mib
    return footprints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage0", "stage1", "stage2"))
    parser.add_argument("--attempt-reason", help="Recorded reason for a fresh attempt")
    args = parser.parse_args(argv)
    if Path(sys.executable).resolve() != PYTHON.resolve():
        parser.error(f"Use {PYTHON} -B")
    if args.attempt_reason is not None and not args.attempt_reason.strip():
        parser.error("--attempt-reason must be nonempty")
    stage = int(args.stage[-1])
    root = REPORT_ROOT / "dispatch"
    root.mkdir(parents=True, exist_ok=True)
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    handlers = {}
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = Path(tempfile.mkdtemp(prefix=f"stage{stage}-", dir=root))
        sup = Supervisor(directory, lock)
        handlers = {sig: signal.signal(sig, sup.on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
        receipt = {"stage": stage, "status": "COMPLETE", "events": str(directory / "events.jsonl")}
        try:
            sup.check_stop()
            fingerprint = source_id()
            cards, ram = sample(), host_ram()
            try:
                evidence = read_json(PREFLIGHT)
                checked_preflight(evidence, fingerprint, cards)
            except RECEIPT_ERRORS as error:
                if stage != 0:
                    raise RuntimeError(f"Complete reviewed Stage 0 for the current sources and GPUs: {error}") from error
                evidence = None
            if stage == 0:
                if evidence is None:
                    preflight(sup, fingerprint, cards, ram, args.attempt_reason)
                receipt["preflight"] = str(PREFLIGHT)
            else:
                pending, reused, previous = formal_roster(sup, stage, args.attempt_reason)
                receipt["audited_existing"] = reused
                receipt["queue"] = [job.row() for job in pending]
                receipt["eta"] = (evidence["stage1_eta"] if stage == 1 else
                                  stage2_eta(pending, previous, len(cards)))
                sup.event("queue", pending=len(pending), audited_existing=len(reused), eta=receipt["eta"])
                footprints = formal_footprints(evidence, stage)
                for item in reused:
                    for epoch in Path(item["path"]).glob("epoch_*.json"):
                        kind = item["job"]["dataset"], item["job"]["arm"]
                        footprints[kind] = max(footprints[kind], full_peak_mib(read_json(epoch)["memory"], 0))
                usable = {uuid: device["usable_mib"] for uuid, device in evidence["devices"].items()}
                registered = jobs_for_stage(1) + (jobs_for_stage(2) if stage == 2 else [])
                oom_by_kind = {}
                for job in registered:
                    if demand := previous_oom(job):
                        oom_by_kind[job.kind] = max(oom_by_kind.get(job.kind, 0), demand)
                if oom_by_kind:
                    sup.event("physical_fit_required", cuda_usable_mib=usable, measured_oom_demand_mib=[
                        {"dataset": dataset, "arm": arm, "demand_mib": demand}
                        for (dataset, arm), demand in oom_by_kind.items()
                    ])
                demands = {job: oom_by_kind.get(job.kind, 0) for job in pending} if oom_by_kind else None
                receipt["completed"] = sup.supervise(pending, footprints, usable, args.attempt_reason, demands,
                                                      evidence["host_peaks_kib"])
            sup.check_stop()
        except Stopped as error:
            receipt.update(status="USER_STOPPED", reason=str(error))
        except Exception as error:
            receipt.update(status="PAUSED", reason=str(error))
        write_json(directory / "dispatch.json", receipt)
        sup.event("closure", status=receipt["status"], reason=receipt.get("reason"), receipt=str(directory))
        return {"COMPLETE": 0, "USER_STOPPED": 130, "PAUSED": 1}[receipt["status"]]
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
