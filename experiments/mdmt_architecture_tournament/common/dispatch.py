"""Supervise one reviewed Scheme 3 stage in the runner's foreground."""

import argparse
import csv
from dataclasses import dataclass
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
import tempfile
import time

from . import tournament
from .config import (
    BATCH_SIZE, CALIBRATION_BATCH, CONTROL, DATA_HASHES, DATA_MANIFEST, EMA_RHO, EPOCHS, HOLDOUT,
    NO_BRIDGE, OFFICIAL, ORIGINAL_ROOT, PAIR_K, PRIMARY, REPORT_ROOT, SEEDS, SUITE_ROOT,
    WORKSPACE_ROOT,
)
from .tournament import MIB, SESSION_MIB, full_peak_mib

PYTHON = Path("/home_new/xzf/envs/scheme3_20261214/phase0-3-env/bin/python")
EXAMPLES = SUITE_ROOT / "scheme_3/examples"
STOP_FILES = tuple(root / "experiments" / SUITE_ROOT.name / "tournament/STOP.json"
                   for root in (ORIGINAL_ROOT, WORKSPACE_ROOT))
RAM_LIMIT = .90
CUDA_OOM = re.compile(r"CUDA.{0,50}out of memory", re.IGNORECASE)
FIRST_UPDATE = b"SCHEME3_FIRST_UPDATE_COMPLETE"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Job:
    row: dict
    mode: str = "formal"

    @property
    def kind(self):
        return self.row["dataset"], self.row["arm"]

    @property
    def seed_path(self):
        return tournament._row_parent(self.row)

    @property
    def stem(self):
        return {"formal": "formal", "smoke": "stage0_smoke", "benchmark": "stage0_bench"}[self.mode]

    def paths(self):
        stem = self.stem
        latest = 0
        for path in self.seed_path.glob("attempt*"):
            if match := re.fullmatch(rf"attempt([1-9][0-9]*)\.{stem}\.execution\.log", path.name):
                latest = max(latest, int(match[1]))
            elif match := re.fullmatch(r"attempt([1-9][0-9]*)", path.name):
                if self.mode == "formal":
                    children = list(path.iterdir()) if path.is_dir() and not path.is_symlink() else []
                    used = not children or any(item.name not in ("stage0_smoke", "stage0_bench")
                                               or item.is_symlink() or not item.is_dir() for item in children)
                else:
                    used = (path / stem).exists()
                if used:
                    latest = max(latest, int(match[1]))
        attempt = self.seed_path / f"attempt{latest + 1}"
        return latest + 1, attempt if self.mode == "formal" else attempt / stem, attempt.with_suffix(
            f".{stem}.execution.log"
        )

    def command(self, path, reason=None):
        command = [
            str(PYTHON), "-B", "train.py", "--dataset", self.row["dataset"], "--arm", self.row["arm"],
            "--stage", str(self.row["stage"]), "--seed", str(self.row["seed"]), "--device", "cuda:0",
            "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE), "--lr", "1e-3", "--ema-rho", str(EMA_RHO),
            "--precision", "fp32", "--disable-amp", "--disable-tf32", "--pair-k", str(PAIR_K),
            "--calibration-batch", str(CALIBRATION_BATCH), "--data-manifest", str(DATA_MANIFEST), "--output", str(path),
        ]
        if self.mode == "smoke":
            command.append("--smoke")
        elif self.mode == "benchmark":
            command.extend(("--preflight-steps", "200"))
        if reason:
            command.extend(("--attempt-reason", reason))
        return command


def stage0_jobs():
    return [Job(dict(dataset=dataset, arm=arm, stage=0, seed=SEEDS[0], import_shared=False,
                     split_protocol=HOLDOUT if dataset == "kuairand" else OFFICIAL), mode)
            for mode, arms in (("smoke", (PRIMARY, CONTROL, NO_BRIDGE)), ("benchmark", (PRIMARY,)))
            for dataset in DATA_HASHES for arm in arms]


@dataclass(frozen=True)
class HostRAM:
    total_kib: int
    available_kib: int

    @property
    def fraction(self):
        return 1 - self.available_kib / self.total_kib

    def can_start(self):
        return self.fraction < RAM_LIMIT


def host_ram():
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return HostRAM(int(memory["MemTotal"].split()[0]), int(memory["MemAvailable"].split()[0]))


def sample():
    def query(group, fields):
        raw = subprocess.check_output(
            ["nvidia-smi", f"--query-{group}={fields}", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return csv.reader(raw.splitlines(), skipinitialspace=True)

    cards = {}
    for uuid, name, used, total, free, power, limit in query(
        "gpu", "uuid,name,memory.used,memory.total,memory.free,power.draw,power.limit",
    ):
        if not name.endswith("RTX 3090"):
            continue
        used, total, free, power, limit = int(used), int(total), int(free), float(power), float(limit)
        if not (0 <= used <= total and 0 <= free <= total and total > 0
                and 0 <= power < math.inf and 0 < limit < math.inf):
            raise RuntimeError(f"Invalid GPU telemetry for {uuid}")
        cards[uuid] = dict(used_mib=used, total_mib=total, free_mib=free,
                           power_w=power, limit_w=limit, pids={})
    if not cards:
        raise RuntimeError("nvidia-smi found no RTX 3090")
    for uuid, pid, used in query("compute-apps", "gpu_uuid,pid,used_gpu_memory"):
        if uuid in cards:
            cards[uuid]["pids"][int(pid)] = int(used)
    return cards, host_ram()


def admission(card, ram, resident, reserved, demand, *, active=False, starting=False, cuda_total_mib=None):
    if not ram.can_start():
        return "host_ram"
    if card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        return "current_gpu_memory_or_power"
    if starting or (not demand and active):
        return "startup_or_calibration"
    if resident >= SESSION_MIB or max(resident, reserved) + demand > SESSION_MIB:
        return "session_gpu_memory"
    if cuda_total_mib is not None and demand > min(card["free_mib"], cuda_total_mib - card["used_mib"]):
        return "physical_gpu_memory"
    return "admit"


def oom_demand_mib(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    if not (error := CUDA_OOM.search(text)):
        return 0
    scale = {"kib": 1 / 1024, "mib": 1, "gib": 1024}
    sizes = re.findall(r"(?:this process has|tried to allocate) ([\d.]+) (KiB|MiB|GiB)",
                       text[error.start():], re.IGNORECASE)
    return max(1, math.ceil(sum(float(size) * scale[unit.lower()] for size, unit in sizes)))


@dataclass
class Active:
    job: Job
    path: Path
    log: Path
    gpu: str
    process: subprocess.Popen
    resident: int = 0
    peak: int = 0
    epoch: int = 0
    allocated: bool = False

    def check_allocation(self):
        if self.job.mode == "formal" and not self.allocated and self.log.is_file():
            with self.log.open("rb") as stream:
                self.allocated = any(line.rstrip() == FIRST_UPDATE for line in stream)

    def observe(self, card):
        self.resident = card["pids"].get(self.process.pid, 0)
        self.peak = max(self.peak, self.resident)
        if self.job.mode == "formal":
            while (path := self.path / f"epoch_{self.epoch + 1:03d}.json").is_file():
                self.peak = max(self.peak, full_peak_mib(read_json(path)["memory"]))
                self.epoch += 1


class Stopped(Exception):
    pass


class Supervisor:
    def __init__(self, directory, lock):
        self.directory = directory
        self.lock = lock
        self.signal = None
        self.completed = []

    def on_signal(self, signum, _frame):
        self.signal = signal.Signals(signum).name

    def check_stop(self):
        if self.signal:
            raise Stopped(self.signal)
        for path in STOP_FILES:
            if path.is_file() and read_json(path).get("stop") is True:
                raise Stopped(str(path))

    def event(self, event, **fields):
        line = json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields})
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        if event != "sample":
            print(line, flush=True)

    def start(self, command, cwd, log, gpu=None):
        self.check_stop()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu or "", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(map(str, (SUITE_ROOT, WORKSPACE_ROOT))))
        with log.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(cwd=str(cwd), gpu_uuid=gpu, command=command)) + "\n")
            stream.flush()
            # Child holds the dispatch lock until exit and receives TERM if the supervisor dies.
            return subprocess.Popen(
                ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *command], cwd=cwd, env=env,
                pass_fds=(self.lock,), process_group=0, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
            )

    def join(self, processes):
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            self.event("joined", pid=process.pid, exit_code=process.wait())

    def check(self, name, args, gpu=None):
        log = self.directory / f"{name}.log"
        while True:
            self.check_stop()
            cards, ram = sample() if gpu else ({}, host_ram())
            ready = admission(cards[gpu], ram, 0, 0, 0) == "admit" if gpu else ram.can_start()
            if ready:
                break
            time.sleep(2)
        proc = self.start([str(PYTHON), "-B", *args], SUITE_ROOT, log, gpu)
        try:
            while proc.poll() is None:
                self.check_stop()
                cards, ram = sample() if gpu else ({}, host_ram())
                if ram.fraction >= RAM_LIMIT or (gpu and cards[gpu]["pids"].get(proc.pid, 0) > SESSION_MIB):
                    raise RuntimeError(f"{name} reached a session resource limit")
                time.sleep(.5)
            if proc.returncode:
                raise RuntimeError(f"{name} exited {proc.returncode}. See {log}")
        finally:
            if proc.poll() is None:
                self.join([proc])
        self.event("check", name=name, log=str(log))
        return log

    def cuda_probe(self, uuid):
        log = self.check(f"cuda-probe-{uuid}", ["-c", (
            "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; "
            "free, total = torch.cuda.mem_get_info(0); "
            "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); "
            "print('CUDA_MEMORY', free, total)"
        )], gpu=uuid)
        line = next(line for line in log.read_text().splitlines() if line.startswith("CUDA_MEMORY "))
        _, free, total = line.split()
        if not 0 < int(free) <= int(total):
            raise RuntimeError(f"Invalid CUDA usable memory measurement for {uuid}")
        return int(total) // MIB

    def supervise(self, pending, footprints, reason):
        oom_demands = {}
        for job in pending:
            demand = max((oom_demand_mib(log) for log in job.seed_path.glob(f"attempt*.{job.stem}.execution.log")),
                         default=0)
            if demand:
                if not reason:
                    raise RuntimeError(f"Review the CUDA OOM at {job.seed_path} and supply --attempt-reason")
                oom_demands[job.seed_path, job.mode] = demand
                self.event("oom_retry", row=job.row, mode=job.mode, measured_demand_mib=demand, reason=reason)
        for job in pending:
            demand = max(oom_demands.get((job.seed_path, job.mode), 0), footprints.get(job.kind, 0))
            if demand > SESSION_MIB:
                raise RuntimeError(f"{job.kind} measured above the {SESSION_MIB} MiB budget")
        cuda_limits = {}
        active = []
        last_sample = 0.0
        try:
            while pending or active:
                self.check_stop()
                for worker in active:
                    worker.check_allocation()
                cards, ram = sample()
                if active and ram.fraction >= RAM_LIMIT:
                    raise RuntimeError("Active workers reached the host RAM limit")
                for worker in active:
                    worker.observe(cards[worker.gpu])
                    footprints[worker.job.kind] = max(footprints.get(worker.job.kind, 0), worker.peak)
                    if worker.peak > SESSION_MIB:
                        raise RuntimeError(f"{worker.path} reached {worker.peak} MiB of worker residency")
                for uuid in cards:
                    total = sum(worker.resident for worker in active if worker.gpu == uuid)
                    if total > SESSION_MIB:
                        raise RuntimeError(f"GPU {uuid} reached {total} MiB of session residency")

                finished = False
                for worker in active.copy():
                    code = worker.process.poll()
                    if code is None:
                        continue
                    if code:
                        self.check_stop()
                        self.event("failed", row=worker.job.row, path=str(worker.path), log=str(worker.log),
                                   gpu_uuid=worker.gpu, peak_mib=worker.peak, exit_code=code,
                                   cuda_oom_demand_mib=oom_demand_mib(worker.log))
                        raise RuntimeError(f"{worker.path} exited {code}. See {worker.log}")
                    if worker.job.mode == "formal":
                        run = tournament.audit_row(worker.job.row)
                        audited_path = run.path
                    else:
                        record = tournament._preflight_record(*worker.job.kind, worker.job.mode)
                        audited_path = Path(record["path"])
                        worker.peak = max(worker.peak, full_peak_mib(record))
                        if worker.peak > SESSION_MIB:
                            raise RuntimeError(f"{worker.path} reached {worker.peak} MiB of worker residency")
                    if audited_path != worker.path:
                        raise RuntimeError(f"Audit selected {audited_path} instead of {worker.path}")
                    receipt = dict(row=worker.job.row, mode=worker.job.mode, path=str(worker.path),
                                   log=str(worker.log), gpu_uuid=worker.gpu, peak_mib=worker.peak)
                    self.event("completed", **receipt)
                    self.completed.append(receipt)
                    active.remove(worker)
                    finished = True
                if finished:
                    continue

                candidate, decisions = None, {}
                for uuid, card in cards.items():
                    group = [worker for worker in active if worker.gpu == uuid]
                    resident = sum(worker.resident for worker in group)
                    reserved = sum(footprints[worker.job.kind] for worker in group)
                    starting = any(not worker.resident or not worker.allocated
                                   for worker in group)
                    # A Stage 0 mode calibrates in isolation before any formal admission uses its footprint.
                    for job in pending:
                        demand = oom_demands.get((job.seed_path, job.mode), 0)
                        if job.mode == "formal":
                            demand = max(demand, footprints[job.kind])
                        if demand > SESSION_MIB:
                            raise RuntimeError(f"{job.kind} measured above the {SESSION_MIB} MiB budget")
                        decision = admission(card, ram, resident, reserved, demand,
                                             active=bool(group), starting=starting,
                                             cuda_total_mib=cuda_limits.get(uuid) if oom_demands else None)
                        decisions[uuid] = dict(decision=decision, resident_mib=resident,
                                               reserved_mib=reserved, candidate_mib=demand)
                        if decision == "admit":
                            candidate = job, uuid
                            break
                    if candidate:
                        break
                if candidate or time.monotonic() - last_sample >= 15:
                    self.event("sample", host_ram_fraction=ram.fraction, pending=len(pending), decisions=decisions,
                               cards={uuid: {k: v for k, v in card.items() if k != "pids"}
                                      for uuid, card in cards.items()})
                    last_sample = time.monotonic()
                if candidate:
                    job, uuid = candidate
                    if (oom_demands or job.mode != "formal") and uuid not in cuda_limits:
                        cuda_limits[uuid] = self.cuda_probe(uuid)
                        continue
                    number, path, log = job.paths()
                    explanation = reason
                    if job.mode != "formal" and not reason:
                        explanation = "repeat bounded Stage 0 preflight"
                    if number > 1 and not explanation:
                        raise RuntimeError(f"Supply --attempt-reason for {path}")
                    if path.resolve() != path or log.resolve() != log:
                        raise ValueError(f"Noncanonical attempt path {path}")
                    log.parent.mkdir(parents=True, exist_ok=True)
                    for directory in ("output", "model_para"):
                        (EXAMPLES / directory).mkdir(exist_ok=True)
                    process = self.start(job.command(path, explanation if number > 1 else None), EXAMPLES, log, uuid)
                    active.append(Active(job, path, log, uuid, process))
                    pending.remove(job)
                    self.event("started", row=job.row, mode=job.mode, path=str(path), log=str(log),
                               gpu_uuid=uuid, pid=process.pid)
                elif pending or active:
                    time.sleep(1 if active else 5)
        finally:
            self.join([worker.process for worker in active])
        return self.completed


def stage0(supervisor, reason):
    pending = []
    for job in stage0_jobs():
        try:
            record = tournament._preflight_record(*job.kind, job.mode)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            pending.append(job)
        else:
            if full_peak_mib(record) > SESSION_MIB:
                raise RuntimeError(f"{record['path']} measured above the {SESSION_MIB} MiB budget")
            supervisor.event("audited_existing", row=job.row, mode=job.mode, path=record["path"])
    return supervisor.supervise(pending, {}, reason)


def audited_preflight():
    # The tournament owns the bounded-record audit, benchmark estimates and READY decision.
    path = REPORT_ROOT / "stage_0_preflight.json"
    if tournament.main(["--stage", "0"]):
        raise RuntimeError(f"Stage 0 preflight is incomplete. See {path}")
    return read_json(path)


def blocked_preflight(reason):
    return dict(stage=0, scheme="scheme_3", status="BLOCKED_PREFLIGHT", execution_status="INCOMPLETE",
                issues=[{"mode": "dispatch", "details": reason}])


def formal_queue(stage, matrix, footprints, reason):
    stage1_receipt = None
    previous, by_path = {}, {}
    if stage == 2:
        _, stage1_receipt = tournament._stage1_advance()
        replayed, _, _ = tournament.replay(1, matrix, tournament._load_routing())
        if replayed["status"] != "ADVANCE":
            raise RuntimeError("Stage 2 requires a complete current Stage 1 replay")
        tournament._match_stage1_runs(stage1_receipt, replayed)
        previous = {(row["dataset"], row["arm"], row["seed"]): row for row in matrix["stage1"]}
        by_path = {item["path"]: item for item in stage1_receipt["runs"]}
    pending, reused = [], []
    for row in matrix[f"stage{stage}"]:
        if row["import_shared"]:
            continue
        job = Job(row)
        if row["reuse_stage1"]:
            run = tournament._carry(tournament.audit_row(previous[(*job.kind, row["seed"])]), row)
            registered = by_path.get(str(run.path), {})
            if (registered.get("trajectory_id") != run.identity["trajectory_id"]
                or registered.get("artifact_hashes") != run.artifact_hashes):
                raise RuntimeError(f"Carry-forward differs from the Stage 1 ADVANCE receipt at {run.path}")
        else:
            try:
                run = tournament.audit_row(row)
            except ValueError as error:
                if job.paths()[0] > 1 and not reason:
                    raise RuntimeError(f"Supply --attempt-reason for a fresh attempt of {row}") from error
                pending.append(job)
                continue
        footprints[job.kind] = max(footprints[job.kind], *(full_peak_mib(epoch["memory"]) for epoch in run.epochs))
        reused.append(dict(row=row, path=str(run.path), trajectory_id=run.identity["trajectory_id"],
                           reused_stage1=run.reused_stage1))
    return pending, reused, stage1_receipt


def stage2_queue_estimate(pending, stage1_runs):
    measured = {(run["dataset"], run["arm"], run["seed"]): run for run in stage1_runs}
    by_dataset = {dataset: {"stage2_new_gpu_seconds": 0.0} for dataset in DATA_HASHES}
    runs = []
    for job in pending:
        dataset, arm = job.kind
        seed = job.row["seed"]
        source_arm = PRIMARY if arm == NO_BRIDGE else arm
        source = measured[dataset, source_arm, seed]
        timing = source["timing"]
        target = tournament._bundle(dataset, job.row["split_protocol"])
        seconds = (
            timing["train_seconds"] * len(target.fit.indices) / timing["fit_rows"]
            + timing["validation_seconds"] * len(target.evaluation.indices) / timing["eval_rows"]
            + timing["overhead_seconds"]
        )
        by_dataset[dataset]["stage2_new_gpu_seconds"] += seconds
        runs.append(dict(dataset=dataset, arm=arm, seed=seed, source_arm=source_arm,
                         source_trajectory_id=source["trajectory_id"], gpu_seconds=seconds))
    serial = sum(run["gpu_seconds"] for run in runs)
    return dict(source_stage=1, by_dataset=by_dataset, runs=runs, stage2_new_gpu_seconds=serial,
                balanced_two_gpu_wall_seconds=serial / 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("stage0", "stage1", "stage2"))
    parser.add_argument("--attempt-reason", help="Recorded reason for a fresh attempt")
    args = parser.parse_args(argv)
    if Path(sys.prefix) != PYTHON.parent.parent:
        parser.error(f"Use {PYTHON} -B")
    if args.attempt_reason is not None and not args.attempt_reason.strip():
        parser.error("--attempt-reason must be nonempty")
    stage = int(args.stage[-1])
    root = REPORT_ROOT / "dispatch"
    if root.resolve() != root:
        parser.error(f"Noncanonical dispatch root {root}")
    root.mkdir(parents=True, exist_ok=True)
    lock = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    handlers = {}
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Scheme 3 dispatch is already active\n")
        directory = Path(tempfile.mkdtemp(prefix=f"stage{stage}-", dir=root))
        supervisor = Supervisor(directory, lock)
        handlers = {sig: signal.signal(sig, supervisor.on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
        receipt = dict(stage=stage, status="COMPLETE", events=str(directory / "events.jsonl"))
        preflight = None
        preflight_path = REPORT_ROOT / "stage_0_preflight.json"
        if stage == 0:
            tournament._write_json(preflight_path, blocked_preflight(f"Stage 0 dispatch in progress at {directory}"))
        try:
            supervisor.check_stop()
            if stage == 0:
                source_id = tournament._cpu_preflight_source_id()
                log = supervisor.check("cpu-pytest", [
                    "-m", "pytest", "-q", "-p", "no:cacheprovider", "common/tests", "scheme_3/tests",
                ])
                if source_id != tournament._cpu_preflight_source_id():
                    raise RuntimeError("Stage 0 CPU suite source changed during execution")
                receipt["cpu_pytest"] = dict(status="PASS", source_id=source_id,
                                             log_sha256=tournament._evidence_sha256(log))
                receipt["completed"] = stage0(supervisor, args.attempt_reason)
                supervisor.check_stop()
                preflight = tournament.preflight(tournament.load_matrix(), tournament._load_routing(),
                                                 current_dispatch=(directory, receipt))
                if preflight["status"] != "READY":
                    raise RuntimeError(f"Stage 0 preflight is incomplete. See {preflight_path}")
            else:
                evidence = audited_preflight()
                peaks = {(record["dataset"], record["arm"], record["mode"]): full_peak_mib(record)
                         for record in evidence["records"]}
                # The full-split primary benchmark covers validation memory missing from each smoke.
                footprints = {(dataset, arm): max(peaks[dataset, arm, "smoke"],
                                                  peaks[dataset, PRIMARY, "benchmark"])
                              for dataset in DATA_HASHES for arm in (PRIMARY, CONTROL, NO_BRIDGE)}
                pending, reused, stage1_receipt = formal_queue(
                    stage, tournament.load_matrix(), footprints, args.attempt_reason,
                )
                estimate = (stage2_queue_estimate(pending, stage1_receipt["runs"]) if stage == 2
                            else evidence["queue_estimate"])
                receipt.update(queue=[job.row for job in pending], audited_existing=reused,
                               queue_estimate=estimate)
                supervisor.event("queue", stage=stage, pending=len(pending), audited_existing=len(reused),
                                 queue_estimate=estimate)
                receipt["completed"] = supervisor.supervise(pending, footprints, args.attempt_reason)
            supervisor.check_stop()
        except Stopped as error:
            receipt.update(status="USER_STOPPED", reason=str(error), completed=supervisor.completed)
        except (Exception, SystemExit) as error:
            receipt.update(status="PAUSED", reason=str(error), completed=supervisor.completed)
        if stage == 0:
            if preflight is None or (preflight["status"] == "READY" and receipt["status"] != "COMPLETE"):
                preflight = blocked_preflight(receipt["reason"])
            receipt["preflight"] = preflight
        tournament._write_json(directory / "dispatch.json", receipt)
        if stage == 0:
            tournament._write_json(preflight_path, preflight)
        supervisor.event("closure", status=receipt["status"], reason=receipt.get("reason"), receipt=str(directory))
        return {"COMPLETE": 0, "USER_STOPPED": 130, "PAUSED": 1}[receipt["status"]]
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
