"""Supervise the 28 reviewed Round 9 Phase A Validation trajectories in the foreground."""

import argparse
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
from uuid import uuid4

from . import provenance as p

from experiments.direction_a_phase1_20261208.dispatch import cuda_usable_mib
from experiments.kuairand_step2_20261207.dispatch import sample

# Direction A prepends its own checkout again during import.
p.prioritize_dependency()

RUNS = p.REPORT / "runs"
EVENTS = RUNS / "dispatch.events.jsonl"
EXAMPLES = p.HERE / "examples"
ROSTER = p.ROSTER
MIB, BUDGET = 1024 ** 2, 8192
CALIBRATION_EPOCH = 4
COMPLETION_ROW_FIELDS = {"training_seconds", "best_epoch", "selected"}
CONTROL_ROOTS = (p.REPO, Path("/home/xzf/Code/phase0-3_tvg_rm_20261116"))
STOP_MARKERS = tuple(
    root / directory / marker
    for root in CONTROL_ROOTS
    for directory in (Path("."), Path("artifacts") / p.HERE.name, p.REPORT.relative_to(p.REPO),
                      Path("research_reports") / p.HERE.name, p.HERE.relative_to(p.REPO),
                      p.INSTANCE.relative_to(p.REPO), p.ROUND.relative_to(p.REPO),
                      (p.ROUND / "artifacts").relative_to(p.REPO))
    for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
)


@dataclass
class Worker:
    dataset: str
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
    calibration_receipt: dict | None = None
    calibrated: bool = False
    release: str | None = None

    @property
    def key(self):
        return self.dataset, self.arm, self.seed

    @property
    def calibration_key(self):
        return calibration_key(self.key, self.gpu)

    @property
    def full_peak_mib(self):
        return self.sampled_peak_mib + self.growth_mib

    def record(self):
        return dict(dataset=self.dataset, arm=self.arm, seed=self.seed, attempt=self.path.name,
                    memory_class=self.calibration_key[1], gpu_uuid=self.gpu, pid=self.proc.pid,
                    current_mib=self.current_mib, sampled_peak_mib=self.sampled_peak_mib,
                    peak_mib=self.full_peak_mib, allocator_growth_mib=self.growth_mib, observed_epochs=self.last_epoch)


def calibration_key(key, uuid):
    dataset, arm, _ = key
    return dataset, p.memory_class(dataset, arm), uuid


def event(session_id, kind, **fields):
    line = json.dumps(dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                           session_id=session_id, event=kind, stage_status=p.STAGE_STATUS,
                           stage_label=p.STAGE_LABEL, **fields), allow_nan=False)
    with EVENTS.open("a") as stream:
        stream.write(line + "\n")
    if kind != "sample":
        print(line, flush=True)


def command(dataset, arm, seed, output):
    p.require((dataset, arm, seed) in ROSTER, f"Unregistered trajectory: {dataset}/{arm}/s{seed}")
    config = p.arm_config(dataset, arm)
    return [
        str(p.PYTHON), "-B", "train.py", "--dataset", dataset, "--arm", arm, "--model", p.MODEL_BY_ARM[arm],
        "--seed", str(seed), "--device", "cuda:0", "--data-root", str(p.INPUT_ROOT), "--output", str(output),
        "--reference-manifest", str(p.REFERENCE_MANIFEST), "--epochs", str(config["epochs"]),
        "--batch-size", str(config["batch_size"]), "--eval-batch-size", str(config["eval_batch_size"]),
        "--lr", str(config["lr"]), "--weight-decay", str(config["weight_decay"]),
        "--dropout", str(config["dropout"]),
    ]


def launch(key, uuid, lock, probe, decision):
    dataset, arm, seed = key
    directory = RUNS / dataset / arm / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [int(match[1]) for path in directory.iterdir()
               if (match := re.fullmatch(r"attempt(\d+)(?:\.execution\.log)?", path.name))]
    path = directory / f"attempt{max(numbers, default=0) + 1}"
    cmd = command(*key, path)
    with (directory / (path.name + ".execution.log")).open("x") as stream:
        stream.write(json.dumps(dict(dataset=dataset, arm=arm, seed=seed, gpu_uuid=uuid, cmd=cmd,
                                     stage_status=p.STAGE_STATUS, stage_label=p.STAGE_LABEL)) + "\n")
        stream.flush()
        # The inherited lock also protects the worker's graceful cleanup on parent death.
        proc = subprocess.Popen(
            ["/usr/bin/setpriv", "--pdeathsig", "TERM", "--", *cmd], cwd=EXAMPLES,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                     PYTHONPATH=os.pathsep.join(p.PATH_PREFIX)),
            pass_fds=(lock,), process_group=0, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT,
        )
    return Worker(*key, path, uuid, proc, probe, decision["candidate_mib"], decision["physical_headroom_mib"])


def allocator_growth_mib(resources):
    reserved, peak = resources["cuda_reserved_bytes"], resources["peak_cuda_reserved_bytes"]
    p.require(type(reserved) is type(peak) is int and 0 < reserved <= peak, "Invalid allocator residency receipt")
    return (peak - reserved + MIB - 1) // MIB


def verified_worker_manifest(path, dataset, arm, seed, gpu, pid, document, code_hash, sources):
    from .build_tables import verify_manifest

    raw = (path / "run_manifest.json").read_bytes()
    manifest = json.loads(raw)
    verify_manifest(manifest, path, dataset, arm, seed, document, code_hash, sources)
    p.require(type(pid) is int and pid > 0 and manifest["pid"] == pid and manifest["stop_after_epoch"] is None
              and manifest["cuda_visible_devices"] == gpu
              and manifest["device_uuid"].removeprefix("GPU-") == gpu.removeprefix("GPU-")
              and manifest["device"] == "cuda:0",
              f"Calibration PID or GPU identity differs: {path}")
    return manifest, hashlib.sha256(raw).hexdigest()


def verify_calibration(path, dataset, arm, seed, gpu, pid, document, code_hash, sources):
    """Authenticate the isolated worker's complete E1–E4 training and Validation receipts."""
    from .build_tables import verify_epoch_payload

    manifest, manifest_hash = verified_worker_manifest(path, dataset, arm, seed, gpu, pid, document, code_hash, sources)
    hashes, growth = {"run_manifest.json": manifest_hash}, 0
    wd_record = document["references"][p.WD][str(seed)] if dataset == p.KUAI else None
    order_hashes = p.expected_orders(document, dataset, arm, seed)
    for epoch in range(1, CALIBRATION_EPOCH + 1):
        name = f"epoch_{epoch:03d}.json"
        payload = p.read_json(path / name)
        verified_rows = verify_epoch_payload(payload, epoch, order_hashes[epoch - 1], manifest, wd_record)
        p.require(tuple(verified_rows) == p.READOUTS, f"Calibration readouts differ: {path / name}")
        resources = payload["resources"]
        reserved, peak_reserved = resources["cuda_reserved_bytes"], resources["peak_cuda_reserved_bytes"]
        growth = max(growth, allocator_growth_mib(resources))
        # Completion annotates each row with the final selection and total training time.
        rows = [{key: value for key, value in row.items() if key not in COMPLETION_ROW_FIELDS}
                for row in payload["rows"]]
        hashes[name] = p.digest(dict(payload, rows=rows))
    return dict(calibration_files=hashes, e4_reserved_bytes=reserved, e4_peak_reserved_bytes=peak_reserved,
                allocator_growth_mib=growth)


def observe(worker, cards, group, peaks, session_id, code_hash, document, sources, sample_started_ns):
    resident = cards[worker.gpu]["pids"].get(worker.proc.pid)
    worker.current_mib = resident if type(resident) is int and resident > 0 else 0
    worker.sampled_peak_mib = max(worker.sampled_peak_mib, worker.current_mib)
    for epoch in range(worker.last_epoch + 1, len(p.EPOCHS) + 1):
        path = worker.path / f"epoch_{epoch:03d}.json"
        if not path.is_file():
            break
        worker.growth_mib = max(worker.growth_mib, allocator_growth_mib(p.read_json(path)["resources"]))
        worker.last_epoch = epoch
    key = worker.calibration_key
    if worker.probe and worker.last_epoch >= CALIBRATION_EPOCH and not worker.calibrated:
        p.require(len(group) == 1 and group[0] is worker, f"Calibration worker shared its GPU: {worker.path}")
        if worker.calibration_receipt is None:
            verified = verify_calibration(
                worker.path, *worker.key, worker.gpu, worker.proc.pid, document, code_hash, sources,
            )
            worker.calibration_receipt = dict(**verified, discovered_ns=time.monotonic_ns())
            event(session_id, "calibration_ready", code_hash=code_hash, receipt=worker.calibration_receipt,
                  **worker.record())
            return
        receipt = worker.calibration_receipt
        if (sample_started_ns <= receipt["discovered_ns"] or not worker.current_mib
                or worker.current_mib * MIB < receipt["e4_reserved_bytes"] or worker.proc.poll() is not None):
            return
        growth = receipt["allocator_growth_mib"]
        peak_mib = worker.sampled_peak_mib + growth
        proof = dict(gpu_uuid=worker.gpu, pid=worker.proc.pid, resident_mib=worker.current_mib,
                     sample_started_ns=sample_started_ns)
        record = worker.record() | dict(peak_mib=peak_mib, allocator_growth_mib=growth)
        event(session_id, "measured_peak", code_hash=code_hash, calibrated_through_epoch=CALIBRATION_EPOCH,
              receipt=receipt, calibration_sample=proof, isolated_session_pids=[worker.proc.pid], **record)
        worker.calibrated = True
        peaks[key] = peak_mib

    if (key in peaks and worker.full_peak_mib > peaks[key] and worker.current_mib
            and worker.proc.poll() is None and (worker.path / "run_manifest.json").is_file()):
        verified_worker_manifest(
            worker.path, *worker.key, worker.gpu, worker.proc.pid, document, code_hash, sources,
        )
        event(session_id, "observed_peak", code_hash=code_hash, sample_started_ns=sample_started_ns,
              **worker.record())
        peaks[key] = worker.full_peak_mib


def reserved_mib(workers, peaks):
    return sum(max(worker.launch_mib, worker.full_peak_mib, peaks.get(worker.calibration_key, 0))
               for worker in workers)


def admission(uuid, card, ram, workers, peaks, key, oom_demands, failed_placements, usable=None):
    placement = calibration_key(key, uuid)
    group = [worker for worker in workers if worker.gpu == uuid]
    resident = sum(worker.current_mib for worker in group)
    reserved = reserved_mib(group, peaks)
    calibrated = peaks.get(placement, 0)
    needed = max(calibrated, oom_demands.get(key, 0))
    if usable is not None and not calibrated:
        # An isolated probe may use a measured same-class bound for post-OOM physical fit.
        other_card = max((peak for key, peak in peaks.items() if key[:2] == placement[:2]), default=0)
        needed = max(needed, other_card)
    growth = reserved - resident
    headroom = min(card["free_mib"], usable - card["used_mib"]) - growth if usable is not None else 0
    previous = failed_placements.get((key, uuid))
    if ram >= .90:
        reason = "host_ram"
    elif card["used_mib"] >= .85 * card["total_mib"] or card["power_w"] >= .85 * card["limit_w"]:
        reason = "current_card_memory_or_power"
    elif any(worker.release or not worker.current_mib or not (worker.path / "run_manifest.json").is_file()
             or (worker.probe and not worker.calibrated) for worker in group):
        reason = "waiting_for_startup_or_calibration"
    elif group and not calibrated:
        reason = "isolated_calibration_required"
    elif resident > BUDGET or reserved + needed > BUDGET:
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
                candidate_mib=needed, physical_headroom_mib=headroom, calibration_epoch=CALIBRATION_EPOCH,
                external_mib=max(0, card["used_mib"] - resident))


def oom_demand(message, measured):
    def size(pattern):
        match = re.search(pattern + r"\s*([\d.]+)\s*(KiB|MiB|GiB)", message, flags=re.I)
        if not match:
            return 0
        return math.ceil(float(match[1]) * {"kib": 1 / 1024, "mib": 1, "gib": 1024}[match[2].lower()])

    failed = size(r"(?:tried|trying) to allocate")
    residency = max(measured, size(r"this process has"))
    return residency + failed if residency and failed else 0


def cuda_oom_details(worker, message, peaks):
    lower = message.lower()
    if "out of memory" not in lower or not ("cuda" in lower or "outofmemoryerror" in lower):
        return {}
    measured = max(worker.full_peak_mib, peaks.get(worker.calibration_key, 0))
    return dict(required_mib=oom_demand(message, measured), launch_mib=worker.launch_mib,
                launch_headroom_mib=worker.launch_headroom_mib)


def replay_identity(record):
    dataset, arm, seed, attempt, pid = job = tuple(
        record[field] for field in ("dataset", "arm", "seed", "attempt", "pid")
    )
    uuid = record["gpu_uuid"]
    key = dataset, arm, seed
    p.require(key in ROSTER and type(seed) is int and re.fullmatch(r"attempt[1-9][0-9]*", attempt)
              and type(pid) is int and pid > 0 and isinstance(uuid, str) and uuid.startswith("GPU-")
              and record["memory_class"] == p.memory_class(dataset, arm),
              "Invalid restored worker identity")
    return job, (record["session_id"], uuid), calibration_key(key, uuid)


def verify_residency(record, growth, sample_ns):
    resident, sampled_peak = record["current_mib"], record["sampled_peak_mib"]
    peak = record["peak_mib"]
    p.require(type(sample_ns) is int and sample_ns > 0
              and type(resident) is type(sampled_peak) is int and 0 < resident <= sampled_peak
              and type(record["allocator_growth_mib"]) is int and record["allocator_growth_mib"] == growth
              and type(peak) is int and peak == sampled_peak + growth,
              "Invalid restored full-process GPU residency evidence")
    return peak


def restore_measurements(code_hash, document, sources):
    peaks, demands, failed = {}, {}, {}
    active, discoveries = {}, {}
    isolated = set()
    saw_oom = False
    if not EVENTS.exists():
        return peaks, demands, failed, saw_oom, isolated
    terminal = {"completed", "released", "cuda_oom", "failed", "cleanup"}
    placement_events = terminal | {"started", "calibration_ready", "measured_peak", "observed_peak", "release"}
    with EVENTS.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            kind = record["event"]
            if record.get("code_hash") != code_hash or kind not in placement_events:
                continue
            job, placement, bound = replay_identity(record)
            dataset, arm, seed, attempt, pid = job
            uuid = placement[1]
            group = active.setdefault(placement, {})
            calibration = placement, job
            if kind == "started":
                p.require(job not in group and type(record["calibration_probe"]) is bool
                          and record["calibration_probe"] == (bound not in peaks)
                          and (not group or (bound in peaks and all(
                              calibration_key(existing[:3], uuid) in peaks for existing in group
                          ))),
                          "Restored startup has an inconsistent calibration assignment")
                group[job] = record
                continue
            p.require(job in group, "Restored worker event lacks its start record")
            path = RUNS / dataset / arm / f"s{seed}" / attempt
            if kind == "calibration_ready":
                p.require(len(group) == 1 and group[job]["calibration_probe"] and calibration not in discoveries,
                          "Restored E4 discovery lacks an isolated calibration worker")
                discoveries[calibration] = record["receipt"]
            elif kind == "measured_peak":
                receipt, proof = record["receipt"], record["calibration_sample"]
                p.require(len(group) == 1 and group[job]["calibration_probe"]
                          and discoveries.pop(calibration, None) == receipt
                          and record["calibrated_through_epoch"] == CALIBRATION_EPOCH
                          and CALIBRATION_EPOCH <= record["observed_epochs"] <= len(p.EPOCHS)
                          and record["isolated_session_pids"] == [pid], "Invalid restored isolated E4 measurement")
                expected = verify_calibration(path, dataset, arm, seed, uuid, pid, document, code_hash, sources)
                discovered_ns, sample_ns = receipt["discovered_ns"], proof["sample_started_ns"]
                peak = verify_residency(record, expected["allocator_growth_mib"], sample_ns)
                p.require(type(discovered_ns) is int and 0 < discovered_ns < sample_ns
                          and receipt == dict(**expected, discovered_ns=discovered_ns)
                          and proof["gpu_uuid"] == uuid and type(proof["pid"]) is int and proof["pid"] == pid
                          and proof["resident_mib"] == record["current_mib"]
                          and record["current_mib"] * MIB >= expected["e4_reserved_bytes"]
                          and peak * MIB >= expected["e4_peak_reserved_bytes"],
                          f"Invalid restored post-E4 calibration evidence: {path}")
                peaks[bound] = max(peaks.get(bound, 0), peak)
            elif kind == "observed_peak":
                count = record["observed_epochs"]
                p.require(bound in peaks and type(count) is int and 0 <= count <= len(p.EPOCHS),
                          "Restored peak increase lacks an isolated class calibration or valid epoch count")
                verified_worker_manifest(path, dataset, arm, seed, uuid, pid, document, code_hash, sources)
                growth = max((allocator_growth_mib(p.read_json(path / f"epoch_{epoch:03d}.json")["resources"])
                              for epoch in range(1, count + 1)), default=0)
                peak = verify_residency(record, growth, record["sample_started_ns"])
                p.require(peak > peaks[bound], "Restored observed peak did not increase the class bound")
                peaks[bound] = peak
            elif kind == "cuda_oom" or (kind == "cleanup" and record["outcome"] == "cuda_oom"):
                saw_oom = True
                key = dataset, arm, seed
                needed = oom_demand(record["error"], max(record["peak_mib"], peaks.get(bound, 0)))
                p.require(needed == record["required_mib"] and record["launch_mib"] == group[job]["candidate_mib"]
                          and record["launch_headroom_mib"] == group[job]["physical_headroom_mib"],
                          "Restored CUDA OOM residency or launch conditions differ")
                if needed:
                    demands[key] = max(demands.get(key, 0), needed)
                    failed[key, uuid] = record["launch_mib"], record["launch_headroom_mib"]
            elif kind == "release" and record["reason"] == "session_gpu_over_budget":
                isolated.add((dataset, arm, seed))
            if kind in terminal:
                del group[job]
                discoveries.pop(calibration, None)
    return peaks, demands, failed, saw_oom, isolated


def validated_telemetry():
    cards, ram = sample()
    p.require(math.isfinite(ram) and 0 <= ram <= 1, "Invalid host RAM telemetry")
    p.require(all(card["total_mib"] > 0 and 0 < card["limit_w"] < math.inf and math.isfinite(card["power_w"])
                  and 0 <= card["used_mib"] <= card["total_mib"]
                  and 0 <= card["free_mib"] <= card["total_mib"] and card["power_w"] >= 0
                  for card in cards.values()), "Invalid GPU telemetry")
    return cards, ram


def cuda_preflight(cards):
    cuda = json.loads(subprocess.check_output(
        [str(p.PYTHON), "-B", "-c",
         f"from experiments.{p.HERE.name} import provenance; "
         "import json, torch; assert torch.cuda.is_available(); "
         "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, "
         "gpu_uuids=['GPU-' + str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-') "
         "for i in range(torch.cuda.device_count())])))"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards), PYTHONDONTWRITEBYTECODE="1",
                 PYTHONPATH=os.pathsep.join(p.PATH_PREFIX)),
        text=True, timeout=60,
    ))
    p.require(set(cuda["gpu_uuids"]) == set(cards), "PyTorch CUDA and nvidia-smi GPU UUIDs differ")
    return cuda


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
                  f"A Round 9 process is already active: {path.parent.name}")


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
        p.write_json(failure, dict(dataset=worker.dataset, arm=worker.arm, seed=worker.seed, exit_code=code,
                                   error=message, finished_epochs=worker.last_epoch, stage_status=p.STAGE_STATUS,
                                   stage_label=p.STAGE_LABEL))
    return message


def interrupted(worker, code, requested):
    if (worker.path / "FAILED.json").is_file():
        return False
    if (worker.path / "INTERRUPTED.json").is_file():
        return True
    # A worker signalled during startup can exit before installing its epoch-boundary handler.
    return requested and code in (-signal.SIGTERM, 128 + signal.SIGTERM)


def choose(cards, ram, workers, peaks, pending, oom_demands, failed_placements, capacities, isolated):
    decisions = {}
    active_placements = {worker.calibration_key for worker in workers if not worker.release}
    active_datasets = {placement[0] for placement in active_placements}
    for uuid in sorted(cards, key=lambda card: (
        sum(worker.current_mib for worker in workers if worker.gpu == card), cards[card]["index"],
    )):
        group = [worker for worker in workers if worker.gpu == uuid]
        active_elsewhere = {placement[:2] for placement in active_placements if placement[2] != uuid}
        preferred = p.KUAI if not group and active_datasets == {p.ML} else p.ML

        def priority(key):
            placement = calibration_key(key, uuid)
            duplicate_probe = placement not in peaks and placement[:2] in active_elsewhere
            # Open the other dataset on an idle card while keeping A00 first among MovieLens jobs.
            return key not in oom_demands, key[0] != preferred, placement[1] != "a00", duplicate_probe

        decisions[uuid] = {}
        for key in sorted(pending, key=priority):
            decision = admission(uuid, cards[uuid], ram, workers, peaks, key, oom_demands, failed_placements,
                                 None if capacities is None else capacities[uuid])
            if decision["reason"] == "admit" and key in isolated and group:
                decision["reason"] = "session_budget_retry_needs_isolation"
            dataset, arm, seed = key
            decisions[uuid][f"{dataset}/{arm}/s{seed}"] = decision
            if decision["reason"] == "admit":
                return (key, uuid, decision), decisions
    return None, decisions


def supervise(lock, document, sources, session_id):
    from .build_tables import checked_attempt

    code_hash = p.digest(sources)
    completed = {key for key in ROSTER if checked_attempt(RUNS, *key, document, sources) is not None}
    pending = [key for key in ROSTER if key not in completed]
    peaks, oom_demands, failed_placements, saw_oom, isolated = restore_measurements(code_hash, document, sources)
    workers, failures = [], []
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
    classes = {dataset: sorted({p.memory_class(dataset, arm) for arm in arms})
               for dataset, arms in p.ARMS_BY_DATASET.items()}
    event(session_id, "phase", scheduled=len(ROSTER), pending=len(pending), budget_mib=BUDGET,
          calibration_epoch=CALIBRATION_EPOCH, memory_classes=classes,
          reference_hash=p.digest(document), code_hash=code_hash)
    telemetry_lost = last_summary = None
    try:
        if pending and not stopped():
            cards, ram = validated_telemetry()
            cuda = cuda_preflight(cards)
            event(session_id, "hardware_preflight", cards=cards, ram_used=ram, torch_cuda=cuda)
        while (pending or workers) and not stopped():
            try:
                sample_started_ns = time.monotonic_ns()
                cards, ram = validated_telemetry()
                p.require(all(worker.gpu in cards for worker in workers), "A leased GPU is missing from telemetry")
                telemetry_lost = None
            except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                if telemetry_lost is None:
                    telemetry_lost = time.monotonic()
                    event(session_id, "telemetry_unavailable", error=str(error))
                if time.monotonic() - telemetry_lost >= 60:
                    raise RuntimeError("GPU telemetry unavailable for one minute") from error
                time.sleep(1)
                continue

            reaped = False
            for worker in workers.copy():
                group = [item for item in workers if item.gpu == worker.gpu]
                observe(worker, cards, group, peaks, session_id, code_hash, document, sources, sample_started_ns)
                code = worker.proc.poll()
                if code is None:
                    continue
                authenticated = checked_attempt(RUNS, *worker.key, document, sources)
                workers.remove(worker)
                reaped = True
                if authenticated is not None:
                    completed.add(worker.key)
                    event(session_id, "completed", exit_code=code, code_hash=code_hash, **worker.record())
                    continue
                if worker.release and interrupted(worker, code, requested=True):
                    if worker.release == "session_gpu_over_budget":
                        isolated.add(worker.key)
                    pending.append(worker.key)
                    event(session_id, "released", reason=worker.release, exit_code=code, code_hash=code_hash,
                          **worker.record())
                    continue
                message = failure_message(worker, code)
                oom = cuda_oom_details(worker, message, peaks)
                if oom:
                    saw_oom = True
                    needed = oom["required_mib"]
                    event(session_id, "cuda_oom", code_hash=code_hash, error=message, **oom, **worker.record())
                    if needed:
                        oom_demands[worker.key] = max(needed, oom_demands.get(worker.key, 0))
                        failed_placements[worker.key, worker.gpu] = worker.launch_mib, worker.launch_headroom_mib
                        pending.insert(0, worker.key)
                        continue
                failures.append(worker.key)
                if not oom:
                    event(session_id, "failed", exit_code=code, error=message, code_hash=code_hash, **worker.record())
                reason = reason or (f"Technical failure at {worker.dataset}/{worker.arm}/"
                                    f"s{worker.seed}/{worker.path.name}")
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
                        event(session_id, "release", reason=group[-1].release, code_hash=code_hash, **group[-1].record())
                        group[-1].proc.terminate()
            if workers and ram >= .90 and not any(worker.release for worker in workers):
                worker = workers[-1]
                worker.release = "host_ram_over_budget"
                event(session_id, "release", reason=worker.release, code_hash=code_hash, **worker.record())
                worker.proc.terminate()

            candidate, decisions = choose(cards, ram, workers, peaks, pending, oom_demands,
                                          failed_placements, capacities, isolated)
            if candidate or last_summary is None or time.monotonic() - last_summary >= 15:
                event(session_id, "sample", ram_used=ram, cards=cards, jobs=[worker.record() for worker in workers],
                      decisions=decisions, remaining=len(pending))
                last_summary = time.monotonic()
            if candidate and not stopped():
                key, uuid, decision = candidate
                worker = launch(key, uuid, lock, calibration_key(key, uuid) not in peaks, decision)
                workers.append(worker)
                pending.remove(key)
                event(session_id, "started", ram_used=ram, card=cards[uuid], calibration_probe=worker.probe,
                      code_hash=code_hash, **decision, **worker.record())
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
        reason = reason or str(error) or type(error).__name__
        raise
    finally:
        signalled = set()
        for worker in workers:
            if worker.release:
                signalled.add(worker.proc.pid)
            if worker.proc.poll() is None and not worker.release:
                worker.proc.terminate()
                signalled.add(worker.proc.pid)
        for worker in workers:
            code = worker.proc.wait()
            error_text, oom = None, {}
            try:
                authenticated = checked_attempt(RUNS, *worker.key, document, sources)
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                outcome = "invalid_completion"
                error_text = str(error)
                failures.append(worker.key)
                reason = reason or error_text
            else:
                if authenticated is not None:
                    completed.add(worker.key)
                    outcome = "completed"
                elif interrupted(worker, code, requested=worker.proc.pid in signalled):
                    outcome = "interrupted"
                else:
                    error_text = failure_message(worker, code)
                    oom = cuda_oom_details(worker, error_text, peaks)
                    outcome = "cuda_oom" if oom else "failed"
                    failures.append(worker.key)
            event(session_id, "cleanup", exit_code=code, outcome=outcome, error=error_text,
                  code_hash=code_hash, **oom, **worker.record())
        event(session_id, "phase_end", reason=reason or ("failed" if failures else "complete"),
              completed=len(completed), failures=failures, pending=[key for key in ROSTER if key not in completed])
    return int(bool(reason or failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if Path(sys.executable).resolve() != p.PYTHON.resolve():
        parser.error(f"Use the project environment {p.PYTHON}")
    if stop := stop_marker():
        print(f"Round 9 dispatch paused by {stop}", flush=True)
        return 1

    RUNS.mkdir(parents=True, exist_ok=True)
    lock = os.open(RUNS, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A Round 9 supervisor or worker holds the run lock")
        require_no_orphan_worker()
        session_id = uuid4().hex
        document, kr_groups, kr_costs = p.preflight()
        from .build_tables import verify_frozen_inputs

        frozen_inputs = verify_frozen_inputs(document, kr_groups, kr_costs)
        sources = p.verify_local_sources()
        access = {p.KUAI: document["test_access_count"], p.ML: document[p.ML]["test_access_count"]}
        p.require(all(type(count) is int and count == 0 for count in access.values()),
                  "Frozen preflight references must report zero Test accesses for both datasets")
        event(session_id, "input_preflight", reference_hash=p.digest(document), code_hash=p.digest(sources),
              r5_source_hash=p.R5_SOURCE_DIGEST, r5_availability_sha256=p.R5_AVAILABILITY_SHA256,
              r7_source_hash=p.R7_SOURCE_DIGEST, r7_availability_sha256=p.R7_AVAILABILITY_SHA256,
              frozen_inputs=frozen_inputs,
              test_access_count=0, test_access_by_dataset=access)
        if marker := stop_marker():
            event(session_id, "dispatch_paused", reason=marker)
            return 1
        return supervise(lock, document, sources, session_id)
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
