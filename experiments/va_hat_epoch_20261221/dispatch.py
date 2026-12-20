"""Foreground epoch-extension supervision and CPU RAM state custody."""
import argparse
from collections import defaultdict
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

from . import baseline_worker, domain_worker, selection as s, test_evaluation
from experiments.kuairand_step2_20261207.dispatch import sample

REPORT = s.REPORT
RUNS = REPORT / "runs"
EXAMPLES = s.HERE / "examples"
MIB = 1024 ** 2
MODULE = "experiments.va_hat_epoch_20261221.examples.run"
STOP_NAMES = ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
ENV_PREFIX = os.pathsep.join(map(str, (s.B, s.W, s.P)))


def stop_marker():
    for root in (s.W, s.P, s.P.with_name("phase0-3_tvg_rm_20261116"), s.B):
        for directory in (Path("."), Path("artifacts"), Path("experiments"), Path("research_report"),
                          Path("artifacts/va_hat_20261220"), Path("experiments/va_hat_20261220"),
                          Path("artifacts/va_hat_epoch_20261221"), Path("experiments/va_hat_epoch_20261221"),
                          Path("research_report/26-12-20"),
                          Path("research_report/26-12-20/epoch_extension")):
            for marker in STOP_NAMES:
                path = root / directory / marker
                if path.exists():
                    return str(path)
    return None


def event(session, kind, **fields):
    record = dict(time=datetime.now(timezone.utc).isoformat(), session=session, event=kind, **fields)
    with (RUNS / "dispatch.events.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    if kind != "sample":
        print(json.dumps(record, allow_nan=False), flush=True)


def worker_env(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=ENV_PREFIX, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")


def measurements():
    cards, ram = sample()
    s.require(len(cards) == 2 and math.isfinite(ram) and 0 <= ram <= 1
              and all(math.isfinite(c["power_w"]) and 0 <= c["power_w"]
                      and 0 < c["limit_w"] < math.inf and c["total_mib"] > 0
                      and 0 <= c["used_mib"] <= c["total_mib"] for c in cards.values()),
              "Invalid current two-GPU/host telemetry")
    return cards, ram


def current_ok(card, host_ram):
    return (host_ram < .90 and card["used_mib"] < .85 * card["total_mib"]
            and card["power_w"] < .85 * card["limit_w"])


def cuda_preflight(cards):
    result = subprocess.check_output(
        [str(s.PYTHON), "-B", "-c",
         "import json,platform,torch; print(json.dumps(dict(python=platform.python_version(),"
         "torch=torch.__version__,cuda=torch.version.cuda,available=torch.cuda.is_available(),devices={"
         "'GPU-'+str(torch.cuda.get_device_properties(i).uuid).removeprefix('GPU-'):"
         "dict(name=torch.cuda.get_device_name(i),usable_mib=torch.cuda.get_device_properties(i).total_memory//(1024**2))"
         " for i in range(torch.cuda.device_count())})))"],
        cwd=EXAMPLES, env=worker_env(",".join(cards)), timeout=60, text=True)
    receipt = json.loads(result)
    s.require(receipt["python"] == "3.13.5" and receipt["torch"] == "2.9.0+cu126"
              and receipt["cuda"] == "12.6" and receipt["available"]
              and set(receipt["devices"]) == set(cards)
              and all(x["name"] == "NVIDIA GeForce RTX 3090" and 0 < x["usable_mib"] <= cards[gpu]["total_mib"]
                      for gpu,x in receipt["devices"].items()), "Runtime or GPU identity differs")
    return receipt


def mem_class(job):
    return (job["kind"], job["model"], job["dataset"], job.get("arm"), job.get("physical_domain"),
            s.digest(job["original_config"]))


def json_lines(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def historical_residency(jobs, cards):
    """Use same-model/population archived full-process observations; measure S domains anew."""
    base = s.B / "research_report/published_models_20261215/raw/resources"
    samples = base / "EXP088_supplement_resources_20261216.jsonl"
    replay_samples = base / "gpu_replay/samples.jsonl"
    replay_launches = base / "gpu_replay/launches.jsonl"
    observations = defaultdict(int)
    sources = {}
    classes = defaultdict(list)
    for job in jobs.values():
        if job["kind"] == "baseline":
            classes[job["model"], job["dataset"]].append(job)
    # The canonical CUDA supplementary process samples identify model,
    # population, seed, assigned UUID, and full NVML process occupancy.
    for record in json_lines(samples):
        for card in record["cards"]:
            gpu = card["uuid"]
            if gpu not in cards:
                continue
            for pid, value in card["session_process_mib"].items():
                process = record["supplemental_processes"].get(pid)
                if not process or process["assigned_uuid"] != gpu:
                    continue
                group = process["model"], process["dataset"]
                if group in classes:
                    observations[group] = max(observations[group], value)
    launches = {}
    for record in json_lines(replay_launches):
        if all(k in record for k in ("pid", "model", "dataset", "source_sha256", "seed", "env")):
            launches[str(record["pid"])] = record
    for record in json_lines(replay_samples):
        for card in record["cards"]:
            if card["uuid"] not in cards or card.get("name") != "NVIDIA GeForce RTX 3090":
                continue
            for pid, value in card["session_pids_mib"].items():
                launch = launches.get(pid)
                if launch is None or launch["env"]["CUDA_VISIBLE_DEVICES"] != card["uuid"]:
                    continue
                group = launch["model"], launch["dataset"]
                if any(job["source_sha256"] == launch["source_sha256"] for job in classes[group]):
                    observations[group] = max(observations[group], value)
    for path in (samples, replay_samples, replay_launches, base / "gpu_replay/memory_calibration.tsv"):
        sources[str(path)] = s.sha(path)
    peaks = {}
    for group, matching in classes.items():
        observed = observations[group]
        if not observed:
            continue
        # The original authenticated fits' allocator maxima must fit inside
        # the observed full-process measurement. A larger allocator peak
        # requires fresh measurement on an idle card.
        reserved = max(math.ceil(job["original_fit"]["cost"].get("accelerator_peak_reserved_bytes", 0) / MIB)
                       for job in matching)
        if observed >= reserved > 0:
            for job in matching:
                peaks[mem_class(job)] = observed
    return peaks, sources


@dataclass
class Lease:
    job: dict
    cap: int
    gpu: str | None
    path: Path
    process: object
    receiver: object
    started: float = field(default_factory=time.monotonic)
    resident_mib: int = 0
    peak_mib: int = 0
    ready: bool = False
    epoch: int = 0
    context_mib: int = 0
    allocator_peak_mib: int = 0
    allocator_offset: int = 0
    offset: int = 0
    release_reason: str | None = None
    idle_at_launch: bool = False

    def fields(self):
        return dict(key=self.job["key"], cap=self.cap, gpu_uuid=self.gpu, path=str(self.path),
                    pid=self.process.pid, resident_mib=self.resident_mib, peak_mib=self.peak_mib,
                    ready=self.ready, epoch=self.epoch, context_mib=self.context_mib,
                    allocator_peak_mib=self.allocator_peak_mib, elapsed_seconds=time.monotonic()-self.started,
                    release_reason=self.release_reason)


@dataclass
class Capacity:
    usable: dict
    measured: dict

    def observe(self, lease, card):
        lease.resident_mib = card["pids"].get(lease.process.pid, 0)
        lease.peak_mib = max(lease.peak_mib, lease.resident_mib)
        path = lease.path / "events.jsonl"
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(lease.offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    record = json.loads(line)
                    lease.offset = stream.tell()
                    if record["event"] in ("model_setup", "fit_start"):
                        lease.ready = True
                    if record["event"] in ("epoch", "validation"):
                        lease.epoch = max(lease.epoch, record["epoch"])
        telemetry = lease.path / "allocator_events.jsonl"
        if telemetry.is_file():
            with telemetry.open("rb") as stream:
                stream.seek(lease.allocator_offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    record = json.loads(line)
                    lease.allocator_offset = stream.tell()
                    lease.context_mib = max(lease.context_mib, lease.resident_mib
                                            - math.ceil(record["reserved_bytes"] / MIB))
                    lease.allocator_peak_mib = max(lease.allocator_peak_mib,
                                                  math.ceil(record["peak_reserved_bytes"] / MIB))
            lease.peak_mib = max(lease.peak_mib, lease.context_mib + lease.allocator_peak_mib)
        # A whole domain-local first epoch covers its constant model, train
        # and scoring geometry. The A-arm archived batch differs from S.
        cls = mem_class(lease.job)
        if lease.job["kind"] == "domain" and lease.epoch >= 1 and lease.peak_mib:
            self.measured[cls] = max(self.measured.get(cls, 0), lease.peak_mib)
        elif cls in self.measured:
            self.measured[cls] = max(self.measured[cls], lease.peak_mib)

    def fit(self, gpu, card, neighbors, job):
        if any(not worker.ready or not worker.resident_mib or worker.release_reason for worker in neighbors):
            return False
        needed = self.measured.get(mem_class(job))
        if needed is None:
            return not neighbors and not card["pids"]
        if any(mem_class(worker.job) not in self.measured for worker in neighbors):
            return False
        other = max(0, card["used_mib"] - sum(worker.resident_mib for worker in neighbors))
        existing = sum(max(worker.resident_mib, worker.peak_mib, self.measured[mem_class(worker.job)])
                       for worker in neighbors)
        return other + existing + needed <= self.usable[gpu]

    def finished(self, lease):
        if lease.gpu is None:
            return
        metrics = lease.path / "worker_metrics.json"
        if metrics.exists():
            data = s.read(metrics)
            s.require(data["pid"] == lease.process.pid and data["gpu_uuid"] == lease.gpu
                      and data["cuda_usable_mib"] == self.usable[lease.gpu], "Worker CUDA identity mismatch")
            reserved = math.ceil(data["peak_reserved_bytes"] / MIB)
            lease.peak_mib = max(lease.peak_mib, lease.context_mib + reserved)
        cls = mem_class(lease.job)
        if lease.peak_mib:
            self.measured[cls] = max(self.measured.get(cls, 0), lease.peak_mib)


def ordered(pending, jobs):
    priorities = {"AREAD": 0, "SDSP": 2, "MPT-Rec": 3, "HiNet": 4}
    return sorted(pending, key=lambda key: (
        1 if jobs[key]["kind"] == "domain" else priorities[jobs[key]["model"]],
        jobs[key]["seed"], jobs[key]["dataset"], key))


def choose(cards, ram, leases, capacity, pending, jobs):
    for gpu in sorted(cards, key=lambda g: (cards[g]["power_w"] / cards[g]["limit_w"],
                                            cards[g]["used_mib"] / cards[g]["total_mib"], cards[g]["index"])):
        if not current_ok(cards[gpu], ram):
            continue
        neighbors = [worker for worker in leases if worker.gpu == gpu]
        candidates = ordered(pending, jobs)
        if not neighbors and not cards[gpu]["pids"] and leases:
            # Measure an unobserved class on an idle card while known
            # residency classes can continue to use the other GPU.
            candidates = sorted(candidates, key=lambda key: mem_class(jobs[key]) in capacity.measured)
        for key in candidates:
            if not jobs[key]["reuse"] and capacity.fit(gpu, cards[gpu], neighbors, jobs[key]):
                return key, gpu
    return None


def attempt_path(key):
    s.require(re.fullmatch(r"[A-Za-z0-9_.-]+", key) and key not in (".", ".."), "Unsafe attempt key")
    root = RUNS / key
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while (path := root / f"attempt_{number}").exists():
        number += 1
    path.mkdir()
    return path


def worker_main(args):
    """Child entry: perform exactly one atomic Validation attempt."""
    import torch
    s.require(s.sha(args.manifest) == args.manifest_sha256, "Worker manifest changed")
    manifest = s.read(args.manifest)
    job = next(j for j in manifest["jobs"] if j["key"] == args.key)
    output = Path(args.output)
    gpu = args.gpu
    fd = args.ram_fd
    try:
        # The supervisor owns interruption policy. Terminal interrupts stop
        # new admission while this atomic attempt finishes.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        if job["reuse"]:
            s.require(job["kind"] == "domain" and gpu is None, "Invalid CPU reuse request")
            domain_worker.run(job, args.cap, output, torch.device("cpu"))
            payload = None
        else:
            s.require(gpu is not None and torch.cuda.is_available() and torch.cuda.device_count() == 1,
                      "Worker requires its single assigned CUDA UUID")
            device = torch.device("cuda:0")
            prop = torch.cuda.get_device_properties(device)
            s.require("GPU-" + str(prop.uuid).removeprefix("GPU-") == gpu, "Assigned CUDA UUID differs")
            original_emit = baseline_worker.r.emit

            def emit_with_resources(log, record):
                original_emit(log, record)
                if record["event"] in ("model_setup", "fit_start", "validation", "epoch"):
                    with (output / "allocator_events.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(event=record["event"], epoch=record.get("epoch"),
                            reserved_bytes=torch.cuda.memory_reserved(device),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(device))) + "\n")

            baseline_worker.r.emit = emit_with_resources
            if job["kind"] == "domain":
                domain_worker.run(job, args.cap, output, device)
                payload = None
            else:
                _, payload = baseline_worker.run(job, args.cap, output, device)
            s.write(output / "worker_metrics.json", dict(pid=os.getpid(), gpu_uuid=gpu,
                        cuda_usable_mib=prop.total_memory // MIB,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
        s.deposit(fd, payload)
        fd = None
    except BaseException as exc:
        s.write(output / "FAILED.json", dict(key=job["key"], cap=args.cap, error_type=type(exc).__name__,
                                            error=str(exc), test_access_count=0))
        raise
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def launch(job, cap, gpu, manifest_path, manifest_sha, pool, idle):
    path = attempt_path(job["key"])
    read_fd, write_fd = os.pipe()
    command = [str(s.PYTHON), "-B", "-m", MODULE, "--worker", "--manifest", str(manifest_path),
               "--manifest-sha256", manifest_sha, "--key", job["key"], "--cap", str(cap),
               "--output", str(path), "--ram-fd", str(write_fd)]
    if gpu is not None:
        command.extend(("--gpu", gpu))
    try:
        with (path / "execution.log").open("w") as log:
            process = subprocess.Popen(command, cwd=EXAMPLES, stdout=log, stderr=subprocess.STDOUT,
                                       pass_fds=(write_fd,), env=worker_env(gpu or ""))
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    return Lease(job, cap, gpu, path, process, pool.submit(s.receive, read_fd), idle_at_launch=idle)


def error_detail(lease):
    with (lease.path / "execution.log").open("rb") as log:
        log.seek(max(0, log.seek(0, os.SEEK_END) - 16000))
        return log.read().decode(errors="replace")


def is_oom(error):
    return ("CUDA out of memory" in error or "CUDA error: out of memory" in error
            or "torch.OutOfMemoryError" in error or "torch.cuda.OutOfMemoryError" in error)


def oom_capacity(lease, error, capacity):
    match = re.search(r"Tried to allocate ([0-9.]+) (GiB|MiB|KiB|bytes)", error)
    additional = (math.ceil(float(match[1]) * {"GiB": 1024, "MiB": 1, "KiB": 1/1024,
                                               "bytes": 1/MIB}[match[2]]) if match else 0)
    cls = mem_class(lease.job)
    if lease.peak_mib and additional:
        capacity.measured[cls] = max(capacity.measured.get(cls, 0), lease.peak_mib + additional)
    else:
        capacity.measured.pop(cls, None)
    return dict(requested_additional_mib=additional, measured_peak_mib=capacity.measured.get(cls))


def finish(lease, capacity):
    """Read and authenticate completed worker-only receipt and payload."""
    code = lease.process.wait()
    if code:
        try:
            lease.receiver.result(timeout=30)
        except Exception:
            pass
        raise RuntimeError(error_detail(lease))
    payload = lease.receiver.result(timeout=60)
    receipt = s.verify_attempt(lease.job, lease.cap, lease.path, payload)
    capacity.finished(lease)
    return receipt, payload


def receipt_record(lease, receipt):
    return dict(key=lease.job["key"], cap=lease.cap, path=str(lease.path), status="complete",
                receipt_sha256=s.sha(s.receipt_path(lease.job, lease.path)),
                events_sha256=s.sha(lease.path / "events.jsonl"),
                prefix_parity_sha256=s.sha(lease.path / "prefix_parity.json"),
                selected_epoch=receipt["selected_epoch"], last_epoch=receipt["last_epoch"],
                stop_reason=receipt["stop_reason"], accepted_final=False,
                wall_seconds=time.monotonic()-lease.started,
                peak_full_process_mib=lease.peak_mib, gpu_uuid=lease.gpu, pid=lease.process.pid)


def record_state_bytes(states):
    import numpy as np
    import torch
    def size(value):
        if isinstance(value, torch.Tensor):
            return value.element_size() * value.numel()
        if isinstance(value, np.ndarray):
            return value.nbytes
        if isinstance(value, dict):
            return sum(size(x) for x in value.values())
        if isinstance(value, (list, tuple)):
            return sum(size(x) for x in value)
        return 0
    return size(states)


def status(session, pending, leases, accepted, awaiting, blocked, states, history):
    s.write(RUNS / "extension_path.json", history)
    s.write(RUNS / "supervision_status.json",
            dict(session=session, pending=pending, workers=[w.fields() for w in leases],
                 accepted=sorted(accepted), awaiting_review=sorted(awaiting),
                 blocked=blocked, selected_ram_bytes=record_state_bytes(states),
                 selected_ram_keys=sorted(states), test_access_count=0))


def try_retries(session, pending, accepted, awaiting, blocked, states):
    directory = RUNS / "retry"
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        request = s.read(path)
        if request.get("session") != session:
            continue
        key = request["key"]
        s.require(key in blocked or key in awaiting, "Retry is not associated with a pause")
        s.require(str(request["reason"]).strip(), "Retry diagnosis is required")
        item = blocked.get(key, awaiting.get(key))
        s.require(request["cap"] == item["cap"], "Retry must preserve current cap")
        if key in awaiting or item.get("prefix_failure"):
            attempt = Path(item["path"])
            s.verify_review(request, attempt_path=item["path"],
                            receipt_sha256=s.sha(s.receipt_path(
                                {"kind":"domain" if item.get("prefix_failure") else item["receipt"]["kind"]}, attempt)),
                            prefix_parity_sha256=s.sha(attempt/"prefix_parity.json"))
        pending[key] = item["cap"]
        blocked.pop(key, None)
        awaiting.pop(key, None)
        accepted.pop(key, None)
        states.pop(key, None)
        path.rename(path.with_suffix(".consumed"))
        event(session, "retry_requested", key=key, cap=pending[key], reason=request["reason"])


def promote(key, item, job, states, pending, accepted, awaiting):
    disposition = s.prefix_disposition(job, item["path"], item["receipt"])
    if disposition is None:
        awaiting[key] = item | {"cap": item["receipt"]["cap"]}
        return False
    item["prefix_disposition"] = disposition
    cap = s.next_cap(item["receipt"])
    if cap is None:
        accepted[key] = item
        item["ledger"]["accepted_final"] = True
    else:
        states.pop(key, None)
        pending[key] = cap
        item["ledger"]["next_cap"] = cap
    item["ledger"]["prefix_disposition"] = disposition
    awaiting.pop(key, None)
    return True


def recover_previous(jobs, history, pending, accepted):
    """Reuse verified diagnostic scalars; recover lost primary RAM by replay."""
    for key in jobs:
        completed = [x for x in history if x["key"] == key and x["status"] == "complete"]
        if not completed:
            continue
        latest = completed[-1]
        job, path, cap = jobs[key], latest["path"], latest["cap"]
        if job["role"] == "primary":
            # Prior selected model states existed only in that live process.
            pending[key] = latest.get("next_cap", cap)
            latest["accepted_final"] = False
            latest["ram_custody_lost"] = True
            continue
        receipt = s.verify_attempt(job, cap, path, None)
        s.require(s.sha(s.receipt_path(job, path)) == latest["receipt_sha256"],
                  "Recovered scalar receipt changed")
        disposition = s.prefix_disposition(job, path, receipt)
        if latest.get("accepted_final") and disposition is not None and s.next_cap(receipt) is None:
            accepted[key] = dict(path=path, receipt=receipt, receipt_sha256=latest["receipt_sha256"],
                                 prefix_disposition=disposition,
                                 events_sha256=s.sha(Path(path)/"events.jsonl"),
                                 prefix_parity_sha256=s.sha(Path(path)/"prefix_parity.json"))
            pending.pop(key, None)
        else:
            pending[key] = latest.get("next_cap", cap)


def validation_phase(session, manifest_path, manifest_sha, jobs, capacity, stopped):
    pending = {key: job["original_cap"] + 50 for key, job in jobs.items()}
    active, accepted, awaiting, blocked, states = [], {}, {}, {}, {}
    ledger_path = RUNS / "extension_path.json"
    history = s.read(ledger_path) if ledger_path.exists() else []
    recover_previous(jobs, history, pending, accepted)
    last_sample = 0.
    pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="epoch-selected-ram")
    try:
        while True:
            reason = stopped()
            if not reason:
                try:
                    try_retries(session, pending, accepted, awaiting, blocked, states)
                except (ValueError, KeyError, OSError) as exc:
                    event(session, "retry_request_invalid", error=str(exc))
            for lease in list(active):
                if lease.process.poll() is None:
                    continue
                active.remove(lease)
                key = lease.job["key"]
                try:
                    receipt, payload = finish(lease, capacity)
                    record = receipt_record(lease, receipt)
                    history.append(record)
                    if payload is not None:
                        states[key] = payload
                    item = dict(path=str(lease.path), receipt=receipt,
                                receipt_sha256=record["receipt_sha256"], ledger=record,
                                events_sha256=record["events_sha256"],
                                prefix_parity_sha256=record["prefix_parity_sha256"])
                    awaiting[key] = item | {"cap": lease.cap}
                    try:
                        promoted = promote(key, item, lease.job, states, pending, accepted, awaiting)
                    except (ValueError, KeyError, OSError) as exc:
                        promoted = False
                        event(session, "prefix_review_invalid", key=key, error=str(exc))
                    if promoted:
                        event(session, "attempt_complete", **record)
                    else:
                        event(session, "prefix_review_pending", **lease.fields(), receipt_sha256=record["receipt_sha256"])
                except Exception as exc:
                    error = str(exc)
                    detail = dict(key=key, cap=lease.cap, path=str(lease.path), status="failed",
                                  error=error[-8000:], wall_seconds=time.monotonic()-lease.started,
                                  peak_full_process_mib=lease.peak_mib, gpu_uuid=lease.gpu, pid=lease.process.pid,
                                  accepted_final=False)
                    history.append(detail)
                    states.pop(key, None)
                    if lease.release_reason == "host_ram_pressure":
                        pending[key] = lease.cap
                    elif is_oom(error):
                        event(session, "cuda_oom", **lease.fields(), **oom_capacity(lease, error, capacity))
                        if lease.idle_at_launch:
                            blocked[key] = detail
                        else:
                            pending[key] = lease.cap
                    else:
                        result_path = lease.path / "RESULT.json"
                        prefix_failure = (lease.job["kind"] == "domain" and result_path.exists()
                                          and s.read(result_path).get("first_mismatch") is not None)
                        blocked[key] = detail | {"prefix_failure": prefix_failure}
                    event(session, "attempt_failed", **detail)
            for key, item in list(awaiting.items()):
                if reason:
                    break
                try:
                    if promote(key, item, jobs[key], states, pending, accepted, awaiting):
                        event(session, "prefix_review_accepted", key=key, cap=item["cap"])
                except (ValueError, KeyError, OSError) as exc:
                    event(session, "prefix_review_invalid", key=key, error=str(exc))
            status(session, pending, active, accepted, awaiting, blocked, states, history)
            if reason and not active:
                event(session, "stopped", reason=reason, pending=sorted(pending),
                      accepted=sorted(accepted), awaiting_review=sorted(awaiting), blocked=sorted(blocked))
                return None, states
            if not (pending or active or awaiting or blocked):
                clean = {key: {k:v for k,v in item.items() if k not in ("ledger", "cap")}
                         for key,item in accepted.items()}
                return clean, states
            try:
                cards, ram = measurements()
                for lease in active:
                    if lease.gpu is not None:
                        capacity.observe(lease, cards[lease.gpu])
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                event(session, "telemetry_unavailable", error=str(exc))
                time.sleep(2)
                continue
            if time.monotonic() - last_sample >= 5:
                event(session, "sample", cards=cards, host_ram_used=ram, workers=[w.fields() for w in active],
                      accepted=len(accepted), pending=len(pending), blocked=len(blocked), awaiting_review=len(awaiting),
                      selected_ram_bytes=record_state_bytes(states),
                      usable_cuda_mib=capacity.usable,
                      measured_peaks=[dict(memory_class=list(cls), full_residency_mib=peak)
                                      for cls,peak in capacity.measured.items()])
                last_sample = time.monotonic()
            if ram >= .90 and active and not any(w.release_reason for w in active):
                # Release one newest worker to protect the host's selected RAM.
                # The interrupted attempt is retained as failed and replays
                # from its original state at the same cap after RAM recovers.
                victim = max(active, key=lambda w: w.started)
                victim.release_reason = "host_ram_pressure"
                event(session, "measured_host_ram_release", host_ram_used=ram, **victim.fields())
                victim.process.terminate()
            if reason or ram >= .90:
                time.sleep(1)
                continue
            reusable = next((key for key in pending if jobs[key]["reuse"]), None)
            candidate = (reusable, None) if reusable else choose(cards, ram, active, capacity, pending, jobs)
            if candidate is not None and not stopped():
                key, gpu = candidate
                cap = pending.pop(key)
                idle = gpu is None or not cards[gpu]["pids"]
                try:
                    lease = launch(jobs[key], cap, gpu, manifest_path, manifest_sha, pool, idle)
                    active.append(lease)
                    event(session, "attempt_started", **lease.fields(),
                          current_card=cards[gpu] if gpu else None, host_ram_used=ram)
                except OSError as exc:
                    blocked[key] = dict(key=key, cap=cap, error=str(exc), path=None)
                    event(session, "launch_failed", key=key, cap=cap, error=str(exc))
                continue
            time.sleep(1 if active else 5)
    finally:
        # An abnormal parent exception requires foreground cleanup; ordinary
        # user-stop handling above drains the active attempt through receipt.
        for lease in active:
            if lease.process.poll() is None:
                lease.process.terminate()
        for lease in active:
            lease.process.wait()
        pool.shutdown(wait=True)


def choose_test_device(job, stopped, capacity):
    import torch
    while True:
        test_evaluation.unstopped(stopped)
        cards, ram = measurements()
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            gpu = "GPU-" + str(prop.uuid).removeprefix("GPU-")
            card = cards[gpu]
            needed = capacity.measured.get(mem_class(job))
            resident = card["pids"].get(os.getpid(), 0)
            if (current_ok(card, ram) and needed is not None
                    and card["used_mib"] - resident + max(resident, needed) <= capacity.usable[gpu]):
                torch.cuda.set_device(i)
                return torch.device("cuda", i)
        time.sleep(2)


def no_weight_files():
    s.require(not [path for path in REPORT.rglob("*") if path.is_file()
                   and path.suffix.lower() in {".pt", ".pth", ".ckpt", ".pkl", ".safetensors", ".npz"}],
              "Model-state files in epoch extension report")


def orphan_check():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"--worker" in args and MODULE.encode() in args:
            raise RuntimeError(f"Existing epoch-extension worker is active: PID {path.parent.name}")



def stage_retry(session, stage, error, stopped, states):
    """Keep the original foreground RAM process alive across technical pauses."""
    event(session, "technical_pause_ram_retained", stage=stage, error=str(error),
          remaining_states=sorted(states), selected_ram_bytes=record_state_bytes(states))
    request_path = RUNS / f"retry_{stage}.json"
    while not stopped():
        if request_path.is_file():
            try:
                request = s.read(request_path)
                s.require(request["session"] == session and request["stage"] == stage
                          and str(request["reason"]).strip(), "Retry does not match paused stage")
                request_path.rename(request_path.with_name(f"{request_path.stem}_{uuid4().hex}.consumed"))
                event(session, "stage_retry", stage=stage, reason=request["reason"])
                return True
            except (ValueError, KeyError, OSError) as exc:
                event(session, "retry_request_invalid", stage=stage, error=str(exc))
        time.sleep(5)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inventory-review", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--key")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ram-fd", type=int)
    parser.add_argument("--gpu")
    args = parser.parse_args(argv)
    s.require(Path(sys.executable).resolve() == s.PYTHON.resolve(), "Use the cloned project Python")
    if args.worker:
        worker_main(args)
        return 0
    s.require(args.inventory_review is not None, "Reviewed final inventory receipt required")
    args.manifest = args.manifest.resolve()
    args.inventory_review = args.inventory_review.resolve()
    RUNS.mkdir(parents=True, exist_ok=True)
    reason = None

    def signal_stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    def stopped():
        return reason or stop_marker()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal_stop)
    session = uuid4().hex
    lock = os.open(RUNS, os.O_RDONLY)
    main_lock = os.open(s.MAIN / "runs", os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(main_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s.require(not stopped(), f"Dispatch stopped: {stopped()}")
        s.require(not (REPORT / "VALIDATION_SELECTION_FROZEN.json").exists()
                  and not (REPORT / "TEST_ACCESS.json").exists(),
                  "Existing freeze/Test authorization requires original live RAM session")
        main_release = test_evaluation.main_release()
        orphan_check()
        no_weight_files()
        manifest, jobs = s.certify_inventory(args.manifest, args.inventory_review)
        pins = s.source_pins() | {str(args.manifest): s.sha(args.manifest),
                                   str(args.inventory_review): s.sha(args.inventory_review)}
        cards, ram = measurements()
        runtime = cuda_preflight(cards)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(sorted(cards, key=lambda g: cards[g]["index"]))
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        peaks, resource_sources = historical_residency(jobs, cards)
        pins |= resource_sources
        capacity = Capacity({gpu:d["usable_mib"] for gpu,d in runtime["devices"].items()}, peaks)
        s.write(RUNS / f"registered_{session}.json", dict(session=session, runtime=runtime, sources=pins,
                manifest_sha256=s.sha(args.manifest), main_release=main_release, roster=list(jobs),
                historical_residency=[dict(memory_class=list(cls), full_residency_mib=peak)
                                      for cls,peak in peaks.items()], test_access_count=0), exclusive=True)
        event(session, "validation_preflight", runtime=runtime, host_ram_used=ram, roster=len(jobs))
        accepted, states = validation_phase(session, args.manifest, pins[str(args.manifest)], jobs, capacity, stopped)
        if accepted is None or stopped():
            return 2
        while not stopped():
            try:
                no_weight_files()
                frozen = s.frozen_selection(session, args.manifest, args.inventory_review, jobs,
                                            accepted, states, pins, main_release)
                event(session, "validation_frozen", selections=len(accepted),
                      selected_ram_bytes=record_state_bytes(states),
                      freeze_sha256=s.sha(REPORT / "VALIDATION_SELECTION_FROZEN.json"), test_access_count=0)
                claim = test_evaluation.authorize(frozen, manifest, jobs, states, stopped)
                break
            except Exception as exc:
                if not stage_retry(session, "freeze", exc, stopped, states):
                    return 2
        else:
            return 2
        event(session, "test_claimed", freeze_sha256=claim["freeze_sha256"])
        while not stopped():
            try:
                results = test_evaluation.evaluate_all(manifest, frozen, jobs, states, claim, stopped,
                    lambda job, stop: choose_test_device(job, stop, capacity),
                    lambda name, **fields: event(session, name, **fields))
                if results["status"] == "COMPLETE":
                    break
                error = results["errors"]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            if not stage_retry(session, "test", error, stopped, states):
                return 2
        else:
            return 2
        no_weight_files()
        event(session, "complete", selected_readouts=len(accepted), logical_test=70,
              inference_count=results["inference_count"], saved_weights=0)
        return 0
    except Exception as exc:
        event(session, "technical_pause", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        os.close(main_lock)
        os.close(lock)
