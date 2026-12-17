"""Foreground EXP088 CUDA launch and one-shot NVML admission sampling."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

REPORT = Path(__file__).resolve().parent
REPO = REPORT.parents[1]
EXAMPLES = REPO / "experiments/published_models_20261215/examples"
ENTRY = EXAMPLES / "train.py"
BASE = "ab874036811669f5aac74d7270394a726f735d23"
GPU_BUDGET_MIB = 8192
MIN_NON_ALLOCATOR_MIB = 1024
MIB = 1024**2
DATA = {
    "movielens": Path("/home_new/xzf/datasets/ml-1m/ml-1m.csv"),
    "kuairand": Path("/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv"),
}
GRAPH = Path("/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data")
THREADS = {
    (model, dataset): 2 if (model, dataset) == ("MGOE", "kuairand") else 1
    for model in ("MGOE", "MMFI", "MPT-Rec", "STEM")
    for dataset in DATA
    if (model, dataset) != ("MMFI", "kuairand")
}
SOURCE_SHA = {
    "MGOE": "9172d13cf7f74d4674b418ccfbdb46f6a520607eaa9fd365ff5df18c73ad7575",
    "MMFI": "c0d73cecb51a67fe52b12cc738d987c90231aab74152170390951d365b93cc24",
    "MPT-Rec": "3147c0076f592fa3f9d1e2c5cfbbfcaed71552b85b1b6e636e6dd426d9e86a72",
    "STEM": "0403bd3feb4bfdc040af538cc2db99f907a61fad8927c10fa7f72b63d90c96df",
}
ENV_STAGE = "EXP088_CUDA_REPLAY_STAGE"
ENV_RESERVE = "EXP088_CUDA_REPLAY_RESERVE_MIB"

CUDA_ENTRY = """
import runpy
import sys
import torch

usable_mib, allocator_mib, entry = sys.argv[1:4]
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Expected one visible CUDA device")
device = torch.device("cuda:0")
total = torch.cuda.get_device_properties(device).total_memory
if total // (1024**2) != int(usable_mib):
    raise RuntimeError(f"CUDA usable MiB differs from admission: {total // (1024**2)}")
torch.cuda.set_per_process_memory_fraction(int(allocator_mib) * 1024**2 / total, device)
sys.argv = [entry, *sys.argv[4:]]
runpy.run_path(entry, run_name="__main__")
"""


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append(path, record):
    with path.open("a") as out:
        out.write(json.dumps(record, allow_nan=False) + "\n")


def query(target, fields):
    result = subprocess.check_output(
        ["nvidia-smi", f"--query-{target}={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    return [[field.strip() for field in row] for row in csv.reader(io.StringIO(result)) if row]


def workers(stage):
    found = {}
    running = {}
    ledger = stage / "resources/launches.jsonl"
    if ledger.is_file():
        for line in ledger.read_text().splitlines(keepends=True):
            if line.endswith("\n"):
                record = json.loads(line)
                if record["event"] == "launch":
                    running[record["pid"]] = record
                elif record["event"] == "exit":
                    running.pop(record["pid"], None)
    for pid, record in running.items():
        try:
            entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
        if os.fsencode(f"{ENV_STAGE}={stage}") in entries:
            found[pid] = record["env"]["CUDA_VISIBLE_DEVICES"], record["reserve_mib"]
    return found


def finite_watts(value):
    try:
        watts = float(value)
    except ValueError:
        return None
    return watts if math.isfinite(watts) else None


def sample(stage, usable_mib, reserve_mib):
    host = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"MemAvailable", "MemTotal"}:
            host[key] = int(value.split()[0])
    host_fraction = 1 - host["MemAvailable"] / host["MemTotal"]
    found = workers(stage)
    devices = query("gpu", "index,uuid,name,memory.used,memory.total,power.draw,power.limit")
    apps = query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
    cards = []
    for index, uuid, name, used, total, draw, limit in devices:
        card_workers = {pid: reservation for pid, (gpu, reservation) in found.items() if gpu == uuid}
        residency = {
            int(pid): int(mib) if mib.isdecimal() else None
            for gpu, pid, mib in apps if gpu == uuid and int(pid) in card_workers
        }
        pending = sorted(card_workers.keys() - residency.keys())
        unknown = [pid for pid, mib in residency.items() if mib is None]
        actual = sum(mib for mib in residency.values() if mib is not None)
        unallocated = sum(max(0, budget - (residency.get(pid) or 0))
                          for pid, budget in card_workers.items())
        try:
            used, total = int(used), int(total)
            memory_valid = total > 0
        except ValueError:
            memory_valid = False
        admissible = (memory_valid and host_fraction < .90 and used < .85 * total
                      and used + unallocated + reserve_mib <= min(usable_mib, total)
                      and actual + unallocated + reserve_mib <= GPU_BUDGET_MIB
                      and not pending and not unknown)
        if not memory_valid:
            used = total = None
        cards.append(dict(index=int(index), uuid=uuid, name=name, device_used_mib=used,
                          device_total_mib=total, cuda_usable_mib=usable_mib, watts=finite_watts(draw),
                          power_limit_watts=finite_watts(limit), session_pids_mib=residency,
                          session_reservations_mib=card_workers, pending_pids=pending,
                          unknown_residency_pids=unknown, session_sum_mib=actual,
                          proposed_reserve_mib=reserve_mib, admit=admissible))
    return dict(utc=utc(), host_ram_fraction=host_fraction, cards=cards, power_gate=False,
                alarm=host_fraction >= .90 or any(c["session_sum_mib"] > GPU_BUDGET_MIB for c in cards))


def confirm_seed(directory, model, dataset, seed, rerun_2026):
    target = directory / f"seed_{seed}.json"
    attempts = directory / f"seed_{seed}_attempts"
    if target.exists() or any(attempts.glob("*/TEST_AUTHORIZED.json")):
        raise ValueError(f"Official endpoint or existing Test authorization for {target}")
    frozen = directory / "CONFIGURATION_FROZEN.json"
    if seed == 2022:
        if frozen.exists() or any(directory.glob("seed_*.json")) or any(
            directory.glob("seed_*_attempts/*/TEST_AUTHORIZED.json")
        ):
            raise ValueError(f"Resolve existing seed, freeze or authorization in {directory}")
    else:
        official = directory / "seed_2022.json"
        if not official.is_file() or not frozen.is_file():
            raise ValueError(f"Complete CUDA seed 2022 before running {seed} in {directory}")
        record = json.loads(official.read_text())
        if (record["model"], record["dataset"], record["seed"], record["status"],
                record["backend"]["device"]) != (model, dataset, 2022, "COMPLETE", "cuda:0"):
            raise ValueError(f"Expected successful CUDA seed 2022 at {official}")
    if (model, dataset, seed) == ("MGOE", "kuairand", 2026) and not rerun_2026:
        raise ValueError("MGOE KuaiRand 2026 requires the documented historical reuse decision")


def plan(args):
    if args.allocator_mib <= 0:
        raise ValueError("--allocator-mib must be a positive integer")
    if args.reserve_mib < args.allocator_mib + MIN_NON_ALLOCATOR_MIB:
        raise ValueError(f"--reserve-mib must be at least --allocator-mib + {MIN_NON_ALLOCATOR_MIB} MiB")
    model, dataset = args.model, args.dataset
    threads = THREADS[(model, dataset)]
    config = REPORT / "raw/configs" / f"{model}.json"
    config_blob = config.read_bytes()
    if config_blob != git("show", f"{BASE}:{config.relative_to(REPO)}"):
        raise ValueError(f"Approved configuration differs at {config}")
    output = args.stage / "raw"
    cache = args.stage / "cache"
    directory = output / model / dataset
    if output.is_symlink() or cache.is_symlink() or not all(
        path.resolve().is_relative_to(output) for path in (directory, directory.parent)
    ):
        raise ValueError("Staging paths must resolve inside the new staging directories")
    confirm_seed(directory, model, dataset, args.seed, args.rerun_mgoe_kuairand_2026)
    argv = [sys.executable, "-B", "-u", "-c", CUDA_ENTRY, str(args.usable_mib),
            str(args.allocator_mib), str(ENTRY), "--model", model, "--dataset", dataset,
            "--data", str(DATA[dataset]), "--config", str(config), "--seed", str(args.seed),
            "--device", "cuda:0", "--threads", str(threads), "--output", str(output),
            "--cache-dir", str(cache)]
    if (model, dataset) == ("MGOE", "kuairand"):
        argv.extend(("--graph-source", str(GRAPH)))
    env = {"CUDA_VISIBLE_DEVICES": args.gpu, ENV_STAGE: str(args.stage),
           ENV_RESERVE: str(args.reserve_mib), "NVIDIA_TF32_OVERRIDE": "0",
           "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0"}
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    return directory, dict(
        model=model, dataset=dataset, seed=args.seed, argv=argv, env=env, cwd=str(EXAMPLES),
        source_commit=git("rev-parse", "HEAD").decode().strip(),
        approved_commit=BASE, source_sha256=SOURCE_SHA[model],
        config_sha256=hashlib.sha256(config_blob).hexdigest(), precision="float32",
        allocator_mib=args.allocator_mib, reserve_mib=args.reserve_mib, cuda_usable_mib=args.usable_mib,
        cache_has_entries=cache.exists() and any(cache.iterdir()),
    )


def launch(args):
    directory, record = plan(args)
    if args.dry_run:
        print(json.dumps(record, allow_nan=False, indent=2))
        return 0
    import torch

    sys.path.insert(0, str(REPO))
    from experiments.published_models_20261215.runner import source_receipt

    runtime = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)
    if tuple(runtime.values()) != ("3.13.5", "2.9.0+cu126", "12.6"):
        raise ValueError(f"Unapproved runtime: {runtime}")
    if source_receipt(args.model)["sha256"] != SOURCE_SHA[args.model]:
        raise ValueError(f"Unapproved source digest for {args.model}")
    resources = args.stage / "resources"
    resources.mkdir(exist_ok=True)
    attempts = directory / f"seed_{args.seed}_attempts"
    launches = resources / "launches.jsonl"
    with (resources / f"{args.model}-{args.dataset}-{args.seed}.lock").open("a") as seed_lock:
        fcntl.flock(seed_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        confirm_seed(directory, args.model, args.dataset, args.seed, args.rerun_mgoe_kuairand_2026)
        prior = set(attempts.glob("run_*"))
        with (resources / f"{args.gpu}.lock").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed = sample(args.stage, args.usable_mib, args.reserve_mib)
            append(resources / "samples.jsonl", observed)
            card = next((card for card in observed["cards"] if card["uuid"] == args.gpu), None)
            if card is None or not card["admit"]:
                raise ValueError(f"Card admission denied: {json.dumps(observed, allow_nan=False)}")
            started = time.monotonic()
            child = subprocess.Popen(record["argv"], cwd=EXAMPLES, env=os.environ | record["env"])
            record.update(event="launch", utc=utc(), pid=child.pid, gpu=card, runtime=runtime)
            append(launches, record)
            print(json.dumps(record, allow_nan=False), flush=True)
        try:
            status = child.wait()
        except KeyboardInterrupt:
            # Foreground terminal signals also reach the child. Retain its exit status.
            status = child.wait()
        finally:
            wall_seconds = time.monotonic() - started
            new_attempts = sorted(set(attempts.glob("run_*")) - prior)
            authorizations = [path / "TEST_AUTHORIZED.json" for path in new_attempts]
            completion = dict(event="exit", utc=utc(), pid=child.pid, returncode=child.returncode,
                              model=args.model, dataset=args.dataset, seed=args.seed,
                              wall_seconds=wall_seconds, attempts=[str(p) for p in new_attempts],
                              test_authorizations=[str(path) for path in authorizations if path.is_file()])
            append(launches, completion)
            print(json.dumps(completion, allow_nan=False), flush=True)
    return status if status >= 0 else 128 - status


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("sample", help="Capture one NVML and host RAM snapshot")
    run = commands.add_parser("run", help="Admit and supervise one foreground training process")
    for sub in (check, run):
        sub.add_argument("--stage", type=Path, required=True)
        sub.add_argument("--usable-mib", type=positive, required=True)
        sub.add_argument("--reserve-mib", type=positive, required=True)
    check.add_argument("--log", action="store_true")
    run.add_argument("--gpu", required=True, help="Physical GPU UUID from NVML")
    run.add_argument("--model", required=True, choices=SOURCE_SHA)
    run.add_argument("--dataset", required=True, choices=DATA)
    run.add_argument("--seed", required=True, type=int, choices=range(2022, 2027))
    run.add_argument("--allocator-mib", type=positive, required=True,
                     help="PyTorch allocator cap in MiB")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--rerun-mgoe-kuairand-2026", action="store_true")
    args = parser.parse_args()
    args.stage = args.stage.resolve(strict=True)
    if not args.stage.is_dir() or args.stage.is_relative_to(REPO):
        parser.error("Use an existing staging directory outside the repository")
    if args.reserve_mib > GPU_BUDGET_MIB:
        parser.error("Reservation exceeds the per-card session budget")
    if args.action == "sample":
        observed = sample(args.stage, args.usable_mib, args.reserve_mib)
        if args.log:
            resources = args.stage / "resources"
            resources.mkdir(exist_ok=True)
            append(resources / "samples.jsonl", observed)
        print(json.dumps(observed, allow_nan=False), flush=True)
        return 2 if observed["alarm"] else 0
    if (args.model, args.dataset) not in THREADS:
        parser.error("This group has no replay jobs")
    if not args.gpu.startswith("GPU-") or any(c not in "0123456789abcdefABCDEF-" for c in args.gpu[4:]):
        parser.error("--gpu requires a physical GPU UUID")
    return launch(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"EXP088 launch: {exc}") from None
