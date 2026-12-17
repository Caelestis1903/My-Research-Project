"""Sample resources or supervise one foreground CUDA trajectory for the EXP088 recheck."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_replay_launch import (  # noqa: E402
    CUDA_ENTRY, DATA, ENV_RESERVE, ENV_STAGE, GPU_BUDGET_MIB, GRAPH,
    MIN_NON_ALLOCATOR_MIB, REPO, append, finite_watts, git, positive, query, utc, workers,
)

EXPERIMENT = REPO / "experiments/published_models_20261215/recheck"
EXAMPLES = EXPERIMENT / "examples"
ENTRY = EXAMPLES / "train.py"
CONFIG = EXPERIMENT / "configs.json"
STAGE = Path("/tmp/exp088-recheck-20261217")
ENVIRONMENT = Path("/home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env")
HISTORICAL_COMMIT = "f2ead5267"
USABLE_MIB = 24135
HOST_RAM_LIMIT = .90
SESSION_ADMISSION_MIB = .85 * GPU_BUDGET_MIB
ALLOCATOR_MIB = {
    "MGOE": {"movielens": 512, "kuairand": 1024},
    "MMFI": {"movielens": 512, "kuairand": 2304},
    "MPT-Rec": {"movielens": 256, "kuairand": 512},
}
EXPECTED_RUNTIME = dict(python="3.13.5", torch="2.9.0+cu126", cuda="12.6")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SAMPLE_ERRORS = (KeyError, OSError, ValueError, subprocess.SubprocessError)


def host_ram_fraction():
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    total = int(meminfo["MemTotal"].split()[0])
    available = int(meminfo["MemAvailable"].split()[0])
    return (total - available) / total


def sample(stage, usable_mib, reserve_mib):
    host = host_ram_fraction()
    found = workers(stage)
    devices = query("gpu", "index,uuid,name,memory.used,memory.total,power.draw,power.limit")
    apps = query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
    if not devices:
        raise ValueError("NVML did not report any physical GPUs")
    cards = []
    for index, uuid, name, used, total, draw, limit in devices:
        reservations = {pid: reserve for pid, (gpu, reserve) in found.items() if gpu == uuid}
        all_compute = {int(pid): int(mib) if mib.isdecimal() else None
                       for gpu, pid, mib in apps if gpu == uuid}
        residency = {pid: all_compute[pid] for pid in reservations if pid in all_compute}
        pending = sorted(reservations.keys() - residency.keys())
        unknown = sorted(pid for pid, mib in residency.items() if mib is None)
        actual = sum(mib for mib in residency.values() if mib is not None)
        unallocated = sum(max(0, reserve - (residency.get(pid) or 0))
                          for pid, reserve in reservations.items())
        used = int(used) if used.isdecimal() else None
        total = int(total) if total.isdecimal() else None
        physical_used = None if used is None else max(used, sum(mib or 0 for mib in all_compute.values()))
        physical_remaining = (min(usable_mib, total) - physical_used - unallocated
                              if physical_used is not None and total else None)
        physical_fit = physical_remaining is not None and reserve_mib <= physical_remaining
        over_reservation = sorted(pid for pid, mib in residency.items()
                                  if mib is not None and mib > reservations[pid])
        committed = actual + unallocated
        capacity_risk = actual > GPU_BUDGET_MIB or bool(over_reservation and committed > GPU_BUDGET_MIB)
        admit = bool(host < HOST_RAM_LIMIT and actual < SESSION_ADMISSION_MIB
                     and committed + reserve_mib <= GPU_BUDGET_MIB
                     and physical_fit and not unknown and not over_reservation)
        cards.append(dict(index=int(index), uuid=uuid, name=name, device_used_mib=used,
                          device_total_mib=total, cuda_usable_mib=usable_mib,
                          physical_used_mib=physical_used, physical_fit=physical_fit,
                          physical_unreserved_mib=physical_remaining, capacity_risk=capacity_risk,
                          watts=finite_watts(draw), power_limit_watts=finite_watts(limit),
                          session_pids_mib=residency, session_reservations_mib=reservations,
                          session_process_count=len(reservations), device_compute_process_count=len(all_compute),
                          pending_pids=pending, unknown_residency_pids=unknown,
                          over_reservation_pids=over_reservation,
                          session_sum_mib=actual, session_unallocated_mib=unallocated,
                          session_committed_mib=committed, session_projected_mib=committed + reserve_mib,
                          proposed_reserve_mib=reserve_mib, admit=admit))
    return dict(utc=utc(), host_ram_fraction=host, host_ram_limit=HOST_RAM_LIMIT,
                session_admission_mib=SESSION_ADMISSION_MIB, session_budget_mib=GPU_BUDGET_MIB,
                power_gate=False, cards=cards,
                alarm=host >= HOST_RAM_LIMIT or any(c["session_sum_mib"] > GPU_BUDGET_MIB for c in cards))


def profile(args):
    allocator = args.allocator_mib or ALLOCATOR_MIB[args.model][args.dataset]
    reserve = args.reserve_mib or allocator + MIN_NON_ALLOCATOR_MIB
    if not allocator + MIN_NON_ALLOCATOR_MIB <= reserve <= GPU_BUDGET_MIB:
        raise ValueError(f"Full-process reservation must cover the allocator plus {MIN_NON_ALLOCATOR_MIB} MiB "
                         f"and fit within {GPU_BUDGET_MIB} MiB")
    return allocator, reserve


def test_started(directory, seed):
    return (directory / f"seed_{seed}.json").exists() or any(
        directory.glob(f"seed_{seed}_attempts/*/TEST_AUTHORIZED.json"))


def confirm_seed(directory, seed):
    target = directory / f"seed_{seed}.json"
    if test_started(directory, seed):
        raise ValueError(f"Result or Test authorization already exists for {target}")
    frozen = directory / "CONFIGURATION_FROZEN.json"
    if seed == 2022:
        if frozen.exists() or any(directory.glob("seed_*.json")) or any(
                directory.glob("seed_*_attempts/*/TEST_AUTHORIZED.json")):
            raise ValueError(f"Check the existing seed, freeze or authorization in {directory}")
    elif not (frozen.is_file() and (directory / "seed_2022.json").is_file()):
        raise ValueError(f"Complete seed 2022 and its configuration freeze in {directory} first")


def plan(args):
    allocator, reserve = profile(args)
    model, dataset = args.model, args.dataset
    output, cache = args.stage / "raw", args.stage / "cache"
    directory = output / model / dataset
    if any(path.resolve() != path for path in (output, cache, directory, args.stage / "resources")):
        raise ValueError("Raw, cache and resource paths must stay inside their staging locations")
    confirm_seed(directory, args.seed)
    threads = 2 if dataset == "kuairand" and model in {"MGOE", "MMFI"} else 1
    argv = [sys.executable, "-B", "-u", "-c", CUDA_ENTRY, str(args.usable_mib), str(allocator),
            str(ENTRY), "--model", model, "--dataset", dataset, "--data", str(DATA[dataset]),
            "--seed", str(args.seed), "--device", "cuda:0", "--output", str(output),
            "--config", str(CONFIG), "--cache-dir", str(cache), "--threads", str(threads)]
    if (model, dataset) == ("MGOE", "kuairand"):
        argv.extend(("--graph-source", str(GRAPH)))
    env = dict(CUDA_VISIBLE_DEVICES=args.gpu, NVIDIA_TF32_OVERRIDE="0",
               TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", PYTORCH_ALLOC_CONF="backend:native",
               PYTORCH_CUDA_ALLOC_CONF="backend:native")
    env.update({ENV_STAGE: str(args.stage), ENV_RESERVE: str(reserve)})
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    return directory, dict(
        model=model, dataset=dataset, seed=args.seed, argv=argv, env=env, cwd=str(EXAMPLES),
        source_commit=git("rev-parse", "HEAD").decode().strip(), historical_commit=HISTORICAL_COMMIT,
        entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(), precision="float32",
        allocator_mib=allocator, reserve_mib=reserve, cuda_usable_mib=args.usable_mib,
        cache_has_entries=cache.is_dir() and any(cache.iterdir()),
    )


def runtime_receipt(model, dataset):
    if Path(sys.prefix).resolve() != ENVIRONMENT.resolve():
        raise ValueError(f"Use {ENVIRONMENT / 'bin/python'} to launch the recheck")
    import torch

    runtime = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)
    if runtime != EXPECTED_RUNTIME:
        raise ValueError(f"Unexpected runtime: {runtime}")
    sys.path.insert(0, str(REPO))
    from experiments.published_models_20261215.recheck.run import recheck_source_receipt

    return runtime, recheck_source_receipt(model, dataset, CONFIG)


def newest_pretest_pid(stage, pids):
    active = set(pids)
    ledger = stage / "resources/launches.jsonl"
    for line in reversed(ledger.read_text().splitlines(keepends=True)):
        if not line.endswith("\n"):
            continue
        record = json.loads(line)
        pid = record.get("pid")
        if pid in active:
            active.remove(pid)
            if record["event"] == "launch" and not test_started(
                    stage / "raw" / record["model"] / record["dataset"], record["seed"]):
                return pid
    return None


def stop_pretest(child, directory, seed):
    # Pause the child across the authorization check to close the check-to-signal race.
    child.send_signal(signal.SIGSTOP)
    try:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            state = os.waitid(os.P_PID, child.pid, os.WSTOPPED | os.WEXITED | os.WNOWAIT | os.WNOHANG)
            if state is not None:
                if state.si_code == os.CLD_STOPPED and not test_started(directory, seed):
                    child.kill()
                    return child.wait()
                return None
            time.sleep(.01)
    except ChildProcessError:
        return None
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGCONT)


def stop_at_risk(child, args, reserve, samples):
    with (samples.parent / f"{args.gpu}.lock").open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        observed = sample(args.stage, args.usable_mib, reserve)
        card = next((card for card in observed["cards"] if card["uuid"] == args.gpu), None)
        if card and card["capacity_risk"] and child.pid == newest_pretest_pid(
                args.stage, card["session_reservations_mib"]):
            directory = args.stage / "raw" / args.model / args.dataset
            status = stop_pretest(child, directory, args.seed)
            if status is not None:
                append(samples, dict(observed, event="reservation_stop", pid=child.pid, returncode=status))
                return status
    return None


def supervise(child, args, record, samples):
    interval = 2
    while True:
        try:
            return child.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            try:
                observed = sample(args.stage, args.usable_mib, record["reserve_mib"])
                card = next((card for card in observed["cards"] if card["uuid"] == args.gpu), None)
                append(samples, dict(observed, event="running", pid=child.pid))
                if card and card["capacity_risk"]:
                    status = stop_at_risk(child, args, record["reserve_mib"], samples)
                    if status is not None:
                        return status
            except SAMPLE_ERRORS as exc:
                append(samples, dict(utc=utc(), event="sample_error", pid=child.pid, error=str(exc)))
                continue
            if observed["alarm"]:
                print(json.dumps(observed), file=sys.stderr, flush=True)
            interval = 15 if (card and card["session_pids_mib"].get(child.pid)
                              and not card["over_reservation_pids"]) else 2
        except KeyboardInterrupt:
            # Foreground terminal interrupts also reach the training process.
            return child.wait()


def launch(args):
    directory, record = plan(args)
    if args.dry_run:
        print(json.dumps(record, allow_nan=False, indent=2))
        return 0
    runtime, source = runtime_receipt(args.model, args.dataset)
    resources = args.stage / "resources"
    for path in (args.stage / "raw", args.stage / "cache", resources,
                 EXAMPLES / "output", EXAMPLES / "model_para"):
        path.mkdir(parents=True, exist_ok=True)
    attempts = directory / f"seed_{args.seed}_attempts"
    launches, samples = resources / "launches.jsonl", resources / "samples.jsonl"
    with (resources / f"{args.model}-{args.dataset}-{args.seed}.lock").open("a") as seed_lock:
        fcntl.flock(seed_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        confirm_seed(directory, args.seed)
        prior = set(attempts.glob("run_*"))
        with (resources / f"{args.gpu}.lock").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            observed = sample(args.stage, args.usable_mib, record["reserve_mib"])
            append(samples, dict(observed, event="admission", model=args.model, dataset=args.dataset,
                                 seed=args.seed, requested_uuid=args.gpu))
            card = next((card for card in observed["cards"] if card["uuid"] == args.gpu), None)
            if card is None or not card["admit"]:
                print(json.dumps(observed, allow_nan=False), file=sys.stderr, flush=True)
                return os.EX_TEMPFAIL
            started = time.monotonic()
            env = os.environ | record["env"]
            env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
            child = subprocess.Popen(record["argv"], cwd=EXAMPLES, env=env)
            record.update(event="launch", utc=utc(), pid=child.pid, gpu=card, runtime=runtime,
                          source_sha256=source["source_sha256"], recheck_source=source)
            append(launches, record)
        try:
            print(json.dumps(record, allow_nan=False), flush=True)
            status = supervise(child, args, record, samples)
        finally:
            if child.poll() is None:
                status = child.wait()
            new_attempts = sorted(set(attempts.glob("run_*")) - prior)
            authorizations = [path / "TEST_AUTHORIZED.json" for path in new_attempts]
            completion = dict(event="exit", utc=utc(), pid=child.pid, returncode=child.returncode,
                              model=args.model, dataset=args.dataset, seed=args.seed, gpu_uuid=args.gpu,
                              wall_seconds=time.monotonic() - started,
                              attempts=[str(path) for path in new_attempts],
                              test_authorizations=[str(path) for path in authorizations if path.is_file()])
            append(launches, completion)
            print(json.dumps(completion, allow_nan=False), flush=True)
    return status if status >= 0 else 128 - status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("sample", help="Capture a GPU and host RAM snapshot")
    run = commands.add_parser("run", help="Admit and supervise one foreground CUDA trajectory")
    for command in (check, run):
        command.add_argument("--stage", type=Path, default=STAGE)
        command.add_argument("--usable-mib", type=positive, default=USABLE_MIB)
        command.add_argument("--model", choices=ALLOCATOR_MIB, required=True)
        command.add_argument("--dataset", choices=DATA, required=True)
        command.add_argument("--allocator-mib", type=positive)
        command.add_argument("--reserve-mib", type=positive)
    check.add_argument("--log", action="store_true")
    run.add_argument("--gpu", required=True, help="Physical GPU UUID from NVML")
    run.add_argument("--seed", required=True, type=int, choices=range(2022, 2027))
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.stage = args.stage.resolve()
    resources = args.stage / "resources"
    if args.stage.is_relative_to(REPO) or resources.is_symlink():
        parser.error("Use staging outside the repository and keep its resources directory local")
    if args.action == "sample":
        _, reserve = profile(args)
        observed = sample(args.stage, args.usable_mib, reserve)
        if args.log:
            resources.mkdir(parents=True, exist_ok=True)
            append(resources / "samples.jsonl", dict(observed, event="sample"))
        print(json.dumps(observed, allow_nan=False), flush=True)
        return 2 if observed["alarm"] else 0
    if not GPU_UUID.fullmatch(args.gpu):
        parser.error("--gpu requires a physical GPU UUID")
    return launch(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SAMPLE_ERRORS as exc:
        raise SystemExit(f"EXP088 recheck launch: {exc}") from None
