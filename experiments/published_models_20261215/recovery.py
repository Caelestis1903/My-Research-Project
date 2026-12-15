"""Opt-in CPU continuation of a supervised EXP068 trajectory."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import stat
import sys
import tempfile
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

from . import runner as r

SHM = Path("/dev/shm")
PREFIX = "exp068_recovery_"
INTERVAL = 300


def companion_receipt():
    paths = (r.HERE / "recovery.py", r.HERE / "examples/train_recovery.py")
    files = {str(path.relative_to(r.HERE.parents[1])): r.sha(path) for path in paths}
    return {"files": files, "sha256": r.exp068.digest(files)}


def shared_memory():
    with open("/proc/self/mountinfo") as handle:
        mounts = [line.split(" - ", 1) for line in handle]
    if (SHM.resolve() != SHM or SHM.stat().st_uid != 0
            or not any(left.split()[4] == str(SHM) and right.split()[0] == "tmpfs"
                       for left, right in mounts)):
        raise RuntimeError("EXP068 recovery requires the system /dev/shm tmpfs")


def private_path(path, *, directory):
    info = path.lstat()
    expected = stat.S_IFDIR | 0o700 if directory else stat.S_IFREG | 0o600
    if (info.st_uid != os.getuid() or info.st_mode != expected
            or (not directory and info.st_nlink != 1)):
        raise RuntimeError(f"Invalid private RAM recovery path {path}")
    return info


def ram_path(path):
    shared_memory()
    if path.parent != SHM or not path.name.startswith(PREFIX):
        raise RuntimeError("RAM recovery path does not identify an EXP068 tmpfs directory")
    if path.exists() or path.is_symlink():
        private_path(path, directory=True)
    return path


def check_capacity(staged_bytes=0, copy_bytes=0):
    with open("/proc/meminfo") as handle:
        memory = {key: int(values.split()[0]) * 1024
                  for key, values in (line.split(":", 1) for line in handle)}
    if staged_bytes > shutil.disk_usage(SHM).free:
        raise RuntimeError("Insufficient /dev/shm space for a new recovery generation")
    if memory["MemAvailable"] - staged_bytes - copy_bytes <= memory["MemTotal"] // 10:
        raise RuntimeError("Recovery staging would exceed the 90% host RAM limit")


def serialized_bytes(value):
    # Allow for alignment, ZIP records and pickle references alongside tensor storage.
    if torch.is_tensor(value):
        return value.numel() * value.element_size() + 512
    if isinstance(value, np.ndarray):
        return value.nbytes * 2 + 512
    if isinstance(value, dict):
        return sum(serialized_bytes(key) + serialized_bytes(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return sum(map(serialized_bytes, value))
    if isinstance(value, str):
        return len(value.encode()) + 32
    return 32


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def rewrite_events(path, records):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        for item in records:
            handle.write(json.dumps(item, allow_nan=False) + "\n")
    os.replace(handle.name, path)


def progress(state):
    active = state["active"]
    cursor = {"candidate": len(state["candidates"]), "stage": "candidate_setup"}
    if active is None:
        if cursor["candidate"] == len(state["rates"]):
            return dict(cursor, stage="selection")
        return dict(cursor, lr=state["rates"][cursor["candidate"]])
    route = len(active["training"])
    partial = active["partial"]
    stage = ("candidate_complete" if active["terminal"] else
             "validation" if route == len(active["builds"]) else
             "route_completion" if partial and partial["rows"] == partial["expected"] else
             "train")
    return dict(cursor, stage=stage, lr=active["lr"], epoch=active["epoch"], route=route,
                batch=partial["calls"] if partial else 0)


class Checkpoints:
    def __init__(self, run_dir, metadata, identity, invocation, started):
        self.run_dir = run_dir
        self.path = ram_path(Path(metadata["ram_path"]))
        self.pointer = self.path / "CURRENT.json"
        self.identity = identity
        self.meta = metadata
        self.invocation = invocation
        self.started = started
        self.current = None
        self.last = time.monotonic()
        self.event_count = 0

    def update_meta(self):
        self.invocation["observed_wall_seconds"] = time.perf_counter() - self.started
        self.invocation["host_peak_rss_bytes"] = peak_rss()
        r.write_json(self.run_dir / "RECOVERY.json", self.meta)

    def reconcile(self, records):
        rewrite_events(self.run_dir / "events.jsonl", records)
        self.event_count = len(records)

    def clean_generations(self):
        keep = self.current["file"] if self.current else None
        for path in self.path.iterdir():
            if (path.name.startswith("generation_") and path.name != keep
                    or path.name == "CURRENT.next"):
                path.unlink()

    def load(self):
        tick = time.perf_counter()
        if not self.path.is_dir():
            raise RuntimeError(f"RAM recovery state is unavailable at {self.path}")
        if not self.pointer.exists():
            self.clean_generations()
            return None
        private_path(self.pointer, directory=False)
        current = r.read_json(self.pointer)
        generation = self.path / f"generation_{current['generation']}.pt"
        if (current["binding"] != self.identity or type(current["generation"]) is not int
                or current["generation"] < 1 or current["file"] != generation.name):
            raise RuntimeError("RAM recovery pointer identity mismatch")
        if (private_path(generation, directory=False).st_size != current["size"]
                or r.sha(generation) != current["sha256"]):
            raise RuntimeError("RAM recovery generation digest mismatch")
        self.current = current
        self.clean_generations()
        check_capacity(copy_bytes=2 * current["size"])
        state = torch.load(generation, map_location="cpu", weights_only=False)
        if state["binding"] != self.identity or progress(state) != current["cursor"]:
            raise RuntimeError("RAM recovery state identity or progress mismatch")
        if state["active"] is not None:
            active = state["active"]
            active["host_peak_rss_bytes"] = max(active["host_peak_rss_bytes"],
                                                current["host_peak_rss_bytes"])
        self.reconcile(state["events"])
        self.invocation["restore"] = {
            "generation": current["generation"], "cursor": current["cursor"],
            "seconds": time.perf_counter() - tick, "size": current["size"],
        }
        previous = next(item for item in self.meta["invocations"]
                        if item["id"] == current["invocation"])
        previous["observed_wall_seconds"] = max(previous.get("observed_wall_seconds", 0),
                                                 current["observed_wall_seconds"])
        previous["host_peak_rss_bytes"] = max(previous.get("host_peak_rss_bytes", 0),
                                               current["host_peak_rss_bytes"])
        if not any(item["generation"] == current["generation"] for item in self.meta["commits"]):
            self.record_commit(current)
        self.update_meta()
        return state

    def due(self):
        return time.monotonic() - self.last >= INTERVAL

    def record_commit(self, current):
        self.meta["commits"].append({key: current[key] for key in (
            "generation", "invocation", "cursor", "sha256", "size", "seconds",
            "committed_counts",
        )})

    def commit(self, state, members=()):
        tick = time.perf_counter()
        active = state["active"]
        live_bytes = serialized_bytes([
            (member.model.state_dict(), member.optimizer.state_dict()) for member in members
        ])
        staged_bytes = (1 << 20) + serialized_bytes(state) + live_bytes
        check_capacity(staged_bytes, live_bytes)
        saved = dict(state)
        if active is not None:
            saved["active"] = dict(active, members=[member.snapshot() for member in members])
        number = self.current["generation"] + 1 if self.current else 1
        path = self.path / f"generation_{number}.pt"
        try:
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as handle:
                torch.save(saved, handle)
            current = dict(
                binding=self.identity, generation=number, file=path.name,
                size=path.stat().st_size, sha256=r.sha(path), cursor=progress(state),
                invocation=self.invocation["id"], committed_counts=committed_counts(state),
                seconds=time.perf_counter() - tick, host_peak_rss_bytes=peak_rss(),
                observed_wall_seconds=time.perf_counter() - self.started,
            )
            staged = self.path / "CURRENT.next"
            with os.fdopen(os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as handle:
                json.dump(current, handle, allow_nan=False)
        except BaseException:
            self.clean_generations()
            raise
        os.replace(staged, self.pointer)
        self.current = current
        self.clean_generations()
        del saved
        if active is not None:
            active["host_peak_rss_bytes"] = max(active["host_peak_rss_bytes"],
                                                current["host_peak_rss_bytes"])
        self.record_commit(current)
        if self.event_count != len(state["events"]):
            for item in state["events"][self.event_count:]:
                print(json.dumps(item, allow_nan=False), flush=True)
            self.reconcile(state["events"])
        self.update_meta()
        self.last = time.monotonic()


def committed_counts(state):
    routes = [route for event in state["events"] if event["event"] == "validation"
              for route in event["training"]]
    active = state["active"]
    if active is not None:
        routes += active["training"]
        if active["partial"]:
            partial = active["partial"]
            routes.append(dict(rows=partial["rows"], labels=partial["labels"],
                               optimizer_calls=partial["calls"]))
    return {key: sum(item[key] for item in routes)
            for key in ("rows", "labels", "optimizer_calls")}


def route_permutation(member, positions, count, shuffle, partial):
    if not shuffle:
        return positions
    if partial["calls"]:
        generator = torch.Generator()
        generator.set_state(partial["shuffle_before"])
    else:
        generator = member.generator
        partial["shuffle_before"] = generator.get_state()
    permutation = torch.randperm(count, generator=generator)
    if partial["calls"]:
        if (not torch.equal(generator.get_state(), partial["shuffle_after"])
                or not torch.equal(member.generator.get_state(), partial["shuffle_after"])):
            raise RuntimeError("Shuffle generator state differs from the committed draw")
    else:
        partial["shuffle_after"] = generator.get_state()
    return permutation if isinstance(positions, slice) else positions[permutation]


def train_route(member, train, positions, config, device, state, members, store):
    active = state["active"]
    epoch = active["epoch"]
    model = member.model
    size = config["batch_size"]
    count = len(train.y) if isinstance(positions, slice) else len(positions)
    partial = active["partial"]
    clock = r.Clock(device)
    model.train()
    r.exp068.restore_rng(member.random_state, device)
    if partial is None:
        partial = active["partial"] = dict(
            rows=0, labels=0, calls=0, expected=count, total=None,
            cost=dict(seconds=0.0, accelerator_seconds=0.0),
            grl_first=None, grl_last=None,
        )
    order = route_permutation(member, positions, count, config["shuffle"], partial)
    if partial["calls"]:
        partial["total"] = partial["total"].to(device)
        clock = r.Clock(device)
    for offset in range(partial["calls"] * size, count, size):
        span = slice(offset, min(offset + size, count))
        rows = span if isinstance(order, slice) else order[span]
        batch = train.batch(rows, device, member.task)
        member.optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        loss = (model.training_loss(batch, output, epoch=epoch, batch_index=offset // size)
                if hasattr(model, "training_loss")
                else F.binary_cross_entropy_with_logits(r.logits(output), batch.y))
        components = loss if isinstance(loss, dict) else {"loss": loss}
        components["loss"].backward()
        if config.get("clip_grad_norm") is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad_norm"])
        member.optimizer.step()
        rows = len(batch.rows)
        values = torch.stack([value.detach() if torch.is_tensor(value)
                              else torch.as_tensor(value, device=device)
                              for value in components.values()])
        if partial["total"] is None:
            partial["names"] = tuple(components)
            partial["total"] = values * rows
            partial["grl_first"] = components.get("grl_coefficient")
        else:
            partial["total"].add_(values, alpha=rows)
        partial["grl_last"] = components.get("grl_coefficient")
        partial["rows"] += rows
        partial["labels"] += batch.y.numel()
        partial["calls"] += 1
        if store.due():
            for name, duration in clock.finish().items():
                partial["cost"][name] += duration
            member.random_state = r.exp068.rng_state(device)
            store.commit(state, members)
            clock = r.Clock(device)
    member.steps += partial["calls"]
    if partial["rows"] != count or not partial["calls"]:
        raise RuntimeError("Unexpected training member population")
    for name, duration in clock.finish().items():
        partial["cost"][name] += duration
    values = partial["total"].cpu().tolist()
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("Nonfinite objective during training")
    result = dict(route=member.route, rows=partial["rows"], labels=partial["labels"],
                  optimizer_calls=partial["calls"],
                  objective={key: value / count for key, value in zip(partial["names"], values)},
                  effective_lr=member.optimizer.param_groups[0]["lr"], **partial["cost"])
    if partial["grl_first"] is not None:
        result["grl_coefficient_min"] = float(partial["grl_first"])
        result["grl_coefficient_max"] = float(partial["grl_last"])
    if hasattr(model, "after_train_epoch"):
        refresh = r.Clock(device)
        result["refresh"] = model.after_train_epoch(
            r.TrainBatches(member, train, positions, size, device), epoch=epoch)
        result["refresh_cost"] = refresh.finish()
    member.random_state = r.exp068.rng_state(device)
    active["training"].append(result)
    active["partial"] = None
    store.commit(state, members)


def graph_cache_keys(builds):
    return [record.get("graph_receipt", {}).get("cache_key") for record in builds]


def verify_member_keys(members, builds):
    if [getattr(member.model, "graph_receipt", {}).get("cache_key") for member in members
        ] != graph_cache_keys(builds):
        raise RuntimeError("Rebuilt route graph/cache identity differs from committed setup")


def model_setup(module, config, population, train, seed, lr, device, cache_dir, store,
                state):
    tick = time.perf_counter()
    members = r.build_members(module, config, population, train, seed, lr, device, cache_dir)
    build_seconds = time.perf_counter() - tick
    builds = [r.snapshot_parameters(member) for member in members]
    positions = [member.positions(train) for member in members]
    for member, rows, record in zip(members, positions, builds, strict=True):
        if hasattr(member.model, "reporting_metadata"):
            record["model_metadata"] = member.model.reporting_metadata
        if hasattr(member.model, "graph_receipt"):
            record["graph_receipt"] = member.model.graph_receipt
        if hasattr(member.model, "graph_coverage"):
            clock = r.Clock(device)
            record["train_graph_coverage"] = r.graph_coverage(
                member, train, rows, config["batch_size"], device)
            record["train_graph_coverage_cost"] = clock.finish()
    state["active"] = dict(lr=lr, epoch=1, terminal=False, training=[], partial=None,
                           monitor=None, best=None, bad=0, builds=builds,
                           build_seconds=build_seconds, host_peak_rss_bytes=0)
    state["events"].append(dict(event="model_setup", lr=lr, seed=seed, routing=module.ROUTING,
                                members=builds, build_seconds=build_seconds,
                                shuffle=config["shuffle"]))
    store.commit(state, members)
    return members, positions


def summarize(active, curves, members, config, seed):
    training = [item for epoch in curves for item in epoch["training"]]
    evaluations = [epoch["evaluation"] for epoch in curves]
    validation_members = [item for evaluation in evaluations for item in evaluation["members"]]
    builds = active["builds"]
    cost = dict(
        build_seconds=active["build_seconds"],
        optimizer_calls=sum(member.steps for member in members),
        train_examples=sum(item["rows"] for item in training),
        train_labels=sum(item["labels"] for item in training),
        validation_seconds=math.fsum(
            value for value in ([item["metrics_seconds"] for item in evaluations]
                                + [item["seconds"] for item in validation_members])),
        total_parameters=sum(item["total_parameters"] for item in builds),
        trainable_parameters=sum(item["trainable_parameters"] for item in builds),
        accelerator_peak_allocated_bytes=0, accelerator_peak_reserved_bytes=0,
        host_peak_rss_bytes=max(active["host_peak_rss_bytes"], peak_rss()),
    )
    for phase, records in (
        ("train", training),
        ("refresh", [item["refresh_cost"] for item in training if "refresh_cost" in item]),
        ("validation", validation_members),
        ("graph_coverage", [item["train_graph_coverage_cost"] for item in builds
                            if "train_graph_coverage_cost" in item]),
    ):
        if phase != "validation":
            cost[f"{phase}_seconds"] = math.fsum(item["seconds"] for item in records)
        cost[f"{phase}_accelerator_seconds"] = math.fsum(
            item["accelerator_seconds"] for item in records)
    cost["seconds"] = math.fsum(cost[f"{phase}_seconds"] for phase in (
        "build", "train", "refresh", "validation", "graph_coverage",
    ))
    cost["accelerator_seconds"] = math.fsum(cost[f"{phase}_accelerator_seconds"]
                                          for phase in ("train", "refresh", "validation",
                                                        "graph_coverage"))
    best = active["best"]
    epoch = curves[-1]["epoch"]
    return dict(lr=active["lr"], seed=seed, best_epoch=best["epoch"],
                validation=best["validation"], selected_evaluation=best["evaluation"],
                last_epoch=epoch, last_validation=curves[-1]["metrics"],
                epochs_after_best=epoch - best["epoch"],
                stop_reason="max_budget" if epoch == config["max_epochs"] else "patience",
                cost=cost, members=builds,
                selected_optimizer_steps=[item["steps"] for item in best["state"]],
                selected_state_sha256=[r.exp068.state_digest(item["model"])
                                       for item in best["state"]])


def fit_candidates(module, config, population, train, validation, seed, rates, device,
                   cache_dir, store, state):
    for lr in rates[len(state["candidates"]):]:
        active = state["active"]
        if active is None:
            members, positions = model_setup(module, config, population, train, seed, lr,
                                             device, cache_dir, store, state)
            active = state["active"]
        else:
            if lr != active["lr"]:
                raise RuntimeError("Active recovery candidate differs from the approved rate")
            tick = time.perf_counter()
            members = r.build_members(module, config, population, train, seed, lr, device, cache_dir)
            verify_member_keys(members, active["builds"])
            store.invocation["repeated_build_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            for member, saved in zip(members, active.pop("members"), strict=True):
                member.restore(saved)
            del member, saved
            store.invocation["restore"]["member_seconds"] = time.perf_counter() - tick
            positions = [member.positions(train) for member in members]
        while not active["terminal"]:
            for route in range(len(active["training"]), len(members)):
                train_route(members[route], train, positions[route], config, device, state,
                            members, store)
            if sum(item["labels"] for item in active["training"]) != train.y.numel():
                raise RuntimeError("Training routes must cover each label exactly once per epoch")
            training = active["training"]
            epoch = active["epoch"]
            r.exp068.restore_rng(members[-1].random_state, device)
            scores, evaluation = r.evaluate(members, validation, config["batch_size"], device,
                                            coverage=epoch == 1)
            monitor = r.decay_lr(members, config, scores["macro_auc"], active["monitor"])
            tracker = r.Selection()
            tracker.best, tracker.bad = active["best"], active["bad"]
            if tracker.best is None or scores["macro_auc"] > tracker.best["validation"]["macro_auc"]:
                check_capacity(copy_bytes=serialized_bytes([
                    (member.model.state_dict(), member.optimizer.state_dict()) for member in members
                ]))
            tracker.update(epoch, scores, members, monitor, evaluation)
            tracker.best["state"] = tuple({"model": saved["model"], "steps": saved["steps"]}
                                          for saved in tracker.best["state"])
            active.update(best=tracker.best, bad=tracker.bad, monitor=monitor, training=[],
                          host_peak_rss_bytes=max(active["host_peak_rss_bytes"], peak_rss()))
            state["events"].append(dict(
                event="validation", seed=seed, lr=lr, epoch=epoch,
                training=training, metrics=scores, evaluation=evaluation,
                best_epoch=tracker.best["epoch"], strict_nonimprovements=tracker.bad,
                plateau_best=monitor, next_lr=members[0].optimizer.param_groups[0]["lr"],
            ))
            active["terminal"] = (epoch == config["max_epochs"]
                                  or epoch >= config["min_epochs"] and tracker.bad >= config["patience"])
            if not active["terminal"]:
                active["epoch"] += 1
            store.commit(state, members)
        curves = [item for item in state["events"]
                  if item["event"] == "validation" and item["lr"] == lr]
        summary = summarize(active, curves, members, config, seed)
        selected = active["best"]
        if (state["winner"] is None or selected["validation"]["macro_auc"]
                > state["candidates"][state["winner"]]["validation"]["macro_auc"]):
            state["winner"] = len(state["candidates"])
            state["selected"] = selected
        state["candidates"].append(summary)
        state["events"].append(dict(event="fit_complete", **summary))
        state["active"] = None
        del members, active, selected
        store.commit(state)


def read_recovery(run_dir):
    meta = r.read_json(run_dir / "RECOVERY.json")
    if meta["run_id"] != str(run_dir):
        raise RuntimeError(f"RAM recovery attempt identity mismatch at {run_dir}")
    return meta


def remove_ram(meta):
    if "ram_path" not in meta:
        return
    path = ram_path(Path(meta["ram_path"]))
    pointer = path / "CURRENT.json"
    if pointer.exists():
        private_path(pointer, directory=False)
        if r.read_json(pointer)["binding"]["run_id"] != meta["run_id"]:
            raise RuntimeError("RAM recovery cleanup identity mismatch")
    if path.exists():
        shutil.rmtree(path)


def backend(args):
    hardware = r.backend(args.device, args.threads)
    settings = dict(
        numpy=np.__version__, interop_threads=torch.get_num_interop_threads(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        mkldnn_enabled=torch.backends.mkldnn.enabled,
        torch_cpu_capability=torch.backends.cpu.get_cpu_capability(),
        environment={key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_CBWR", "ONEDNN_MAX_CPU_ISA",
        )},
    )
    return hardware, settings


def run_seed(args, module, config, directory, cache_dir):
    finished = directory / f"seed_{args.seed}.json"
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    storage = directory / f"seed_{args.seed}_attempts"
    storage.mkdir(exist_ok=True)
    history = {path.parent: read_recovery(path.parent)
               for path in sorted(storage.glob("run_*/RECOVERY.json"))}
    pending = [(path, meta) for path, meta in history.items()
               if meta["status"] in {"ACTIVE", "TEST_INDETERMINATE"}]
    if finished.is_file():
        result = r.read_json(finished)
        for path, meta in pending:
            remove_ram(meta)
            meta["status"] = "COMPLETE" if result["attempt"] == str(path) else "SUPERSEDED"
            r.write_json(path / "RECOVERY.json", meta)
        print(json.dumps({"event": "already_complete", "path": str(finished)}), flush=True)
        return result
    if args.abandon:
        for path, meta in pending:
            remove_ram(meta)
            meta["status"] = "ABANDONED"
            r.write_json(path / "RECOVERY.json", meta)
        return None
    authorizations = list(storage.glob("run_*/TEST_AUTHORIZED.json"))
    if authorizations:
        if not pending:
            path = Path(tempfile.mkdtemp(prefix="run_", dir=storage))
            pending = [(path, {"run_id": str(path)})]
        for path, meta in pending:
            meta.update(status="TEST_INDETERMINATE", authorizations=list(map(str, authorizations)))
            r.write_json(path / "RECOVERY.json", meta)
        raise RuntimeError(f"Test authorization already exists for seed {args.seed} without an endpoint")
    if len(pending) > 1:
        raise RuntimeError("Multiple recovery attempts claim the same formal seed")
    if args.seed != r.SEEDS[0] and not matrix_path.is_file():
        raise RuntimeError("Complete the seed 2022 LR search and configuration freeze first")

    started = time.perf_counter()
    hardware, settings = backend(args)
    sources = r.source_receipt(args.model)
    companion = companion_receipt()
    source_binding = dict(seed=args.seed, source_sha256=sources["sha256"],
                          companion_sha256=companion["sha256"], backend=hardware,
                          backend_settings=settings)
    invocation = dict(id=uuid.uuid4().hex, pid=os.getpid(), started_unix=time.time(),
                      command=[sys.executable, *sys.argv], cwd=str(Path.cwd()))
    if pending:
        run_dir, meta = pending[0]
        if meta["source_binding"] != source_binding:
            raise RuntimeError("Recovery sources or execution backend changed")
        for old in meta["invocations"]:
            if "finished_unix" not in old:
                old["discarded_interval_seconds"] = None
                old["discarded_interval_status"] = "unmeasured"
    else:
        shared_memory()
        check_capacity()
        run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=storage))
        path = tempfile.mkdtemp(prefix=PREFIX, dir=SHM)
        meta = dict(run_id=str(run_dir), ram_path=path, status="ACTIVE",
                    source_binding=source_binding, invocations=[], commits=[])
    meta["invocations"].append(invocation)
    r.write_json(run_dir / "RECOVERY.json", meta)
    for name, receipt in (("SOURCE.json", sources), ("RECOVERY_SOURCE.json", companion)):
        path = run_dir / name
        if path.exists() and r.read_json(path) != receipt:
            raise RuntimeError(f"Recovery source receipt differs at {path}")
        if not path.exists():
            r.write_json(path, receipt)

    tick = time.perf_counter()
    population = r.Population(args.dataset, args.data, cache_dir)
    arrays = population.fit_arrays()
    keys, graph_receipt = r.graph_keys(module, args.dataset, args.data, arrays, cache_dir,
                                       args.graph_source)
    train, validation = (r.Packed(population.features, arrays[role], keys.get(role))
                         for role in ("train", "validation"))
    del arrays, keys
    receipt_identity = getattr(module, "graph_source_identity", lambda receipt: receipt)(graph_receipt)
    identity = r.identity_record(args, config, module.ROUTING, population, sources, receipt_identity)
    binding = dict(source_binding, run_id=str(run_dir), training=identity)
    preprocessing = dict(population.cost, total_seconds=time.perf_counter() - tick,
                         graph_source_receipt=graph_receipt)
    invocation["preprocessing"] = preprocessing
    population_path = run_dir / "POPULATION.json"
    if not population_path.exists():
        r.write_json(population_path, population.manifest)

    if args.seed == r.SEEDS[0]:
        rates = config["learning_rates"]
    else:
        frozen = r.read_json(matrix_path)
        r.verify_matrix(frozen, identity)
        rates = [frozen["selected_lr"]]
        binding["matrix_sha256"] = r.sha(matrix_path)
    store = Checkpoints(run_dir, meta, binding, invocation, started)
    state = store.load()
    if state is None:
        state = dict(
            binding=binding, preprocessing=preprocessing, candidates=[], rates=rates,
            winner=None, selected=None, active=None,
            events=[
                dict(event="start", seed=args.seed, config=config, protocol=r.PROTOCOL,
                     command=invocation["command"], cwd=invocation["cwd"],
                     source_sha256=sources["sha256"], hardware=hardware),
                dict(event="data", identity=population.identity, preprocessing=preprocessing),
            ],
        )
        store.reconcile(state["events"])
        for item in state["events"]:
            print(json.dumps(item, allow_nan=False), flush=True)
    else:
        invocation["repeated_preprocessing_seconds"] = preprocessing["total_seconds"]
    store.update_meta()
    fit_candidates(module, config, population, train, validation, args.seed, rates, args.device,
                   cache_dir, store, state)

    winner = state["winner"]
    summary = state["candidates"][winner]
    selected = state["selected"]
    if (summary["selected_state_sha256"] != [
            r.exp068.state_digest(item["model"]) for item in selected["state"]]
            or summary["selected_optimizer_steps"] != [item["steps"] for item in selected["state"]]):
        raise RuntimeError("Promoted selection state differs from the winning candidate receipt")
    tick = time.perf_counter()
    members = r.build_members(module, config, population, train, args.seed, summary["lr"],
                              args.device, cache_dir)
    verify_member_keys(members, summary["members"])
    for member in members:
        member.optimizer = None
    invocation["selection_rebuild_seconds"] = time.perf_counter() - tick
    del train, validation

    candidates = state["candidates"] if args.seed == r.SEEDS[0] else []
    if candidates:
        frozen = r.matrix_record(identity, candidates, winner)
        if matrix_path.exists():
            if r.read_json(matrix_path) != frozen:
                raise RuntimeError("Seed 2022 replay differs from the existing configuration freeze")
        else:
            r.write_json(matrix_path, frozen)
        r.write_json(run_dir / "LR_SEARCH.json", {"candidates": candidates, "winner": winner})
    weights, seal = r.seal_selection(run_dir, args, matrix_path, identity, selected, summary)
    if (list(storage.glob("run_*/TEST_AUTHORIZED.json"))
            or companion_receipt() != companion
            or r.read_json(run_dir / "RECOVERY_SOURCE.json") != companion):
        raise RuntimeError("Recovery Test gate rejected the attempt's source or authorization state")
    log = run_dir / "events.jsonl"
    store.update_meta()
    endpoint = r.final_evaluate(module, args, population, cache_dir, members, weights, seal,
                                run_dir, matrix_path, log)
    invocation.update(finished_unix=time.time(), discarded_interval_seconds=0,
                      discarded_interval_status="measured")
    store.update_meta()
    observed = [item.get("observed_wall_seconds", 0) for item in meta["invocations"]]
    result = dict(
        event="complete", status="COMPLETE", model=args.model, dataset=args.dataset,
        seed=args.seed, attempt=str(run_dir), fit=summary, test=endpoint,
        tuning_seconds=math.fsum(record["cost"]["seconds"] for record in candidates),
        extra_search_seconds=math.fsum(record["cost"]["seconds"] for index, record
                                       in enumerate(candidates) if index != winner),
        preprocessing=state["preprocessing"], backend=hardware, command=invocation["command"],
        wall_seconds=math.fsum(observed),
        recovery=dict(logical_run_id=str(run_dir), companion_sha256=companion["sha256"],
                      observed_invocation_wall_seconds=observed,
                      host_peak_rss_bytes=max(item.get("host_peak_rss_bytes", 0)
                                              for item in meta["invocations"])),
    )
    r.write_json(finished, result)
    remove_ram(meta)
    meta["status"] = "COMPLETE"
    store.update_meta()
    r.emit(log, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=r.MODELS, required=True)
    parser.add_argument("--dataset", choices=r.DATASETS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", choices=r.SEEDS, type=int)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--graph-source", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--abandon", action="store_true", help="Remove this seed's private RAM state")
    args = parser.parse_args(argv)
    module = importlib.import_module(f".{args.model}", __package__)
    if args.print_config:
        print(json.dumps(module.CONFIG, indent=2, allow_nan=False))
        return
    for name in ("dataset", "seed", "output") if args.abandon else (
        "dataset", "data", "seed", "device", "output",
    ):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required")
    if not args.abandon:
        if not args.data.is_absolute() or (args.graph_source and not args.graph_source.is_absolute()):
            parser.error("--data and --graph-source require absolute paths")
        if str(args.device) != "cpu" or args.threads < 1:
            parser.error("Recovery requires --device cpu and at least one thread")
    args.dataset = r.DATASETS[args.dataset]
    config = r.resolved_config(module, args.config)
    directory = args.output.resolve() / args.model / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or Path(tempfile.gettempdir()) /
                 f"published_models_20261215_{Path.home().name}").resolve()
    if not args.abandon:
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with r.file_lock(directory / f".seed_{args.seed}.lock"):
        return run_seed(args, module, config, directory, cache_dir)
