"""EXP088 canonical Validation-only replay with an independent loop horizon."""
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import re
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.published_models_20261215 import runner as r
from experiments.published_models_20261215.AREAD import run as aread
from experiments.published_models_20261215.SDSP import native as sdsp
from experiments.published_models_20261215.SDSP.train import config_for
from experiments.published_models_20261215.data import IDENTITY_FIELDS, Packed, exp068, read_json, write_json

try:
    from .data_adapter import DATA_PATH, GRAPH_SOURCE, FitPopulation, require, verify_arrays
except ImportError:
    from data_adapter import DATA_PATH, GRAPH_SOURCE, FitPopulation, require, verify_arrays

BASE = Path("/home/xzf/Code/othermodels/baselines_20261217")
RAW = BASE / "research_report/published_models_20261215/raw"
ORIGINAL_ENV = Path("/home_new/xzf/envs/published_models_20261215/phase0-3-env")
SUPPORTED = {"MPT-Rec", "HiNet", "SDSP", "AREAD"}


def module_for(name):
    require(name in SUPPORTED, f"Unsupported EXP088 extension model {name}")
    suffix = "SDSP.model" if name == "SDSP" else name
    return importlib.import_module(f"experiments.published_models_20261215.{suffix}")


@lru_cache(maxsize=4)
def sources_for(name):
    # source_receipt includes the model-local code/config, runner and complete
    # EXP068 frozen protocol dependency tree; AREAD adds its item helpers.
    if name == "AREAD":
        return aread.Dispatch().source_receipt(r.source_receipt, name)
    return r.source_receipt(name)


def base_config(name, dataset, module):
    if name == "SDSP":
        return config_for(dataset)
    return r.resolved_config(module, getattr(module, "CONFIG_PATH", None))


def archive(job):
    """Authenticate original canonical CUDA fit metadata without Test metrics."""
    name, dataset, seed, lr = (job[k] for k in ("model", "dataset", "seed", "lr"))
    require(name in SUPPORTED and dataset in DATA_PATH and seed in r.SEEDS, "Unknown EXP088 job")
    require(job["role"] in {"primary", "screen"}, "Unknown EXP088 role")
    directory = RAW / name / dataset
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    matrix = read_json(matrix_path)
    # The mixed receipt is used only for these training and provenance fields.
    finished_path = directory / f"seed_{seed}.json"
    raw = read_json(finished_path)
    finished = {k: raw[k] for k in ("event", "status", "attempt", "model", "dataset", "seed", "fit", "backend")}
    del raw
    require((finished["event"], finished["status"], finished["model"], finished["dataset"], finished["seed"])
            == ("complete", "COMPLETE", name, dataset, seed), "Canonical EXP088 completion mismatch")
    original_attempt = Path(finished["attempt"])
    require(original_attempt.parent.name == f"seed_{seed}_attempts"
            and original_attempt.name.startswith("run_"), "Invalid archived attempt identity")
    attempt = directory / original_attempt.parent.name / original_attempt.name
    selection_path = attempt / "SELECTION_FROZEN.json"
    seal = read_json(selection_path)
    source = read_json(attempt / "SOURCE.json")
    population = read_json(attempt / "POPULATION.json")
    require(source == sources_for(name), f"{name}: original source closure changed")
    require(r.HERE.resolve().is_relative_to(BASE), "Imported EXP088 source resolves outside canonical worktree")
    module = module_for(name)
    config = base_config(name, dataset, module)
    if name == "AREAD":
        config[aread.IDENTITY_KEY] = matrix["config"][aread.IDENTITY_KEY]
    identity = {k: matrix[k] for k in (
        "model", "dataset", "protocol", "routing", "config", "source_sha256",
        "data_identity", "graph_source_receipt",
    )}
    require(identity == dict(model=name, dataset=dataset, protocol=r.PROTOCOL, routing=module.ROUTING,
                             config=config, source_sha256=source["sha256"],
                             data_identity={k: population[k] for k in IDENTITY_FIELDS},
                             graph_source_receipt={}), "Archived matrix/model/population identity mismatch")
    r.verify_matrix(matrix, identity)
    require(seal["matrix_entry"] == matrix["matrix"][r.SEEDS.index(seed)]
            and seal["matrix_sha256"] == r.sha(matrix_path) and not seal["test_opened"],
            "Canonical selection seal mismatch")
    require(seal["epoch"] == finished["fit"]["best_epoch"]
            and seal["validation"] == finished["fit"]["validation"]
            and finished["fit"]["lr"] == matrix["selected_lr"], "Canonical frozen fit mismatch")
    require(finished["backend"]["device"].startswith("cuda")
            and finished["backend"]["precision"] == "float32", "Canonical fit was not CUDA FP32")
    require(lr in config["learning_rates"]
            and ((job["role"] == "primary" and lr == matrix["selected_lr"])
                 or (job["role"] == "screen" and seed == r.SEEDS[0] and lr != matrix["selected_lr"])),
            "Job changed the frozen LR or exploration scope")

    records = []
    prefix_hash = hashlib.sha256()
    with (attempt / "events.jsonl").open("rb") as handle:
        for line in handle:
            event = json.loads(line)
            if "test" in event["event"].lower():
                break
            prefix_hash.update(line)
            if event["event"] in {"start", "data", "model_setup", "validation", "fit_complete",
                                  "aread_stage", "aread_candidate", "aread_refresh"}:
                records.append(event)
    starts = [e for e in records if e["event"] == "start"]
    require(len(starts) == 1 and starts[0]["hardware"] == finished["backend"]
            and starts[0]["source_sha256"] == source["sha256"], "Canonical CUDA start mismatch")
    start = starts[0]
    start_config = dict(config)
    start_config.pop(aread.IDENTITY_KEY, None)
    require(start["config"] == start_config and start["seed"] == seed, "Canonical start config mismatch")
    # All supported canonical CUDA runs use their regular model-local entry.
    # A recovery-source run would require its own journal continuation audit.
    require(not any("recovery" in str(arg).lower() for arg in start["command"]),
            "Canonical attempt requires recovery-specific replay")
    require([e["identity"] for e in records if e["event"] == "data"] == [identity["data_identity"]],
            "Canonical data event mismatch")
    fits = [e for e in records if e["event"] == "fit_complete"]
    rates = config["learning_rates"] if seed == r.SEEDS[0] else [matrix["selected_lr"]]
    require([e["lr"] for e in fits] == rates, "Incomplete or reordered original candidate fits")
    if seed == r.SEEDS[0]:
        search = read_json(attempt / "LR_SEARCH.json")
        require([dict(event="fit_complete", **candidate) for candidate in search["candidates"]] == fits
                and search["winner"] == rates.index(matrix["selected_lr"]),
                "Canonical LR search receipt mismatch")
    fit = next(e for e in fits if e["lr"] == lr)
    curve = [e for e in records if e["event"] == "validation" and e["lr"] == lr]
    require([e["epoch"] for e in curve] == list(range(1, fit["last_epoch"] + 1))
            and all(e["seed"] == seed for e in curve), "Incomplete original Validation curve")
    best_seen = None
    bad = 0
    for e in curve:
        if best_seen is None or e["metrics"]["macro_auc"] > best_seen["metrics"]["macro_auc"]:
            best_seen, bad = e, 0
        else:
            bad += 1
        require(e["best_epoch"] == best_seen["epoch"] and e["strict_nonimprovements"] == bad,
                "Historical strict comparator counters differ")
        require(e["epoch"] == fit["last_epoch"]
                or e["epoch"] < config["min_epochs"] or bad < config["patience"],
                "Historical fit continued beyond its patience stop")
    best = max(curve, key=lambda e: e["metrics"]["macro_auc"])
    require(best["epoch"] == fit["best_epoch"] and best["metrics"] == fit["validation"]
            and fit["last_validation"] == curve[-1]["metrics"], "Original strict selection mismatch")
    selected_steps = [sum(e["training"][i]["optimizer_calls"] for e in curve[:best["epoch"]])
                      for i in range(len(best["training"]))]
    if job["role"] == "primary":
        require({k: v for k, v in fit.items() if k != "event"} == finished["fit"]
                and seal["optimizer_steps"] == selected_steps, "Original selected state/steps mismatch")
        chosen_hashes = seal["state_sha256"]
    else:
        chosen_hashes = fit.get("selected_state_sha256")
    if name == "SDSP":
        require(fit["selected_state_sha256"] == chosen_hashes
                and fit["selected_masks"] == [route["scored_mask"] for route in best["training"]],
                "Original SDSP selected mask/state mismatch")
    builds = [e for e in records if e["event"] == "model_setup" and e["lr"] == lr]
    require(len(builds) == 1 and builds[0]["members"] == fit["members"], "Original routed setup mismatch")
    require(fit["best_epoch"] == fit["last_epoch"] == config["max_epochs"] == job["original_cap"]
            and fit["stop_reason"] == "max_budget", "EXP088 job lacks qualifying cap-boundary selection")
    for key, actual in (
        ("attempt_path", str(attempt)), ("selection_path", str(selection_path)), ("freeze_path", str(matrix_path)),
        ("original_validation", fit["validation"]), ("selected_epoch", fit["best_epoch"]),
        ("last_epoch", fit["last_epoch"]), ("original_stop_reason", fit["stop_reason"]),
        ("original_config", config), ("original_curve", curve),
        ("source_sha256", source["sha256"]), ("data_identity", identity["data_identity"]),
        ("original_backend", finished["backend"]),
        ("original_fit", {k: v for k, v in fit.items() if k != "event"}),
        ("freeze_sha256", r.sha(matrix_path)),
        ("graph_source_receipt", identity["graph_source_receipt"]),
    ):
        if key in job:
            require(job[key] == actual, f"Manifest {key} differs from canonical archive")
    return dict(model=name, dataset=dataset, seed=seed, lr=lr, role=job["role"], config=config,
                population=population, data_identity=identity["data_identity"], source=source,
                backend=finished["backend"], curve=curve, fit=fit, builds=builds[0],
                selection=seal, state_sha256=chosen_hashes, selected_steps=selected_steps,
                candidate_index=rates.index(lr), candidate_order=rates, attempt=str(attempt),
                selection_path=str(selection_path), selection_sha256=r.sha(selection_path),
                freeze_sha256=r.sha(matrix_path), receipt_sha256=r.sha(finished_path),
                events_sha256=prefix_hash.hexdigest(),
                native_events=[e for e in records if e["event"].startswith("aread_") and e.get("lr") == lr])


def verify_backend(original, device):
    require(device.type == "cuda", "Canonical replay requires CUDA")
    actual = r.backend(device, original["threads"])
    for key in ("threads", "python", "torch", "cuda", "precision", "device_name"):
        require(actual[key] == original[key], f"Canonical CUDA backend mismatch: {key}")
    # Compare installed Python distribution names/versions with the original
    # environment package snapshot. No original interpreter is executed.
    original_site = ORIGINAL_ENV / "lib/python3.13/site-packages"
    current_site = Path(sys.prefix) / "lib/python3.13/site-packages"
    packages = sorted(p.name for p in original_site.glob("*.dist-info"))
    require(packages and packages == sorted(p.name for p in current_site.glob("*.dist-info")),
            "Original/current package version inventory differs")
    return dict(actual, packages=packages,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                interop_threads=torch.get_num_interop_threads())


def payload_digest(value):
    """Typed and length-delimited digest over ordered, plain CPU RAM data."""
    h = hashlib.sha256()

    def token(data):
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)

    def visit(v):
        if torch.is_tensor(v):
            require(v.device.type == "cpu", "RAM payload contains non-CPU tensor")
            token(b"tensor")
            token(str(v.dtype).encode())
            token(str(tuple(v.shape)).encode())
            token(v.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            require(not v.dtype.hasobject, "Object array in RAM payload")
            token(b"ndarray")
            token(str(v.dtype).encode())
            token(str(v.shape).encode())
            token(v.tobytes())
        elif isinstance(v, np.generic):
            token(str(v.dtype).encode())
            token(v.tobytes())
        elif isinstance(v, dict):
            token(b"dict")
            token(str(len(v)).encode())
            for k, item in v.items():
                visit(k)
                visit(item)
        elif isinstance(v, (tuple, list)):
            token(type(v).__name__.encode())
            token(str(len(v)).encode())
            for item in v:
                visit(item)
        else:
            token(type(v).__name__.encode())
            token(json.dumps(v, allow_nan=False).encode())

    visit(value)
    return h.hexdigest()


def nonpersistent(member):
    state_names = set(member.model.state_dict())
    return {name: tensor.detach().cpu().clone() for name, tensor in member.model.named_buffers()
            if name not in state_names}


def model_hashes(members):
    return [exp068.state_digest(member.model.state_dict()) for member in members]


def scoring_masks(model_name, state):
    if model_name == "SDSP":
        return [[i for i, bit in enumerate(row) if bit] for row in state["scored_mask"].tolist()]
    if model_name == "AREAD":
        return {name: exp068.state_digest(tensor) for name, tensor in state.items()
                if name.startswith("committed_mask_")}
    return None


def order_evidence(member, train, positions, config):
    # Reconstruct runner.batches's exact dedicated CPU-generator permutation
    # using a clone. This leaves the live generator and global RNG untouched.
    rows = train.rows if isinstance(positions, slice) else train.rows[positions]
    if config["shuffle"]:
        generator = torch.Generator()
        generator.set_state(member.generator.get_state())
        rows = rows[torch.randperm(len(rows), generator=generator)]
    return hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()


def scientific(value):
    """Timing and resource counters vary with concurrent hardware load."""
    excluded = {"resource_sample", "metrics_seconds", "refresh_cost", "build_seconds"}
    if isinstance(value, dict):
        return {k: scientific(v) for k, v in value.items()
                if k not in excluded and not k.endswith(("_seconds", "_bytes")) and k != "seconds"}
    if isinstance(value, list):
        return [scientific(v) for v in value]
    return value


def differences(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for key, value in old.items():
            child = f"{path}.{key}"
            if key not in new:
                yield dict(field=child, old=value, missing=True)
            else:
                yield from differences(value, new[key], child)
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, f"{path}[{i}]")
    elif old != new:
        yield dict(field=path, old=old, new=new)


def prefix_parity(original, curve, native_events, builds):
    old_curve = original["curve"]
    mismatch = []
    coverage = min(len(old_curve), len(curve))
    setup_diffs = list(differences(scientific(original["builds"]["members"]), scientific(builds)))
    for i, (old, new) in enumerate(zip(old_curve, curve), 1):
        diff = list(differences(scientific(old), scientific(new)))
        if i == original["fit"]["best_epoch"] and original["state_sha256"] is not None:
            diff.extend(differences(original["state_sha256"], new["state_sha256"], ".state_sha256"))
        if diff:
            mismatch.append(dict(epoch=i, differences=diff))
    old_native = [scientific(e) for e in original["native_events"] if e.get("epoch", 0) <= coverage]
    new_native = [scientific(e) for e in native_events if e.get("epoch", 0) <= coverage]
    native_diff = list(differences(old_native, new_native, ".native_events"))
    first_native_epoch = next((a.get("epoch") for a, b in zip(old_native, new_native)
                               if a != b), None)
    if first_native_epoch is None and len(old_native) != len(new_native):
        longer = old_native if len(old_native) > len(new_native) else new_native
        first_native_epoch = longer[min(len(old_native), len(new_native))].get("epoch")
    if coverage:
        prefix_best = max(curve[:coverage], key=lambda event: event["metrics"]["macro_auc"])
        prefix_selection = dict(epoch=prefix_best["epoch"], validation=prefix_best["metrics"],
                                state_sha256=prefix_best["state_sha256"])
    else:
        prefix_selection = None
    exact = coverage == len(old_curve) and not setup_diffs and not mismatch and not native_diff
    return dict(exact=exact, covered_epochs=coverage, original_epochs=len(old_curve),
                historical_state_hash_epoch=original["fit"]["best_epoch"] if original["state_sha256"] else None,
                earliest_epoch_difference=min([v for v in (
                    mismatch[0]["epoch"] if mismatch else None, first_native_epoch)
                    if v is not None], default=None),
                setup_differences=setup_diffs, differences=mismatch,
                native_event_differences=native_diff, prefix_selected=prefix_selection,
                original_selected=dict(epoch=original["fit"]["best_epoch"],
                                       validation=original["fit"]["validation"],
                                       state_sha256=original["state_sha256"]))


def setup_aread(original, population, log):
    session = aread.Dispatch()
    session.log = log
    session.seed = original["seed"]
    args = SimpleNamespace(model="AREAD", dataset=original["dataset"],
                           data=DATA_PATH[original["dataset"]], graph_source=GRAPH_SOURCE)
    cfg = base_config("AREAD", original["dataset"], module_for("AREAD"))
    session.identity_record(r.identity_record, args, cfg, "mdr", population, original["source"], {})
    require(cfg == original["config"], "AREAD Train item/graph projection differs from frozen identity")
    session.fit_lr = original["lr"]
    return session


def run(job, cap, output, device):
    """Return a complete Validation receipt and selected CPU payload (primary only)."""
    require(job["kind"] == "baseline" and not job.get("reuse"), "Invalid baseline run job")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", job["key"]) and job["key"] not in {".", ".."},
            "Unsafe job key")
    original = archive(job)
    config, name = original["config"], original["model"]
    require(type(cap) is int and cap > config["max_epochs"]
            and (cap - config["max_epochs"]) % 50 == 0, "Invalid extended loop cap")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log = output / "events.jsonl"
    require(not log.exists(), "Attempt event log already exists")
    device = torch.device(device)
    hardware = verify_backend(original["backend"], device)
    tick = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    module = module_for(name)
    population = FitPopulation(original["dataset"], original["population"], original["data_identity"])
    train, validation = population.packed()
    r.emit(log, dict(event="start", key=job["key"], seed=original["seed"], config=config,
                     lr=original["lr"], epoch_limit=cap, schedule_horizon=config["max_epochs"],
                     hardware=hardware, source_sha256=original["source"]["sha256"],
                     candidate_order=original["candidate_order"], candidate_index=original["candidate_index"]))
    session = setup_aread(original, population, log) if name == "AREAD" else None
    context = aread.installed(session) if session else nullcontext()
    r.emit(log, dict(event="data", identity=population.identity, preprocessing=population.cost))
    emit = r.emit
    with context:
        args = (config, population, train, original["seed"], original["lr"], device, output)
        members = sdsp.build_members(*args) if name == "SDSP" else r.build_members(module, *args)
        positions = [member.positions(train) for member in members]
        builds = [sdsp.describe(m) if name == "SDSP" else r.snapshot_parameters(m) for m in members]
        for member, build in zip(members, builds, strict=True):
            if hasattr(member.model, "reporting_metadata"):
                build["model_metadata"] = member.model.reporting_metadata
        initial = model_hashes(members)
        static_buffers = tuple(nonpersistent(m) for m in members)
        initial_rng_hash = [payload_digest(m.random_state) for m in members]
        r.emit(log, dict(event="model_setup", seed=original["seed"], lr=original["lr"],
                         routing=module.ROUTING, members=builds, shuffle=config["shuffle"],
                         initial_state_sha256=initial, initial_rng_sha256=initial_rng_hash,
                         nonpersistent_sha256=[payload_digest(s) for s in static_buffers]))
        tracker = r.Selection()
        monitor = None
        curve = []
        # Config remains at its original cap, including the MPT-Rec GRL
        # denominator. Only the outer epoch loop receives the new limit.
        for epoch in range(1, cap + 1):
            if name == "SDSP":
                training = [sdsp.train_epoch(m, train, config, device, epoch) for m in members]
            else:
                training = []
                for member, rows in zip(members, positions, strict=True):
                    order = None if name == "AREAD" else order_evidence(member, train, rows, config)
                    record = r.train_epoch(member, train, rows, config, device, epoch)
                    if order is not None:
                        record["ordered_train_row_id_hash"] = order
                    training.append(record)
            require(sum(row["labels"] for row in training) == train.y.numel(),
                    "Training routes must cover each natural label exactly once")
            scores, evaluation = r.evaluate(members, validation, config["batch_size"], device,
                                            coverage=epoch == 1 and name != "SDSP")
            if name == "SDSP":
                for member, record in zip(members, training, strict=True):
                    record["refresh"], record["refresh_cost"] = sdsp.after_validation(member, scores, device)
            else:
                monitor = r.decay_lr(members, config, scores["macro_auc"], monitor)
            tracker.update(epoch, scores, members, monitor, evaluation)
            hashes = model_hashes(members)
            for member, buffer in zip(members, static_buffers, strict=True):
                require(payload_digest(nonpersistent(member)) == payload_digest(buffer),
                        "Unexpected mutation of a nonpersistent scoring buffer")
            current = dict(event="validation", seed=original["seed"], lr=original["lr"], epoch=epoch,
                           training=training, metrics=scores, evaluation=evaluation,
                           best_epoch=tracker.best["epoch"], strict_nonimprovements=tracker.bad,
                           plateau_best=monitor, next_lr=members[0].optimizer.param_groups[0]["lr"],
                           state_sha256=hashes,
                           scoring_masks=[scoring_masks(name, m.model.state_dict()) for m in members],
                           rng_sha256=[payload_digest(m.random_state) for m in members],
                           shuffle_rng_sha256=[payload_digest(m.generator.get_state()) for m in members],
                           optimizer_steps=[m.steps for m in members])
            # Native stages are accounted directly below using the same
            # AREAD aggregation function.
            emit(log, current)
            curve.append(current)
            if epoch >= config["min_epochs"] and tracker.bad >= config["patience"]:
                break
        chosen = tracker.best
        snapshots = tuple(exp068.cpu_copy(state) for state in chosen["state"])
        chosen_hashes = [exp068.state_digest(state["model"]) for state in snapshots]
        require(chosen_hashes == curve[chosen["epoch"] - 1]["state_sha256"],
                "Selection snapshot differs from scored model")
        masks = ([row["scored_mask"] for row in curve[chosen["epoch"] - 1]["training"]]
                 if name == "SDSP" else None)
        if name == "SDSP":
            require([scoring_masks(name, state["model"]) for state in snapshots] == masks,
                    "SDSP scoring mask snapshot mismatch")
        routes = [dict(route=m.route, domain=m.domain, task=m.task, route_seed=m.seed)
                  for m in members]
        payload = dict(key=job["key"], cap=cap, epoch=chosen["epoch"], model=name,
                       dataset=original["dataset"], seed=original["seed"], lr=original["lr"],
                       config=config, source_sha256=original["source"]["sha256"],
                       data_identity=population.identity, features=population.features,
                       routes=routes, validation=chosen["validation"], state_sha256=chosen_hashes,
                       selected_masks=masks, selected_states=snapshots, nonpersistent=static_buffers)
        for member in members:
            member.optimizer = None
            member.model.zero_grad(set_to_none=True)
            if name == "AREAD":
                member.model.__dict__.pop("native", None)
            member.model.to("cpu")
        del members, member, tracker, chosen
    native_events = []
    if session:
        with log.open() as handle:
            native_events = [e for line in handle if (e := json.loads(line))["event"].startswith("aread_")]
    parity = prefix_parity(original, curve, native_events, builds)
    write_json(output / "prefix_parity.json", parity)
    train_records = [record for e in curve for record in e["training"]]
    val_records = [record for e in curve for record in e["evaluation"]["members"]]
    cost = dict(seconds=time.perf_counter() - tick,
                train_seconds=sum(record["seconds"] for record in train_records),
                train_accelerator_seconds=sum(record["accelerator_seconds"] for record in train_records),
                validation_seconds=sum(record["seconds"] for record in val_records)
                + sum(e["evaluation"]["metrics_seconds"] for e in curve),
                validation_accelerator_seconds=sum(record["accelerator_seconds"] for record in val_records),
                refresh_seconds=sum(record.get("refresh_cost", {}).get("seconds", 0)
                                    for record in train_records),
                refresh_accelerator_seconds=sum(record.get("refresh_cost", {}).get("accelerator_seconds", 0)
                                                for record in train_records),
                optimizer_calls=sum(record["optimizer_calls"] for record in train_records),
                train_rows=sum(record["rows"] for record in train_records),
                train_labels=sum(record["labels"] for record in train_records),
                host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    cost["accelerator_seconds"] = sum(cost[key] for key in ("train_accelerator_seconds",
                                                            "validation_accelerator_seconds",
                                                            "refresh_accelerator_seconds"))
    if name == "AREAD":
        cost["native_stages"] = aread.aggregate_stages(
            [stage for record in train_records for stage in record["native_stages"]])
        cost["native_optimizer_calls"] = sum(stage["optimizer_calls"] for stage in cost["native_stages"].values())
        cost["optimizer_calls_including_native"] = cost["optimizer_calls"] + cost["native_optimizer_calls"]
    receipt = dict(event="fit_complete", status="COMPLETE", key=job["key"],
                   kind="baseline", model=name, dataset=original["dataset"], seed=original["seed"],
                   lr=original["lr"], role=job["role"], cap=cap,
                   original_cap=config["max_epochs"], schedule_horizon=config["max_epochs"],
                   selected_epoch=payload["epoch"], last_epoch=epoch,
                   validation=payload["validation"], last_validation=curve[-1]["metrics"],
                   stop_reason="max_budget" if epoch == cap else "patience",
                   prefix_verified=parity["exact"], prefix_selected=parity["prefix_selected"],
                   prefix_parity_sha256=r.sha(output / "prefix_parity.json"),
                   state_sha256=chosen_hashes, selected_masks=masks,
                   selected_steps=[s["steps"] for s in snapshots], routes=routes,
                   nonpersistent_sha256=[payload_digest(b) for b in static_buffers],
                   source_sha256=payload["source_sha256"], data_identity=population.identity,
                   config=config, backend=hardware, cost=cost,
                   historical_selection_sha256=original["selection_sha256"],
                   historical_freeze_sha256=original["freeze_sha256"],
                   historical_events_sha256=original["events_sha256"],
                   historical_receipt_sha256=original["receipt_sha256"],
                   historical_selection_path=original["selection_path"],
                   original_selection_epoch=original["fit"]["best_epoch"],
                   original_state_sha256=original["state_sha256"],
                   original_selected_masks=original["fit"].get("selected_masks"),
                   payload_sha256=payload_digest(payload) if job["role"] == "primary" else None)
    r.emit(log, receipt)
    receipt["events_sha256"] = r.sha(log)
    receipt["historical_reuse"] = historical_reuse(receipt)
    write_json(output / "FIT_COMPLETE.json", receipt)
    if job["role"] == "primary":
        verify_payload(receipt, payload)
        return receipt, payload
    return receipt, None


def verify_payload(receipt, payload):
    """Verify exact ordered CPU data on deposit and readback."""
    require(receipt["role"] == "primary" and payload is not None, "No primary RAM selection")
    require(payload_digest(payload) == receipt["payload_sha256"], "RAM payload digest mismatch")
    for key in ("key", "cap", "model", "dataset", "seed", "lr", "config", "state_sha256",
                "data_identity", "source_sha256", "routes", "validation", "selected_masks"):
        require(payload[key] == receipt[key], f"RAM payload identity mismatch: {key}")
    require(payload["epoch"] == receipt["selected_epoch"], "RAM selected epoch mismatch")
    require([exp068.state_digest(s["model"]) for s in payload["selected_states"]]
            == receipt["state_sha256"], "RAM selected model state mismatch")
    require([s["steps"] for s in payload["selected_states"]] == receipt["selected_steps"],
            "RAM selected optimizer step mismatch")
    require([payload_digest(b) for b in payload["nonpersistent"]] == receipt["nonpersistent_sha256"],
            "RAM nonpersistent buffer mismatch")
    if receipt["model"] == "SDSP":
        require([scoring_masks("SDSP", s["model"]) for s in payload["selected_states"]]
                == receipt["selected_masks"], "RAM SDSP scoring mask mismatch")
    return True


def historical_reuse(receipt):
    """Return old selection provenance only when full scoring identity matches."""
    if receipt["role"] != "primary":
        return None
    if (receipt["selected_epoch"] != receipt["original_selection_epoch"]
            or receipt["state_sha256"] != receipt["original_state_sha256"]
            or receipt["selected_masks"] != receipt["original_selected_masks"]):
        return None
    seal_path = Path(receipt["historical_selection_path"])
    require(r.sha(seal_path) == receipt["historical_selection_sha256"], "Historical seal hash changed")
    seal = read_json(seal_path)
    entry = seal["matrix_entry"]
    if (seal["epoch"] != receipt["selected_epoch"] or seal["state_sha256"] != receipt["state_sha256"]
            or any(entry[key] != receipt[key] for key in ("model", "dataset", "seed", "lr", "config",
                                                        "source_sha256", "data_identity"))):
        return None
    # Nonpersistent state is derived from the same verified training input
    # and model source, and is checked to stay invariant throughout the fit.
    receipt_path = seal_path.parents[2] / f"seed_{receipt['seed']}.json"
    require(r.sha(receipt_path) == receipt["historical_receipt_sha256"], "Historical receipt hash changed")
    return dict(selection_path=str(seal_path), selection_sha256=receipt["historical_selection_sha256"],
                receipt_path=str(receipt_path), receipt_sha256=receipt["historical_receipt_sha256"],
                validation_exact=seal["validation"] == receipt["validation"], inference_count=0)


def restore_scoring_members(receipt, payload, population, train, device):
    verify_payload(receipt, payload)
    # The original final_evaluate reloads only the model state, including the
    # SDSP scoring mask and AREAD committed masks. Native continuation fields
    # are retained in RAM for authentication but discarded for inference.
    members = r.build_members(module_for(payload["model"]), payload["config"], population, train,
                              payload["seed"], payload["lr"], device, Path("."))
    for member, route, state, buffers in zip(members, payload["routes"], payload["selected_states"],
                                              payload["nonpersistent"], strict=True):
        require(dict(route=member.route, domain=member.domain, task=member.task, route_seed=member.seed)
                == route, "Restored route ordering mismatch")
        require(payload_digest(nonpersistent(member)) == payload_digest(buffers),
                "Restored nonpersistent identity mismatch")
        member.optimizer = None
        member.model.load_state_dict(state["model"], strict=True)
    require(model_hashes(members) == receipt["state_sha256"], "Restored model digest mismatch")
    if payload["model"] == "SDSP":
        require([m.model.mask_sets() for m in members] == payload["selected_masks"],
                "Restored SDSP scoring mask mismatch")
    return members


def evaluate_test(job, receipt, payload, arrays, device, claim_inference):
    """Score caller-authorized Test arrays with the exact sealed primary state.

    The supervisor owns authorization and supplying arrays. This function has
    no Test file-loading path, checks all array hashes against the frozen
    original population, and performs one original evaluator call.
    """
    verify_payload(receipt, payload)
    original = archive(job)
    require(receipt["key"] == job["key"] and receipt["source_sha256"] == original["source"]["sha256"]
            and receipt["data_identity"] == original["data_identity"], "Archived evaluation identity mismatch")
    device = torch.device(device)
    hardware = verify_backend(original["backend"], device)
    features = payload["features"]
    require(features == original["population"]["features"], "Sealed feature schema mismatch")
    verify_arrays("test", arrays, payload["data_identity"], features)
    population = FitPopulation(original["dataset"], original["population"], original["data_identity"])
    train = Packed(features, population._arrays("train"))
    members = restore_scoring_members(receipt, payload, population, train, device)
    del population, train
    test = Packed(features, arrays)
    claim_inference()
    scores, evaluation = r.evaluate(members, test, payload["config"]["batch_size"], device, coverage=True)
    require(model_hashes(members) == receipt["state_sha256"], "Inference mutated the sealed state")
    return dict(key=job["key"], model=payload["model"], dataset=payload["dataset"],
                seed=payload["seed"], epoch=payload["epoch"], state_sha256=receipt["state_sha256"],
                validation=receipt["validation"], metrics=scores, cost=evaluation, backend=hardware,
                test_split_row_fingerprint=receipt["data_identity"]["split_row_fingerprints"]["test"],
                inference_count=1)
