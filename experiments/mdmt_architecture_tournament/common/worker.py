"""Single deterministic train/eval loop for registered Scheme 2 trajectories."""

import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import random
import signal
import subprocess
from time import perf_counter

import numpy as np
import torch

from . import atomic_io
from .config import (
    BASELINES, CONTROL, METRIC_PROTOCOL, NO_ROUTER, ORIGINAL_ROOT, SELECTION_VIEW,
    SUITE_ROOT, WORKSPACE_ROOT, parse_config, resolve_config,
)
from .data_whitelist import file_sha256, load_dataset
from .ema import FastEMA
from .metrics import evaluate_cells
from .model_api import Batch
from .row_order import epoch_permutation, epoch_row_order_hash
from .seed_streams import configure_process
from .selection import select_online

_DIAGNOSTIC_KEYS = (
    "ordinary_steps", "joint_steps", "ordinary_rows",
    "assigned_rows_0", "assigned_rows_1", "assigned_rows_2",
)


class WorkerStopped(Exception):
    pass


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if device.type == "cuda":
        return {
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "current_cuda_reserved_bytes": torch.cuda.memory_reserved(device),
        }
    return {"peak_cuda_allocated_bytes": 0, "peak_cuda_reserved_bytes": 0, "current_cuda_reserved_bytes": 0}


def _process_residency(device):
    if device.type == "cpu":
        return 0
    command = ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
    lines = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout
    values = [line.split(",", 1) for line in lines.splitlines() if "," in line]
    resident = [int(mib) * 1024**2 for pid, mib in values if int(pid) == os.getpid()]
    if not resident:
        raise RuntimeError("NVML did not report this worker's GPU residency")
    return sum(resident)


def _stop_file_requested():
    for root in (ORIGINAL_ROOT, WORKSPACE_ROOT):
        path = root / "experiments" / SUITE_ROOT.name / "tournament" / "STOP.json"
        if path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("stop") is True:
            return True
    return False


def make_batch(bundle, split, positions, device, *, step_context=None):
    rows = split.indices[positions]
    x = split.x[rows]
    domain_idx = bundle.dataset_spec["columns"].index(bundle.dataset_spec["domain_column"])
    domains = x[:, domain_idx].astype(np.int64)
    ids = split.row_ids[rows]
    if step_context is not None:
        step_context.update(domain_cpu=domains, row_id_cpu=ids)
    indices = tuple(np.flatnonzero(domains == domain) for domain in range(3))

    def transfer(array):
        return torch.from_numpy(array).to(device, non_blocking=True)

    # Compute domain groups from the same CPU rows used for embeddings and masks.
    packed_indices = transfer(np.concatenate(indices))
    return Batch(
        x=transfer(x), y=transfer(split.y[rows]), domain=transfer(domains),
        row_id=transfer(ids), valid_mask=transfer(bundle.valid_cells[domains]),
        domain_indices=packed_indices.split([len(group) for group in indices]),
        step_context=step_context,
    )


def _scalar_dict(values, device):
    result = {}
    for name, value in values.items():
        scalar = torch.as_tensor(value, device=device)
        if scalar.ndim != 0 or scalar.requires_grad:
            raise ValueError(f"Expected a detached scalar for {name}")
        result[name] = scalar
    return result


def _check_logits(logits, batch):
    if logits.shape != batch.y.shape or logits.dtype != torch.float32:
        raise ValueError("Backend must return FP32 [B,2] logits")
    valid = torch.isfinite(logits) & (batch.valid_mask | (logits == 0))
    torch._assert_async(valid.all(), "Logits must be finite and exactly zero in excluded cells")


def _train_step(model, optimizer, ema, backend, config, batch, step_context):
    optimizer.zero_grad(set_to_none=True)
    result = backend.forward_batch(model, batch, training=True)
    _check_logits(result.logits, batch)
    loss, parts = backend.compute_loss(result, batch, model, config, step_context)
    if loss.ndim != 0 or loss.dtype != torch.float32:
        raise ValueError("Training loss must be a scalar in FP32")
    parts = _scalar_dict(parts, loss.device)
    combined = torch.stack((loss.detach(), *parts.values()))
    torch._assert_async(torch.isfinite(combined).all(), "Nonfinite objective")

    loss.backward()
    live = [p for p in model.parameters() if p.grad is not None]
    grads = [p.grad for p in live]
    if not grads:
        raise RuntimeError("The loss did not reach any model parameter")
    parameter_norms = torch._foreach_norm(grads)
    grad_norm = torch.linalg.vector_norm(torch.stack(parameter_norms))
    torch._assert_async(torch.isfinite(grad_norm), "Nonfinite model gradient norm")
    clip = config["grad_clip"]
    clipped = grad_norm.new_zeros((), dtype=torch.bool)
    grad_post = grad_norm
    member_norms = {}
    if clip is not None:
        per_member = backend.member_grad_norms(model, {
            id(p): norm.detach() for p, norm in zip(live, parameter_norms, strict=True)
        })
        count = 1 if config["arm"] == CONTROL else config["member_count"]
        if (per_member.shape != (count,) or per_member.dtype != torch.float32
                or per_member.device != grad_norm.device or per_member.requires_grad):
            raise ValueError("Expected detached FP32 trigger norms on the training device")
        torch._assert_async(torch.isfinite(per_member).all(), "Nonfinite member gradient norm")
        clipped = (per_member > clip).any()
        coefficient = (clip / (grad_norm + 1e-6)).clamp(max=1.0)
        coefficient = torch.where(clipped, coefficient, 1.0)
        torch._foreach_mul_(grads, coefficient)
        grad_post = grad_norm * coefficient
        member_norms = {f"grad_norm_private_{k}_pre": norm for k, norm in enumerate(per_member.unbind())}

    optimizer.step()
    backend.post_optimizer_step(model, optimizer, step_context)
    ema.update()
    with torch.no_grad():
        diagnostic = _scalar_dict(
            backend.collect_diagnostics(model, result, batch, parts, step_context["epoch"]),
            loss.device,
        )
    objectives = {"loss": loss.detach(), **parts}
    norms = {"grad_norm_pre": grad_norm, "grad_norm_post": grad_post, "clipped_updates": clipped,
             **member_norms}
    return objectives, norms, diagnostic


def _summed_scalars(totals, values, weight=1):
    if not values and totals is None:
        return None
    keys = tuple(values)
    if totals is not None and totals[0] != keys:
        raise ValueError("Scalar names changed within the trajectory")
    scaled = torch.stack(tuple(values.values())).to(dtype=torch.float64) * weight
    if totals is None:
        return keys, scaled
    totals[1].add_(scaled)
    return totals


def _flush_scalars(totals):
    if totals is None:
        return {}
    keys, tensor = totals
    values = tensor.cpu().tolist()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite epoch reduction")
    return dict(zip(keys, values, strict=True))


def _rng_state(device, model):
    numpy_state = np.random.get_state()
    local = getattr(model, "dropout_generator", None)
    return (
        random.getstate(), (numpy_state[0], numpy_state[1].tobytes(), *numpy_state[2:]),
        torch.get_rng_state().numpy().tobytes(),
        torch.cuda.get_rng_state(device).numpy().tobytes() if device.type == "cuda" else None,
        local.get_state().numpy().tobytes() if local is not None else None,
    )


@torch.inference_mode()
def _probabilities(model, bundle, backend, device, batch_size, stopped, limit=None, *, validation_aux=None):
    before = _rng_state(device, model)
    model.eval()
    split = bundle.evaluation
    count = len(split.indices) if limit is None else min(limit, len(split.indices))
    probabilities = torch.empty((count, 2), dtype=torch.float32, device=device)
    aux_keys = getattr(backend, "VALIDATION_AUX_KEYS", ()) if validation_aux is not None else ()
    for start in range(0, count, batch_size):
        stopped()
        end = min(start + batch_size, count)
        batch = make_batch(bundle, split, slice(start, end), device)
        output = backend.forward_batch(model, batch, training=False)
        _check_logits(output.logits, batch)
        probabilities[start:end].copy_(output.logits.sigmoid())
        for key in aux_keys:
            if start == 0 and key in output.aux:
                value = output.aux[key]
                validation_aux[key] = value.new_empty((count, *value.shape[1:]))
            if (key in output.aux) != (key in validation_aux):
                raise ValueError(f"Validation auxiliary {key} changed within the split")
            if key in validation_aux:
                validation_aux[key][start:end].copy_(output.aux[key].detach())
    result = probabilities.cpu().numpy()
    if _rng_state(device, model) != before:
        raise RuntimeError("Evaluation advanced a training RNG stream")
    return result


def _evaluate(model, ema, bundle, backend, device, config, stopped, *, smoke=False):
    batch_size = config["batch_size"]
    limit = batch_size if smoke else None
    metrics = {}
    validation = {}
    rows = 0
    inference_seconds = metric_seconds = 0.0
    if not smoke:
        split = bundle.evaluation
        schema = bundle.dataset_spec
        domain_index = schema["columns"].index(schema["domain_column"])
        domain = split.x[split.indices, domain_index].astype(np.int64)
        mask = bundle.valid_cells[domain]
        labels = split.y[split.indices]
    for view, network in (("online", model), ("ema", ema.model)):
        aux = {}
        started = perf_counter()
        probabilities = _probabilities(
            network, bundle, backend, device, batch_size, stopped, limit,
            validation_aux=None if smoke else aux,
        )
        inference_seconds += perf_counter() - started
        rows += len(probabilities)
        if not smoke:
            started = perf_counter()
            metrics[view] = evaluate_cells(labels, probabilities, domain, mask)
            validation[view] = backend.validation_diagnostics(aux, labels, domain, mask) if aux else {}
            metric_seconds += perf_counter() - started
    return metrics, validation, rows, inference_seconds, metric_seconds


def _diagnostics(sums, snapshot, validation, valid_cells, epoch, arm, clip_fraction, streak):
    values = {"sums": sums, "validation": validation, **snapshot}
    alerts = []

    def flag(condition, code, *, expected=False):
        if condition:
            alerts.append({"code": code, "expected": expected})

    def flag_streak(condition, code, length, *, expected=False):
        streak[code] = streak.get(code, 0) + 1 if condition else 0
        flag(streak[code] >= length, code, expected=expected)

    fractions = []
    online = validation["online"]
    if arm != CONTROL:
        for cell in valid_cells:
            cosine = online[f"{cell}_member_cosine"]
            flag_streak(cosine is not None and cosine > 0.995, f"{cell}_MEMBER_COSINE", 5)
        flag_streak(online["router_entropy"] > 0.999, "ROUTER_ENTROPY", 3, expected=arm == NO_ROUTER)
        for k in range(3):
            flag_streak(online[f"router_weight_{k}"] < 1e-4, f"ROUTER_WEIGHT_{k}", 3)
            flag(epoch >= 6 and snapshot[f"private_shared_norm_ratio_{k}"] < 1e-4,
                 f"PRIVATE_SHARED_NORM_RATIO_{k}")
            fraction = sums[f"assigned_rows_{k}"] / sums["ordinary_rows"]
            values[f"assignment_fraction_{k}"] = fraction
            fractions.append(fraction)
    collapse = any(not alert["expected"] for alert in alerts)
    for k, fraction in enumerate(fractions):
        flag(abs(fraction - 1 / 3) > 0.03, f"ASSIGNMENT_IMBALANCE_{k}")
        flag(epoch == 10 and online[f"member_{k}_macro_auc"] < 0.5, f"MEMBER_AUC_E10_{k}")
    flag(clip_fraction > 0.2, "FREQUENT_CLIP")
    return values, alerts, collapse


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _state_hash(model):
    hasher = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().numpy()
        hasher.update(f"{name}|{array.dtype}|{array.shape}|".encode("utf-8"))
        hasher.update(array.tobytes(order="C"))
    return hasher.hexdigest()


def _source_hashes(config, backend):
    common = SUITE_ROOT / "common"
    paths = [common / file for file in (
        "__init__.py", "atomic_io.py", "config.py", "data_whitelist.py", "ema.py", "metrics.py",
        "model_api.py", "row_order.py", "seed_streams.py", "selection.py", "worker.py",
    )]
    if config["family"] == "scheme_2":
        paths.extend(SUITE_ROOT / "scheme_2" / file for file in (
            "__init__.py", "model.py", "losses.py", "optimizer.py", "member_schedule.py",
            "diagnostics.py", "config.yaml", "examples/train.py",
        ))
    else:
        paths.extend([common / "baseline_worker.py", common / "examples/train.py"])
    hashes = {str(path.relative_to(SUITE_ROOT)): file_sha256(path) for path in paths}
    dependencies = getattr(backend, "SOURCE_HASHES", {})
    hashes.update(dependencies() if callable(dependencies) else dependencies)
    return hashes


def _optimizer_audit(model, optimizer, config):
    params = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    seen = set()
    groups = []
    if type(optimizer) is not torch.optim.Adam:
        raise ValueError("The registered optimizer is torch.optim.Adam")
    for index, group in enumerate(optimizer.param_groups):
        name = group.get("name", f"group_{index}")
        wd = config["weight_decay"]
        if config["family"] == "scheme_2" and name == "no_decay":
            wd = 0.0
        if (group["lr"], group["betas"], group["eps"], group["weight_decay"]) != (
            config["lr"], config["betas"], config["eps"], wd,
        ) or group.get("decoupled_weight_decay", False):
            raise ValueError(f"Optimizer settings differ from the registered protocol in {name}")
        names = []
        for p in group["params"]:
            key = id(p)
            if key in seen or key not in params:
                raise ValueError(f"Duplicate or unexpected optimizer parameter in {name}")
            names.append(params[key])
            seen.add(key)
        groups.append(dict(name=name, tensors=len(names), parameter_names=names,
                           parameters=sum(p.numel() for p in group["params"]), weight_decay=wd))
    if seen != params.keys():
        raise ValueError("Optimizer groups must partition the trainable parameters")
    if config["family"] == "scheme_2" and [group["name"] for group in groups] != [
        "embedding_full", "dense_weights", "no_decay",
    ]:
        raise ValueError("The Scheme 2 optimizer group order is fixed")
    return groups


def _trajectory_manifest(config, bundle, backend, model, optimizer, device, initial_state_hash, average_buffers):
    source_hashes = _source_hashes(config, backend)
    source_id = _hash_json(source_hashes)
    fit = bundle.fit
    evaluation = bundle.evaluation
    data = dict(
        data_hash=bundle.data_hash, fit_row_id_hash=fit.row_id_hash,
        eval_row_id_hash=evaluation.row_id_hash, valid_cells=list(evaluation.supports),
        supports={"fit": fit.supports, "evaluation": evaluation.supports},
        fit_rows=len(fit.indices), eval_rows=len(evaluation.indices),
        test_access_count=bundle.test_access_count,
    )
    runtime_cfg = {key: value for key, value in config.items()
                   if key not in ("stage", "output", "device", "attempt_reason")}
    config_id = _hash_json(runtime_cfg)
    trajectory_id = _hash_json({
        "source_id": source_id, "config_id": config_id, "initial_state_hash": initial_state_hash, **data,
    })
    scheme_audit = {}
    if config["family"] == "scheme_2":
        scheme_audit = {
            "assignment_hash": backend.ASSIGNMENT_HASH,
            "parameter_counts": backend.parameter_counts(model),
        }
    return {
        **config, **data, **scheme_audit, "provenance_lock": bundle.file_hashes,
        "source_hashes": source_hashes, "source_id": source_id,
        "config_id": config_id, "trajectory_id": trajectory_id,
        "initial_state_hash": initial_state_hash, "feature_schema": bundle.dataset_spec,
        "metric_protocol": METRIC_PROTOCOL, "selection_view": SELECTION_VIEW,
        "metrics": {
            "auc": "float64 average-tie ranks over FP32 sigmoid probabilities",
            "logloss": "float64 probability log terms floored at -100",
            "macro": "unweighted eligible cell means",
            "traffic": f"natural-support weighted mean over {len(evaluation.supports)} eligible cells",
            "pooled": "AUC per task, equal-task mean AUC, row-task weighted LogLoss",
            "selection": "earliest full-precision online Macro AUC maximum; EMA read at same epoch",
        },
        "optimizer_groups": _optimizer_audit(model, optimizer, config),
        "ema_average_buffers": average_buffers,
        "rng": {"method": "mdmt_architecture_tournament|v1|dataset|family|seed|namespace",
                "row_order": "PCG64(SeedSequence([seed,1,1,1,epoch]))",
                "process_seed": config["seed"], "init_seed": config["init_seed"],
                "dropout_seed": config["dropout_seed"],
                "dropout_generator": "local_device" if config["family"] == "scheme_2" else "default_torch"},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None},
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
    }


def _train_epoch(model, optimizer, ema, bundle, backend, config, device, epoch, stopped):
    model.train()
    batch_size = config["batch_size"]
    positions = epoch_permutation(len(bundle.fit.indices), config["seed"], epoch)
    order_hash = epoch_row_order_hash(bundle.fit.row_ids[bundle.fit.indices[positions]])
    limit = config["preflight_steps"] or (1 if config["smoke"] else None)
    num_rows = len(positions) if limit is None else min(len(positions), limit * batch_size)
    train_started = perf_counter()
    warmup_seconds = 0.0
    residency = 0
    ema_before = ema.updates
    totals = objectives = diagnostics = None
    for index, start in enumerate(range(0, num_rows, batch_size), start=1):
        stopped()
        step = {"epoch": epoch, "batch_ordinal": index, "optimizer_step": ema.updates + 1}
        batch = make_batch(
            bundle, bundle.fit, positions[start:min(start + batch_size, num_rows)], device,
            step_context=step if config["family"] == "scheme_2" else None,
        )
        losses, norms, stats = _train_step(model, optimizer, ema, backend, config, batch, step)
        labels = batch.valid_mask.sum()
        weight = 1 if config["family"] == "hypergate_wd" else labels
        objectives = _summed_scalars(objectives, losses, weight=weight)
        totals = _summed_scalars(totals, {**norms, "valid_labels": labels})
        diagnostics = _summed_scalars(diagnostics, stats)
        if limit is not None and index == 1:
            _sync(device)
            warmup_seconds = perf_counter() - train_started
            residency = _process_residency(device)
            timed_started = perf_counter()
    _sync(device)
    if limit is None:
        train_seconds = perf_counter() - train_started
    else:
        train_seconds = warmup_seconds + (perf_counter() - timed_started)
        residency = max(residency, _process_residency(device))
    stopped()
    steps = (num_rows + batch_size - 1) // batch_size
    if ema.updates - ema_before != steps or (limit is not None and steps != limit):
        raise RuntimeError("Optimizer and EMA step counts diverged")
    scalars = _flush_scalars(totals)
    label_count = int(scalars["valid_labels"])
    tail_rows = num_rows % batch_size or batch_size
    if limit is None and label_count != sum(cell["rows"] for cell in bundle.fit.supports.values()):
        raise RuntimeError("The epoch visited an unexpected number of eligible labels")
    denominator = steps if config["family"] == "hypergate_wd" else label_count
    objective_values = {name: value / denominator for name, value in _flush_scalars(objectives).items()}
    stats = _flush_scalars(diagnostics)
    if config["family"] == "scheme_2":
        if stats.keys() != set(_DIAGNOSTIC_KEYS) or any(
            value < 0 or int(value) != value for value in stats.values()
        ):
            raise ValueError("Scheme 2 emitted invalid additive counts")
        stats = {name: int(value) for name, value in stats.items()}
        period = config["joint_period"]
        wide = config["arm"] == CONTROL
        expected_joint = 0 if wide else ema.updates // period - ema_before // period
        assigned_rows = [stats[f"assigned_rows_{k}"] for k in range(config["member_count"])]
        expected_ordinary_rows = 0 if wide else num_rows - batch_size * expected_joint
        if not wide and ema.updates % period == 0:
            expected_ordinary_rows += batch_size - tail_rows
        if (stats["joint_steps"] != expected_joint or stats["ordinary_steps"] != steps - expected_joint
                or sum(assigned_rows) != stats["ordinary_rows"]
                or stats["ordinary_rows"] != expected_ordinary_rows
                or (limit is None and not wide and not all(assigned_rows))):
            raise ValueError("Step or assignment counts do not match the registered schedule")
    train = {
        "rows": num_rows, "valid_labels": label_count, "tail_rows": tail_rows,
        "updates": steps, "forwards": steps, "backwards": steps, "ema_updates": steps,
        "clip_fraction": scalars["clipped_updates"] / steps,
        "clipped_updates": int(scalars["clipped_updates"]),
        "grad_norm_pre_mean": scalars["grad_norm_pre"] / steps,
        "grad_norm_post_mean": scalars["grad_norm_post"] / steps,
        "objective_reduction": "optimizer_step_mean" if config["family"] == "hypergate_wd" else "eligible_label_mean",
        "objectives": objective_values,
        **{f"{name}_mean": value / steps for name, value in scalars.items()
           if name.startswith("grad_norm_private_")},
    }
    return train, stats, order_hash, train_seconds, warmup_seconds, residency


def _preflight(out, config, model, optimizer, ema, bundle, backend, device, started,
               setup_seconds, logging_seconds, stopped):
    train, stats, _, train_seconds, warmup, resident = _train_epoch(
        model, optimizer, ema, bundle, backend, config, device, 1, stopped,
    )
    _, _, val_rows, val_seconds, metric_seconds = _evaluate(
        model, ema, bundle, backend, device, config, stopped, smoke=config["smoke"],
    )
    stopped()
    atomic_io.write_json(out / "preflight.json", {
        "mode": "smoke" if config["smoke"] else "benchmark",
        **{k: config[k] for k in ("dataset", "arm", "seed", "split_protocol", "device")},
        "steps": train["updates"], "rows": train["rows"],
        **{key: stats[key] for key in ("ordinary_steps", "joint_steps") if key in stats},
        "setup_seconds": setup_seconds, "warmup_seconds": warmup,
        "train_seconds": train_seconds, "train_rows_per_second": train["rows"] / train_seconds,
        "validation_rows": val_rows, "validation_seconds": val_seconds,
        "validation_rows_per_second": val_rows / val_seconds,
        "metric_seconds": metric_seconds, "logging_seconds": logging_seconds,
        "wall_seconds": perf_counter() - started, **_memory(device),
        "nvml_process_bytes": max(resident, _process_residency(device)),
        "test_access_count": bundle.test_access_count,
    })


def _finish(out, rows, manifest, stopped):
    if len(rows) != manifest["epochs"] or any(
        not (out / f"epoch_{epoch:03d}.json").is_file()
        for epoch in range(1, manifest["epochs"] + 1)
    ):
        raise ValueError("A completion receipt requires the full epoch sequence")
    stopped()
    selected = select_online(rows)
    flattened = [
        {"epoch": row["epoch"], "epoch_row_order_hash": row["epoch_row_order_hash"],
         **{f"{view}_{key}": value for view in ("online", "ema") for key, value in row[view].items()}}
        for row in rows
    ]
    csv_path = out / "validation_epochs.csv"
    atomic_io.write_csv(csv_path, tuple(flattened[0]), flattened)
    diagnostic_rows = []

    def flatten(values, prefix=""):
        for name, value in values.items():
            key = prefix + name
            if isinstance(value, dict):
                yield from flatten(value, "sum_" if key == "sums" else key + "_")
            else:
                yield key, value

    for row in rows:
        scalars = flatten(row["diagnostics"])
        diagnostic_rows.extend(
            dict(epoch=row["epoch"], scalar=key, value=value, alert="", expected="")
            for key, value in scalars
        )
        diagnostic_rows.extend(
            dict(epoch=row["epoch"], scalar="", value="", alert=flag["code"], expected=flag["expected"])
            for flag in row["alerts"]
        )
    diagnostics_path = out / "diagnostic_scalars.csv"
    atomic_io.write_csv(diagnostics_path, ("epoch", "scalar", "value", "alert", "expected"), diagnostic_rows)
    stopped()

    def endpoint(epoch):
        return {key: rows[epoch - 1][key] for key in ("epoch", "online", "ema")}

    receipt = {
        **{key: manifest[key] for key in ("epochs", "source_id", "config_id", "trajectory_id", "test_access_count")},
        "selected_epoch": selected, "selected": endpoint(selected), "e10": endpoint(10), "e50": endpoint(50),
        "validation_epochs_csv_sha256": file_sha256(csv_path),
    }
    if manifest.get("family") == "scheme_2":
        receipt["diagnostic_scalars_csv_sha256"] = file_sha256(diagnostics_path)
        receipt["epoch_json_sha256"] = {
            filename: file_sha256(out / filename)
            for filename in (f"epoch_{epoch:03d}.json" for epoch in range(1, manifest["epochs"] + 1))
        }
    stopped()
    atomic_io.write_json(out / "_SUCCESS.json", receipt)


def run(config, backend):
    if config["arm"] in BASELINES:
        raise ValueError("Shared baseline records are produced once by Scheme 1")
    input_keys = inspect.signature(resolve_config).parameters
    if config != resolve_config(**{key: config[key] for key in input_keys}):
        raise ValueError("Worker requires a registered resolved configuration")
    if config["arm"] not in getattr(backend, "SUPPORTED_ARMS", (config["arm"],)):
        raise ValueError(f"This entry point does not implement arm {config['arm']}")
    started = perf_counter()
    out = Path(config["output"])
    device = torch.device(config["device"])
    cancelled = False
    bundle = None
    directory_fd = None

    def signal_stop(signum, frame):
        nonlocal cancelled
        cancelled = True

    def stopped():
        if cancelled:
            _sync(device)
            raise WorkerStopped("Worker stopped at an atomic operation boundary")

    signals = (signal.SIGINT, signal.SIGTERM)
    old_handlers = {signum: signal.signal(signum, signal_stop) for signum in signals}
    try:
        if _stop_file_requested():
            raise WorkerStopped("Tournament stop control is active")
        configure_process(config["seed"])
        if device.type == "cuda":
            if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
                raise RuntimeError(f"Registered device {device} is unavailable")
            torch.cuda.set_device(device)
        bundle = load_dataset(config["data_manifest"], config["dataset"], config["split_protocol"])
        assert bundle.test_access_count == 0
        stopped()
        atomic_io.output_path(out / "run_manifest.json")
        existing = out.exists()
        out.mkdir(parents=True, exist_ok=config["stage"] != 0)
        directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing_entries = list(out.iterdir())
        if (existing or existing_entries) and (
            not existing_entries or any(
                entry.name not in ("stage0_bench", "stage0_smoke")
                or not entry.is_dir() or entry.is_symlink()
                for entry in existing_entries
            )
        ):
            raise FileExistsError(f"Formal or interrupted artifacts already exist in {out}")

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["init_seed"])
            model = backend.build_model(bundle.dataset_spec, config, seed=config["init_seed"], device="cpu")
        initial_state_hash = _state_hash(model)
        model = model.to(device)
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError("Training parameters must be in FP32")
        average_buffers = tuple(getattr(backend, "EMA_AVERAGE_BUFFERS", ()))
        ema = FastEMA(model, config["ema_rho"], average_buffers)
        optimizer = backend.build_optimizer(model, config)
        torch.manual_seed(config["dropout_seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed(config["dropout_seed"])

        manifest = _trajectory_manifest(
            config, bundle, backend, model, optimizer, device, initial_state_hash, average_buffers,
        )
        setup_seconds = perf_counter() - started
        logging_started = perf_counter()
        atomic_io.write_json(out / "run_manifest.json", manifest)
        logging_seconds = perf_counter() - logging_started

        with torch.autocast(device_type=device.type, enabled=False):
            if config["stage"] == 0:
                _preflight(out, config, model, optimizer, ema, bundle, backend,
                           device, started, setup_seconds, logging_seconds, stopped)
                return
            rows, streak = [], {}
            for epoch in range(1, config["epochs"] + 1):
                stopped()
                wall_started = perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                train, sums, order_hash, train_seconds, _, _ = _train_epoch(
                    model, optimizer, ema, bundle, backend, config, device, epoch, stopped,
                )
                with torch.no_grad():
                    snapshot = backend.epoch_diagnostics(model)
                metrics, validation, val_rows, val_seconds, metric_seconds = _evaluate(
                    model, ema, bundle, backend, device, config, stopped,
                )
                diagnostics, alerts, collapse = _diagnostics(
                    sums, snapshot, validation, bundle.evaluation.supports, epoch,
                    config["arm"], train["clip_fraction"], streak,
                )
                memory = {**_memory(device), "nvml_process_bytes": _process_residency(device)}
                record = {
                    "epoch": epoch, "epoch_row_order_hash": order_hash, "train": train,
                    **metrics, "diagnostics": diagnostics, "alerts": alerts,
                    "unexpected_collapse": collapse,
                    "module_status": "MODULE_COLLAPSE" if collapse else "OK",
                    "timing": {
                        "train_seconds": train_seconds, "eval_seconds": val_seconds,
                        "eval_rows": val_rows, "metric_seconds": metric_seconds,
                        "wall_seconds": perf_counter() - wall_started,
                    },
                    "memory": memory,
                }
                stopped()
                atomic_io.write_json(out / f"epoch_{epoch:03d}.json", record)
                rows.append(record)
            _finish(out, rows, manifest, stopped)
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        if bundle is not None:
            assert bundle.test_access_count == 0
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


def main(backend):
    config = parse_config()
    try:
        run(config, backend)
    except WorkerStopped as error:
        print(error, flush=True)
        return 130
    return 0
