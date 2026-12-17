"""Train-only MMFI single-step replay and CUDA index_select diagnostic."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from research_report.published_models_20261215.recheck import launch as launcher

from .... import runner
from ....data import IDENTITY_FIELDS, Packed, audited_data, exp068, read_json
from ...run import REPO, resolve_group, source_record

GPU = "GPU-2a59fb49-6bef-5320-74ab-ffb24d056908"
WORKSPACE = ":4096:8"
TASK = "mmfi-kuairand-2022-repeat"
TRAIN_FEATURES_SHA256 = "7e1bc92cba1415f6f3460ad02ec80e378a38ce6e63d0009ae763ec003a6d3386"
SEED, SIZE, BATCHES, LOCAL_TRIALS = 2022, 2048, 3, 8
MIB = 1024**2
ALLOCATOR = launcher.ALLOCATOR_MIB["MMFI"]["kuairand"]
RESERVE = ALLOCATOR + launcher.MIN_NON_ALLOCATOR_MIB


def record(stream, event, **values):
    stream.write(json.dumps(dict(event=event, **values), allow_nan=False) + "\n")
    stream.flush()


def load_train(path):
    manifest_path = path / "manifest.json"
    train_paths = [path / f"train_{name}.npy" for name in ("x", "y", "row_ids")]
    if any(file.is_symlink() or not file.is_file() for file in (manifest_path, *train_paths)):
        raise ValueError("Expected a local manifest and the three Train cache files")
    manifest = read_json(manifest_path)
    source = exp068.load_protocol()["datasets"]["kuairand"]["source"]
    identity = {key: manifest[key] for key in IDENTITY_FIELDS}
    if (manifest["dataset"], manifest["split_id"]) != ("kuairand", "original") or (
        identity != {key: source[key] for key in IDENTITY_FIELDS}
    ):
        raise ValueError("Expected the frozen KuaiRand population")
    features = manifest["features"]
    feature_json = json.dumps(features, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(feature_json.encode()).hexdigest() != TRAIN_FEATURES_SHA256:
        raise ValueError("Unexpected KuaiRand cache feature specification")
    arrays = tuple(np.load(file, mmap_mode="c", allow_pickle=False) for file in train_paths)
    fingerprint = audited_data.split_row_fingerprint(*arrays)
    if fingerprint != identity["split_row_fingerprints"]["train"]:
        raise ValueError("Frozen KuaiRand Train fingerprint mismatch")
    population = SimpleNamespace(manifest=manifest, identity=identity, features=features)
    return population, Packed(features, arrays), fingerprint


def copied(tensor):
    return tensor.detach().to("cpu", copy=True) if tensor is not None else None


def summary(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return {key: summary(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [summary(item) for item in value]
    return value


def digest(value):
    return exp068.digest(summary(value))


def difference(left, right):
    if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
        if left is None and right is None:
            return None
        if not isinstance(left, torch.Tensor) and not isinstance(right, torch.Tensor) and left == right:
            return None
        return dict(elements=None, max_abs=None, reason="presence_or_metadata")
    if left.shape != right.shape or left.dtype != right.dtype:
        return dict(elements=None, max_abs=None, reason="shape_or_dtype")
    a, b = (tensor.detach().cpu().numpy().ravel() for tensor in (left, right))
    width = a.dtype.itemsize
    changed = (a.view(np.uint8).reshape(-1, width) != b.view(np.uint8).reshape(-1, width)).any(1)
    count = int(changed.sum())
    if count == 0:
        return None
    a, b = a[changed].astype(np.float64), b[changed].astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    return dict(elements=count, max_abs=float(np.abs(a - b).max()) if finite.all() else None,
                nonfinite_elements=count - int(finite.sum()))


def compare(left, right):
    result = {}
    first = None
    for stage, tensors in left.items():
        other = right[stage]
        if tensors.keys() != other.keys():
            raise RuntimeError(f"Unpaired observation keys in {stage}")
        differences = {name: diff for name, value in tensors.items()
                       if (diff := difference(value, other[name])) is not None}
        result[stage] = dict(byte_equal=not differences, differences=differences)
        if differences and first is None:
            first = dict(stage=stage, tensor=next(iter(differences)))
    return dict(first_difference=first, stages=result)


def extra_buffers(member):
    # Member.snapshot already includes persistent buffers, including BatchNorm.
    return {f"{base}.{name}".lstrip("."): owner._buffers[name]
            for base, owner in member.model.named_modules()
            for name in sorted(owner._non_persistent_buffers_set)}


def snapshot(member):
    state = member.snapshot()
    state["nonpersistent_buffers"] = {name: copied(value)
                                     for name, value in extra_buffers(member).items()}
    return state


def restore(member, state, device):
    member.restore(state)
    with torch.no_grad():
        for name, value in extra_buffers(member).items():
            value.copy_(state["nonpersistent_buffers"][name])
    exp068.restore_rng(member.random_state, device)


def live_rng(member, device):
    rng = exp068.rng_state(device)
    return {name: digest(value) for name, value in
            dict(rng, shuffle=member.generator.get_state()).items()}


def hooks(model, forward, backward, stack):
    def observe_grad(name):
        def observe(grad):
            backward[name] = copied(grad)
        return observe

    def embedding(_module, _args, output):
        forward["E"] = copied(output)
        stack.callback(output.register_hook(observe_grad("dL/dE")).remove)

    def pair_input(_module, args):
        # The tensor hook sees contributions from the bottom and the direct readout.
        stack.callback(args[0].register_hook(observe_grad("G")).remove)

    def dropout(name):
        def observe(_module, args, output):
            inputs = copied(args[0])
            outputs = copied(output)
            nonzero = inputs != 0
            forward[f"{name}.input"] = inputs
            forward[f"{name}.output"] = outputs
            forward[f"{name}.eligible"] = nonzero
            forward[f"{name}.retained"] = nonzero & (outputs != 0)
        return observe

    def batch_norm(name):
        def observe(module, _args, _output):
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                forward[f"{name}.{key}"] = copied(getattr(module, key))
        return observe

    stack.callback(model.pairs.embedding.register_forward_hook(embedding).remove)
    stack.callback(model.pairs.bottom.register_forward_pre_hook(pair_input).remove)
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            stack.callback(module.register_forward_hook(dropout(name)).remove)
        elif isinstance(module, torch.nn.BatchNorm1d):
            stack.callback(module.register_forward_hook(batch_norm(name)).remove)


def operator_error(log, error, stage, event, **context):
    message = str(error)
    match = re.search(r"(?:aten::[\w.:]+|\b[\w.]+(?= does not have a deterministic implementation))",
                      message)
    operator = match.group(0) if match else context.pop("known_operator", None)
    if operator is None and "CuBLAS" in message:
        operator = "cuBLAS"
    record(log, event, strict=True, phase=stage, operator=operator,
           error_type=type(error).__name__, error=message, **context)


def replay(member, batch, batch_values, initial, initial_hash, input_hash, index, strict, copy,
           device, log, counts):
    torch.use_deterministic_algorithms(strict, warn_only=False)
    restore(member, initial, device)
    model = member.model
    optimizer = member.optimizer
    optimizer.zero_grad(set_to_none=True)
    before_rng = live_rng(member, device)
    restored = snapshot(member)
    restored["rng"] = exp068.rng_state(device)
    actual = digest(restored)
    actual_input = digest(batch_values)
    if actual != initial_hash or actual_input != input_hash:
        record(log, "invalid_pair", batch=index, strict=strict, copy=copy,
               expected_state=initial_hash, state=actual, expected_input=input_hash, input=actual_input)
        raise RuntimeError("Replay start state or batch input differs")

    forward, observed_grad = {}, {}
    phase = "forward"
    try:
        with ExitStack() as stack:
            hooks(model, forward, observed_grad, stack)
            output = model(batch)
            losses = model.training_loss(batch, output, epoch=1, batch_index=index)
            forward.update(logits=copied(runner.logits(output)))
            forward.update({name: copied(value) for name, value in losses.items()})
            forward["rng"] = digest(live_rng(member, device))
            phase = "backward"
            losses["loss"].backward()
            backward = {name: observed_grad[name] for name in ("G", "dL/dE")}
            backward.update({name: copied(parameter.grad)
                             for name, parameter in model.named_parameters()})
            backward["rng"] = digest(live_rng(member, device))
            phase = "update"
            optimizer.step()
    except RuntimeError as error:
        if not strict or isinstance(error, torch.OutOfMemoryError):
            raise
        operator_error(log, error, phase, "strict_replay_error", batch=index, copy=copy)
        return None

    member.steps += 1
    counts[str(strict).lower()] += 1
    member.random_state = exp068.rng_state(device)
    after_rng = live_rng(member, device)
    update = {f"parameter.{name}": copied(parameter)
              for name, parameter in model.named_parameters()}
    for name, parameter in model.named_parameters():
        update.update({f"adam.{name}.{key}": copied(value)
                       for key, value in optimizer.state[parameter].items()})
    update.update(steps=member.steps, rng=digest(after_rng))
    observations = dict(forward=forward, backward=backward, update=update)
    scalars = {name: float(forward[name]) for name in losses}
    if not all(map(math.isfinite, scalars.values())):
        raise RuntimeError(f"Nonfinite training BCE: {scalars}")
    record(log, "replay", batch=index, strict=strict, copy=copy, start_state=actual,
           input=actual_input, rng_before=before_rng, rng_after=after_rng,
           bce=scalars, tensors=summary(observations))
    return observations


def local_probe(operands, device, log, monitor):
    if operands is None:
        record(log, "local_unavailable", reason="No finite nonzero G for the selected batch")
        return False
    batch, embedded, upstream, scale, indices = operands
    torch.use_deterministic_algorithms(False)
    embedded, upstream, scale, indices = (value.to(device) for value in
                                          (embedded, upstream, scale, indices))
    left, right = (embedded.index_select(1, index).detach().requires_grad_() for index in indices)
    cotangents = torch.autograd.grad(left * right * scale, (left, right), grad_outputs=upstream)
    strict_error = False
    for side, index, cotangent in zip(("left", "right"), indices, cotangents, strict=True):
        counts = torch.bincount(index.cpu(), minlength=embedded.shape[1]).tolist()
        if max(counts) < 2:
            raise RuntimeError(f"The {side} pair indices have no repeated destination")
        record(log, "local_operands", batch=batch, side=side, E=summary(embedded),
               G=summary(upstream), pair_scale=summary(scale), indices=summary(index),
               index_multiplicity=counts, cotangent=summary(cotangent))
        references = []
        for strict in (False, True):
            torch.use_deterministic_algorithms(strict, warn_only=False)
            reference = None
            for trial in range(LOCAL_TRIALS):
                monitor.check()
                try:
                    leaf = embedded.detach().requires_grad_()
                    grad, = torch.autograd.grad(leaf.index_select(1, index), leaf,
                                                grad_outputs=cotangent)
                except RuntimeError as error:
                    if not strict or isinstance(error, torch.OutOfMemoryError):
                        raise
                    operator_error(log, error, "index_select_backward", "strict_local_error",
                                   batch=batch, side=side, trial=trial, known_operator="index_select")
                    strict_error = True
                    break
                result = copied(grad)
                if reference is None:
                    reference = result
                delta = difference(reference, result)
                record(log, "local_trial", batch=batch, side=side, strict=strict, trial=trial,
                       gradient=summary(result), byte_equal=delta is None, difference=delta)
            references.append(reference)
        if all(value is not None for value in references):
            delta = difference(*references)
            record(log, "local_cross_mode", batch=batch, side=side,
                   byte_equal=delta is None, difference=delta)
    return strict_error


def full_replays(member, train, cfg, device, log, monitor, counts):
    model = member.model
    model.train()
    if (model.num_domains, model.num_tasks, model.hard_sparse, model.dense_fields) != (3, 2, True, []):
        raise RuntimeError("Expected the native MMFI hard-sparse KuaiRand model")
    dropout = [layer.p for layer in model.modules() if isinstance(layer, torch.nn.Dropout)]
    if (dropout != [.2] * (2 * len(cfg["tower_widths"]))
            or any(param.dtype != torch.float32 for param in model.parameters())):
        raise RuntimeError("Unexpected tower dropout or training precision")
    indices = copied(model.pair_indices)
    if indices.shape != (2, model.num_pairs) or any(
        int(row.min()) < 0 or int(row.max()) >= model.num_fields
        or int(row.unique().numel()) == row.numel() for row in indices
    ):
        raise RuntimeError("Unexpected MMFI pair indices")
    record(log, "initial_state", sha256=digest(snapshot(member)))
    iterator = runner.batches(member, train, member.positions(train), SIZE, device, shuffle=cfg["shuffle"])
    strict_available = True
    first = selected = None
    selected_batch = None
    for index in range(BATCHES):
        monitor.check()
        batch = next(iterator)
        if (batch.rows.shape != (SIZE,) or batch.y.shape != (SIZE, 2)
                or copied(batch.domain).unique().tolist() != [0, 1, 2]):
            raise RuntimeError(f"Expected a full three-domain batch at index {index}")
        batch_values = dict(rows=batch.rows, x=batch.x, y=batch.y, domain=batch.domain)
        input_hash = digest(batch_values)
        initial = snapshot(member)
        initial_hash = digest(initial)
        record(log, "batch", batch=index, row_ids=batch.rows.tolist(), input=input_hash,
               input_tensors=summary(batch_values), start_state=initial_hash)
        off = []
        for copy in range(2):
            monitor.check()
            off.append(replay(member, batch, batch_values, initial, initial_hash, input_hash,
                              index, False, copy, device, log, counts))
            if copy == 0:
                advance = snapshot(member)
        off_report = compare(*off)
        record(log, "comparison", batch=index, strict=False, **off_report)
        pair = off[0]
        g = pair["backward"]["G"].numpy()
        operands = None
        if np.isfinite(g).all() and np.any(g != 0):
            operands = (index, pair["forward"]["E"], pair["backward"]["G"],
                        initial["model"]["pair_scale"], indices)
        if index == 0:
            first = operands
        reports = [off_report]
        if strict_available:
            on = []
            for copy in range(2):
                monitor.check()
                result = replay(member, batch, batch_values, initial, initial_hash, input_hash,
                                index, True, copy, device, log, counts)
                if result is None:
                    strict_available = False
                    break
                on.append(result)
            if strict_available:
                on_report = compare(*on)
                record(log, "comparison", batch=index, strict=True, **on_report)
                reports.append(on_report)
            if on:
                record(log, "cross_mode", batch=index, **compare(off[0], on[0]))
        if selected_batch is None and any(
            {"G", "dL/dE"} & report["stages"]["backward"]["differences"].keys()
            for report in reports
        ):
            selected_batch, selected = index, operands
        torch.use_deterministic_algorithms(False)
        restore(member, advance, device)
    record(log, "local_selection", batch=0 if selected_batch is None else selected_batch,
           pair_backward_difference=selected_batch is not None)
    local_error = local_probe(selected if selected_batch is not None else first, device, log, monitor)
    return not strict_available or local_error


class Monitor:
    def __init__(self, log):
        self.log = log
        self.pid = os.getpid()
        self.stop = threading.Event()
        self.peak = None
        self.session_peak = None
        self.error = None
        self.thread = threading.Thread(target=self.run)

    def sample(self):
        observed = launcher.sample(launcher.STAGE, launcher.USABLE_MIB, 0)
        card = next(item for item in observed["cards"] if item["uuid"] == GPU)
        own = {int(pid): int(mib) if mib.isdecimal() else None
               for uuid, pid, mib in launcher.query("compute-apps", "gpu_uuid,pid,used_gpu_memory")
               if uuid == GPU}
        resident = own.get(self.pid)
        total = card["session_sum_mib"] + (resident or 0)
        committed = card["session_committed_mib"] + max(RESERVE, resident or 0)
        record(self.log, "residency", task=TASK, pid=self.pid, gpu_uuid=GPU,
               utc=observed["utc"], nvml_present=self.pid in own, probe_mib=resident,
               session_plus_probe_mib=total, session_plus_probe_committed_mib=committed,
               host_ram_fraction=observed["host_ram_fraction"], formal_card=card)
        if resident is not None:
            self.peak = max(self.peak or 0, resident)
            self.session_peak = max(self.session_peak or 0, total)
        if (self.pid in own and resident is None) or (resident or 0) > RESERVE or (
            committed > launcher.GPU_BUDGET_MIB
        ):
            self.error = "Live NVML residency or session commitments exceeded the admitted budget"

    def take(self):
        try:
            self.sample()
        except (StopIteration, *launcher.SAMPLE_ERRORS) as error:
            record(self.log, "sample_error", task=TASK, pid=self.pid, utc=launcher.utc(),
                   error_type=type(error).__name__, error=str(error))

    def run(self):
        while not self.stop.wait(1):
            self.take()

    def check(self):
        if self.error is not None:
            raise RuntimeError(self.error)

    def __enter__(self):
        self.take()
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.take()


def cuda_device():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    actual = str(props.uuid).lower().removeprefix("gpu-")
    if actual != GPU.lower().removeprefix("gpu-"):
        raise RuntimeError(f"CUDA reports the wrong GPU UUID: {props.uuid}")
    total = props.total_memory
    if total // MIB != launcher.USABLE_MIB:
        raise RuntimeError(f"Unexpected CUDA usable memory: {total // MIB} MiB")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("The allocator budget requires the native CUDA allocator")
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR * MIB / total, device)
    return device


def admit(log, lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        record(log, "admission", task=TASK, pid=os.getpid(), gpu_uuid=GPU, utc=launcher.utc(),
               admitted=False, reason="Target GPU launch lock is busy")
        return False
    observed = launcher.sample(launcher.STAGE, launcher.USABLE_MIB, RESERVE)
    card = next((item for item in observed["cards"] if item["uuid"] == GPU), None)
    admitted = bool(card and card["admit"])
    record(log, "admission", task=TASK, pid=os.getpid(), gpu_uuid=GPU,
           admitted=admitted, **observed)
    return admitted


def execute(train_path, output, log, resources):
    started = time.monotonic()
    counts = {"false": 0, "true": 0}
    device = monitor = None
    status = "failed"
    exit_code = 1
    try:
        runtime = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)
        if Path(sys.prefix).resolve() != launcher.ENVIRONMENT.resolve() or runtime != launcher.EXPECTED_RUNTIME:
            raise ValueError(f"Use the reviewed phase0-3-env runtime: {runtime}")
        if (os.environ.get("CUDA_VISIBLE_DEVICES") != GPU
                or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE
                or os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1"):
            raise ValueError("Set the approved CUDA UUID and workspace before starting Python")
        original, candidates, modules = resolve_group("MMFI", "kuairand")
        candidate = next(item for item in candidates if item["id"] == "tower_dropout")
        cfg = candidate["config"]
        if (candidate["routing"], candidate["lr"], cfg["batch_size"], cfg["shuffle"],
                cfg["hard_sparse"], cfg["tower_dropout"], tuple(cfg["adam_betas"]),
                cfg["adam_eps"], cfg["adam_weight_decay"], cfg.get("clip_grad_norm")) != (
            "mdmt", .001, SIZE, True, True, .2, (.9, .999), 1e-8, 1e-6, None
        ):
            raise RuntimeError("The approved tower_dropout candidate changed")
        source, recheck_source = source_record(original, candidates, modules)
        path = launcher.STAGE / "resources" / f"{GPU}.lock"
        lock = os.open(path, os.O_RDONLY)
        if not admit(resources, lock):
            os.close(lock)
            status, exit_code = "not_admitted", os.EX_TEMPFAIL
            return exit_code
        # The operating system releases the shared lock when this CUDA PID exits.
        population, train, fingerprint = load_train(train_path)
        record(log, "preflight", task=TASK, pid=os.getpid(), gpu_uuid=GPU,
               model="MMFI", dataset="kuairand", seed=SEED, candidate=candidate,
               candidate_sha256=exp068.digest(candidate), source=source, recheck_source=recheck_source,
               probe_sha256=runner.sha(Path(__file__)), runtime=runtime,
               workspace=WORKSPACE, formal_workspace="unknown", modes=[False, True], warn_only=False,
               train_cache=str(train_path), train_fingerprint=fingerprint,
               allocator_mib=ALLOCATOR, reserve_mib=RESERVE)
        record(resources, "start", task=TASK, pid=os.getpid(), gpu_uuid=GPU, utc=launcher.utc(),
               output=str(output), runtime=runtime, allocator_mib=ALLOCATOR, reserve_mib=RESERVE)
        device = cuda_device()
        backend = runner.backend(device, 2)
        torch.use_deterministic_algorithms(False, warn_only=False)
        torch.cuda.reset_peak_memory_stats(device)
        record(log, "backend", gpu_uuid=GPU, **backend)
        monitor = Monitor(resources)
        with monitor:
            members = runner.build_members(
                modules[candidate["id"]], cfg, population, train, SEED,
                candidate["lr"], device, output.parent,
            )
            if len(members) != 1 or (members[0].domain, members[0].task, members[0].seed) != (
                None, None, SEED
            ):
                raise RuntimeError("Expected one native MDMT member")
            strict_error = full_replays(members[0], train, cfg, device, log, monitor, counts)
            torch.cuda.synchronize(device)
        monitor.check()
        if monitor.peak is None:
            raise RuntimeError("NVML did not report the probe Python PID")
        status, exit_code = ("complete_with_strict_error" if strict_error else "complete"), 0
        return exit_code
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, KeyboardInterrupt):
            exit_code = 130
        record(log, "failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        cost = dict(completed_steps=counts, wall_seconds=time.monotonic() - started,
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device else None,
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device else None,
                    nvml_peak_sampled_mib=monitor.peak if monitor else None,
                    session_peak_sampled_mib=monitor.session_peak if monitor else None,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        record(log, "exit", status=status, exit_code=exit_code, **cost)
        record(resources, "exit", task=TASK, pid=os.getpid(), gpu_uuid=GPU, utc=launcher.utc(),
               status=status, exit_code=exit_code, **cost)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    cache = args.train_cache_dir.resolve()
    protected = [REPO, cache, *(launcher.STAGE / name for name in ("raw", "cache", "resources", "console"))]
    if any(output.is_relative_to(path) for path in protected) or output.suffix != ".jsonl":
        parser.error("--output must be a new diagnostic .jsonl outside the repository and formal staging paths")
    resources = output.with_suffix(".resources.jsonl")
    if output.exists() or resources.exists() or resources.is_symlink():
        parser.error("Choose new output and resource log paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as log, resources.open("x") as resource_log:
        return execute(cache, output, log, resource_log)


if __name__ == "__main__":
    raise SystemExit(main())
