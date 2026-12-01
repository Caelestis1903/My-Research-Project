"""Atomic Train/Validation epoch worker and verified selected state access."""

import copy
import math
import os
from pathlib import Path
import resource
import time

import torch

from experiments.conditional_information_momentum_20261102_v3 import protocol as v3
from experiments.conditional_history_shared_update_20261122.protocol import append, read, write
from experiments.three_directions_20261128.scheduler import gpu_sample, residency

from .evaluation import evaluate, select_curve, update_selected
from .protocol import M3OE, PLAN, RunSpec, digest, execution_source
from .state import Journal


def journal_for(artifacts, job):
    run = RunSpec(**job["spec"])
    return Journal(Path(artifacts) / job["directory"], run.binding)


def model_manifest(model, bundle=None):
    from experiments.conditional_information_momentum_20261102_v3.optimizers import shared_name

    rows = [dict(name=name, shape=list(value.shape), dtype=str(value.dtype), trainable=value.requires_grad,
                 legacy_s_dense=shared_name(name)) for name, value in model.named_parameters()]
    return dict(parameters=rows)


def make_model(bundle, config, device):
    if config["backbone"] == M3OE:
        pinned = v3.load_protocol()["datasets"][config["dataset"]]["source"]
        return v3.make_model(bundle, pinned).to(device=device, dtype=torch.float32)
    from .baselines import make_baseline

    name = config["method_id"] if config["method_id"] in ("B01", "B02") else config["backbone"]
    return make_baseline(name, bundle.features, config["baseline_config"]).to(device=device, dtype=torch.float32)


def complete_run(artifacts, job, *, verify_ram=True):
    """Rebuild exact selections before admitting a result or sharing its trajectory."""
    path = Path(artifacts) / job["directory"] / "COMPLETE.json"
    if not verify_ram and not path.exists():
        return None
    if not path.exists() and not path.parent.exists():
        return None
    journal = journal_for(artifacts, job)
    if not path.exists():
        recovered = journal.completed()
        if recovered is None:
            return None
        write(path, recovered)
    result = read(path)
    physical = result["spec"]
    spec = job["spec"]
    if any(result["binding"].get(key) != value for key, value in journal.binding.items()):
        raise ValueError("Completion identity differs from the frozen trajectory")
    if physical != RunSpec(**spec).record() or not set(spec["readouts"]).issubset(physical["readouts"]):
        raise ValueError("The completed run cannot supply each requested readout")
    curve = [read(journal.directory / f"epoch_{epoch:02d}.json") for epoch in range(1, spec["config"]["epochs"] + 1)]
    selected = select_curve(curve, physical["readouts"], spec["config"]["epochs"])
    if result["selected"] != selected or result["curves_hash"] != digest(curve):
        raise ValueError("Completion differs from its independently selected Validation curve")
    if not result["resources"] or not set(physical["readouts"]).issubset(result["compact"]):
        raise ValueError("Completion lacks the resource or selected state records")
    if verify_ram and journal.completed() != result:
        raise ValueError("A completion record is missing its verified named RAM state")
    return dict(result, curve=curve)


def batch_inputs(bundle, order, device, external=False):
    x = torch.as_tensor(bundle.train_x[order], device=device)
    y = torch.as_tensor(bundle.train_y[order], device=device)
    rows = bundle.train_row_ids[order]
    return (x if external else x.T), y, rows


def capture(model, optimizer, ema, adapter, loader, device):
    return v3.cpu_copy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                           ema=ema.state_dict() if ema is not None else None,
                           adapter=adapter.state_dict() if adapter is not None else None,
                           loader=loader.get_state(), rng=v3.rng_state(device),
                           modes=[part.training for part in model.modules()]))


def restore(state, model, optimizer, ema, adapter, loader, device):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if ema is not None:
        ema.load_state_dict(state["ema"])
    if adapter is not None:
        adapter.load_state_dict(state["adapter"])
    for part, mode in zip(model.modules(), state["modes"], strict=True):
        part.training = mode
    loader.set_state(state["loader"])
    v3.restore_rng(state["rng"], device)


def _external_step(model, optimizer, ema, adapter, x, y, rows, cfg, context):
    if adapter is not None:
        return adapter.step(model, optimizer, ema, x.T, y, rows, cfg, context)
    optimizer.zero_grad()
    logits, aux = model.forward_with_logits(x, y)
    loss = model.native_loss(logits, y, aux)["loss"]
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite native baseline objective")
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
        raise FloatingPointError("Nonfinite or absent native baseline gradients")
    optimizer.step()
    if ema is not None:
        v3.update_ema(ema, model, cfg["r_ema"])
    return dict(loss=float(loss.detach()), real_loss=float(loss.detach()), diagnostics={},
                counts={"optimizer_calls": len(optimizer.optimizers)})


def _cuda_residency(device, uuid, path, site, epoch, step):
    torch.cuda.synchronize(device)
    _, usable = torch.cuda.mem_get_info(device)
    telemetry = gpu_sample()
    process = residency(telemetry, os.getpid(), uuid)
    row = dict(site=site, pid=os.getpid(), uuid=uuid, cuda_usable=usable, process_bytes=process,
               torch_peak_reserved=torch.cuda.max_memory_reserved(device), epoch=epoch, global_step=step)
    append(path, row)
    return row


def _committed_epochs(journal, state, receipt):
    records = state["epoch_resources"] if state else ()
    boundaries = {prefix: max((row["epoch"] for row in records
                               if (row["phase"] == "search") == (prefix == "search")), default=0)
                  for prefix in ("search", "epoch")}
    for prefix, boundary in boundaries.items():
        for filename in journal.directory.glob(f"{prefix}_*.json"):
            if int(filename.stem.split("_")[1]) > boundary:
                filename.unlink()
    if state:
        prefix = "search" if state["phase"] == "search" else "epoch"
        write(journal.directory / f"{prefix}_{state['phase_epoch']:02d}.json", state["epoch_record"])
        write(journal.directory / "LAST_READBACK.json", receipt)


def run_worker(artifacts, job, uuid, invocation, *, plan=PLAN, stopped=lambda: False,
               reconstruction_expected=None):
    """Run one frozen physical trajectory using only the audited Train/Validation bundle."""
    from .data import load_train_validation
    from .objectives import make_training_parts

    artifacts, invocation = Path(artifacts), Path(invocation)
    invocation.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(**job["spec"])
    cfg = dict(spec.config, seed=spec.seed)
    external = cfg["backbone"] != M3OE
    source = execution_source(artifacts, plan, scope="external" if external else "cct")
    if source["source_hash"] != spec.source_hash:
        raise ValueError("Worker implementation differs from the frozen source identity")
    journal = journal_for(artifacts, job)
    device = torch.device("cuda:0")
    resource_rows = []
    started = time.perf_counter()
    step = physical_steps = storage_epoch = epoch = 0
    allocation_path = invocation / "ALLOCATIONS.jsonl"

    def allocation(site):
        resource_rows.append(_cuda_residency(device, uuid, allocation_path, site, epoch, step))

    with journal.writer():
        if (result := complete_run(artifacts, job)) is not None:
            return dict(status="REUSED_EXACT", result=result["binding"])
        attempt = journal.new_attempt(uuid)
        directory = journal.directory / f"attempt_{attempt['id']}"
        directory.mkdir()
        write(directory / "MANIFEST.json", dict(spec=spec.record(), attempt=attempt,
                                                binding=journal.binding, invocation=str(invocation)))
        if stopped():
            return dict(status="BOUNDARY_STOP", attempt=attempt)
        bundle = load_train_validation(spec.dataset, artifacts / "DATA_AUDIT.json", plan=plan)
        if bundle.data_hash != spec.data_hash:
            raise ValueError("Input arrays differ from the frozen trajectory")
        v3.setup(spec.seed, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = make_model(bundle, cfg, device)
        manifest = model_manifest(model, bundle)
        if digest(manifest) != spec.scope_hash:
            raise ValueError("Runtime parameter manifest differs from the frozen identity")
        model_hash = v3.state_digest(model.state_dict())
        expected_init = read(artifacts / "PARAMETER_MANIFEST.json")["datasets"][spec.dataset][cfg["backbone"]]
        if model_hash != expected_init["initial_model_hashes"][str(spec.seed)]:
            raise ValueError("Runtime initialization differs from the audited seed")
        write(directory / "IDENTITY.json", dict(initial_model_hash=model_hash, manifest=manifest))
        ema = copy.deepcopy(model).requires_grad_(False) if "fixed_ema" in spec.readouts else None
        if external:
            optimizer = model.make_optimizer_driver()
            adapter = None
            if spec.role == "cross_backbone":
                from .objectives import CCTAdapter

                adapter = CCTAdapter(bundle, cfg, device=device)
        else:
            optimizer, adapter = make_training_parts(model, cfg, bundle)
        loader = torch.Generator().manual_seed(spec.seed + 11000)
        runtime = model, optimizer, ema, adapter, loader
        selected, selected_models, epoch_resources = {}, {}, []
        state, receipt = journal.recover()
        if state is not None:
            restore(state["runtime"], *runtime, device)
            storage_epoch, step = state["epoch"], state["global_step"]
            selected, selected_models = state["selected"], state["selected_models"]
            epoch_resources = state["epoch_resources"]
        _committed_epochs(journal, state, receipt)
        del state
        start_epoch = optimizer.epoch if external else storage_epoch + 1
        torch.cuda.reset_peak_memory_stats(device)
        allocation("setup")
        while (external and optimizer.phase == "search") or start_epoch <= cfg["epochs"]:
            if stopped():
                return dict(status="BOUNDARY_STOP", attempt=attempt)
            phase = optimizer.phase if external else "train"
            epoch = optimizer.epoch if external else start_epoch
            if phase != "search" and epoch > cfg["epochs"]:
                break
            if external:
                optimizer.begin_epoch()
            model.train()
            started_epoch = time.perf_counter()
            order = torch.randperm(len(bundle.train_y), generator=loader).numpy()
            epoch_rows, sum_loss, sum_base = [], 0.0, 0.0
            for batch, offset in enumerate(range(0, len(order), cfg["batch_size"]), 1):
                if stopped():
                    return dict(status="BOUNDARY_STOP", attempt=attempt)
                positions = order[offset:offset + cfg["batch_size"]]
                x, y, rows = batch_inputs(bundle, positions, device, external)
                step += 1
                last_batch = offset + len(positions) == len(order)
                context = dict(study="EMA02V2", split_id="original", dataset=spec.dataset,
                               seed=spec.seed, epoch=epoch, global_step=step, batch=batch,
                               last_batch=last_batch, role="NEW_SCIENTIFIC_TRAIN", phase=phase)
                batch_start = time.perf_counter()
                if external:
                    value = _external_step(model, optimizer, ema, adapter, x, y, rows, cfg, context)
                else:
                    value = adapter.step(model, optimizer, ema, x, y, rows, cfg, context)
                if not all(math.isfinite(value[name]) for name in ("loss", "real_loss")):
                    raise FloatingPointError("Nonfinite optimization objective")
                row = dict(context=context, row_id_hash=v3.state_digest(rows), rows=len(rows),
                           loss=value["loss"], real_loss=value["real_loss"], diagnostics=value["diagnostics"],
                           counts=value["counts"], step_seconds=time.perf_counter() - batch_start)
                epoch_rows.append(row)
                sum_loss += len(rows) * row["loss"]
                sum_base += len(rows) * row["real_loss"]
                physical_steps += 1
                if physical_steps == 1 or last_batch:
                    allocation("first_completed_batch" if physical_steps == 1 else "last_completed_batch")
                del x, y, value
            training_seconds = time.perf_counter() - started_epoch
            validation, validation_cost = {}, {}
            if phase != "search":
                for name in spec.readouts:
                    estimator = model if name == "online" else ema
                    validation[name], validation_cost[name] = evaluate(
                        estimator, bundle.val_x, bundle.val_y, device,
                        cfg.get("baseline_config", {}).get("eval_batch_size", cfg["batch_size"]),
                        external=external, train_counts=bundle.identity["train_domain_counts"])
                    improved = update_selected(selected, name, epoch, step, validation[name])
                    if improved:
                        selected_models[name] = v3.cpu_copy(estimator.state_dict())
                allocation("validation")
            if external:
                optimizer.finish_epoch()
            storage_epoch += 1
            epoch_resource = dict(phase=phase, epoch=epoch, training_seconds=training_seconds,
                                  projection_solve_seconds=sum(row["diagnostics"].get("projection_solve_seconds", 0.0)
                                                               for row in epoch_rows),
                                  replay_seconds=sum(row["diagnostics"].get("replay_seconds", 0.0)
                                                     for row in epoch_rows),
                                  validation_seconds=sum(cost["seconds"] for cost in validation_cost.values()),
                                  steps=len(epoch_rows),
                                  inference_seconds=sum(cost["inference_seconds"]
                                                        for cost in validation_cost.values()),
                                  peak_gpu_bytes=max(row["process_bytes"] for row in resource_rows),
                                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            epoch_resources.append(epoch_resource)
            record = dict(epoch=epoch, phase=phase, global_step=step, rows=len(order),
                          order_hash=v3.state_digest(bundle.train_row_ids[order]),
                          loss=sum_loss / len(order), real_loss=sum_base / len(order),
                          validation=validation, validation_cost=validation_cost,
                          selected=copy.deepcopy(selected), resources=epoch_resource,
                          step_log=str(directory.relative_to(journal.directory) / f"{phase}_{epoch:02d}.jsonl"))
            log = journal.directory / record["step_log"]
            for row in epoch_rows:
                append(log, row)
            state = dict(epoch=storage_epoch, phase=phase, phase_epoch=epoch, global_step=step,
                         cursor=len(order), permutation=order, runtime=capture(*runtime, device),
                         epoch_record=record, epoch_resources=epoch_resources, selected=selected,
                         selected_models=selected_models)
            receipt = journal.commit_epoch(attempt, state)
            write(journal.directory / "LAST_READBACK.json", receipt)
            report_path = f"search_{epoch:02d}.json" if phase == "search" else f"epoch_{epoch:02d}.json"
            write(journal.directory / report_path, record)
            del state, epoch_rows
            start_epoch = optimizer.epoch if external else epoch + 1
        curve = [read(journal.directory / f"epoch_{index:02d}.json") for index in range(1, cfg["epochs"] + 1)]
        if select_curve(curve, spec.readouts, cfg["epochs"]) != selected:
            raise ValueError("Online selection disagrees with independent complete-curve reconstruction")
        if reconstruction_expected is not None and selected != reconstruction_expected:
            raise ValueError("Reconstructed selections differ from frozen Validation identities")
        compact, required = {}, {}
        for name, score in selected.items():
            key = f"{name}-selected"
            compact[name] = journal.commit_model(attempt, key, name, score["selected_epoch"],
                                                  selected_models[name], score["selected_global_step"])
            required[key] = {key: compact[name]["identity"][key]
                             for key in ("epoch", "global_step", "model_hash", "readout")}
        results = dict(binding=journal.binding, spec=spec.record(), selected=selected, compact=compact,
                       readouts=list(spec.readouts), epoch=storage_epoch, curves_hash=digest(curve),
                       resources=epoch_resources, initial_model_hash=model_hash, test_accesses=0)
        journal.complete(attempt, results, required)
        write(journal.directory / "COMPLETE.json", results)
        return dict(status="RECONSTRUCTED" if reconstruction_expected else "COMPLETE_VALIDATION",
                    attempt=attempt, epoch=epoch, physical_steps=physical_steps,
                    wall_seconds=time.perf_counter() - started,
                    measurement=dict(complete=True, epoch=epoch,
                                     cuda_usable=resource_rows[-1]["cuda_usable"],
                                     peak_process=max(row["process_bytes"] for row in resource_rows)))
