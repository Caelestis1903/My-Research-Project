"""Atomic Train/Validation epoch worker and verified selected state access."""

import copy
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from experiments.conditional_information_momentum_20261102_v3 import protocol as v3
from experiments.conditional_history_shared_update_20261122.protocol import append, read, write
from experiments.three_directions_20261128.scheduler import gpu_sample, residency

from .evaluation import evaluate, select_curve, update_selected
from .protocol import L2_EPOCHS, M3OE, PLAN, RELATIONSHIP_EPOCHS, STUDY, RunSpec, digest, execution_source
from .state import Journal


def journal_for(artifacts, job):
    run = RunSpec(**job["spec"])
    return Journal(Path(artifacts) / job["directory"], run.binding)


def model_manifest(model, bundle):
    from experiments.conditional_information_momentum_20261102_v3.optimizers import shared_name

    rows = [dict(name=name, shape=list(value.shape), dtype=str(value.dtype), trainable=value.requires_grad,
                 legacy_s_dense=shared_name(name)) for name, value in model.named_parameters()]
    if hasattr(model, "perturb_slices"):
        from .diagnostics import parameter_registry

        return dict(parameters=rows, groups=parameter_registry(model, bundle.features))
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
    target = RunSpec(**job.get("required_spec", spec))
    if target.role not in ("dev", "check") and target.config["backbone"] == M3OE:
        _verify_formal_evidence(target, result, curve)
    if donor := job.get("numeric_owner"):
        original = complete_run(artifacts, donor, verify_ram=False)
        if (original is None or original["initial_model_hash"] != result["initial_model_hash"]
                or original["selected"] != selected
                or _numeric_curve(original["curve"]) != _numeric_curve(curve)):
            raise ValueError("Diagnostic replay differs from the original numerical trajectory")
    return dict(result, curve=curve)


def _numeric_curve(curve):
    keys = ("epoch", "phase", "global_step", "rows", "order_hash", "loss", "real_loss", "validation",
            "numerical_steps_hash")
    return [{key: row[key] for key in keys} for row in curve]


def _numerical_steps_hash(rows):
    return digest([dict(step=row["context"]["global_step"], rows=row["rows"], row_id_hash=row["row_id_hash"],
                        pair_hashes=_pair_hashes(row["diagnostics"]), loss=row["loss"],
                        real_loss=row["real_loss"], prediction_hash=row.get("prediction_hash"))
                   for row in rows])


def _verify_formal_evidence(spec, result, curve):
    pair_hashes = {}
    for readout in spec.readouts:
        required = RELATIONSHIP_EPOCHS | {result["selected"][readout]["selected_epoch"]}
        for epoch in required:
            cells = curve[epoch - 1]["relationships"].get(readout, {})
            if set(cells) != set(map(str, range(6))):
                raise ValueError(f"Missing Train relationship evidence at {readout} E{epoch}")
            for cell, row in cells.items():
                pair_hash = row.get("pair_hash", "")
                margins = row.get("margins", ())
                if (len(pair_hash) != 64 or len(margins) != 2048
                        or not np.isfinite(np.asarray(margins, dtype=float)).all()
                        or pair_hashes.setdefault(cell, pair_hash) != pair_hash):
                    raise ValueError("Train relationship pairs or margin evidence differs across anchors")
    if not spec.l2:
        return
    if RunSpec(**result["spec"]).dose_reference != spec.dose_reference:
        raise ValueError("Selected diagnostic dose differs from the formal configuration")
    for epoch in L2_EPOCHS:
        tick = curve[epoch - 1].get("last_step_l2")
        if tick is None:
            raise ValueError(f"Missing scheduled L2 evidence at E{epoch}")
        _verify_l2(tick, spec)
    selected = {}
    for record in result["selected_prestep_l2"]:
        _verify_l2(record["diagnostics"], spec)
        for name in record["readouts"]:
            selected[name] = record
    for name in spec.readouts:
        anchor = selected.get(name)
        score = result["selected"][name]
        if (anchor is None or anchor["epoch"] != score["selected_epoch"]
                or anchor["global_step"] != score["selected_global_step"]
                or anchor["pre_state_hash"] != curve[anchor["epoch"] - 1]["last_step_pre_state_hash"]
                or anchor["post_on"]["model" if name == "online" else "ema"] != score["model_hash"]):
            raise ValueError("Selected L2 evidence differs from the executed selected update")


def _verify_l2(record, spec):
    if record["status"] == "NO_VALID_PAIRS":
        return
    if not record.get("on_matches_actual"):
        raise ValueError("Formal L2 ON did not reproduce the true update")
    if spec.dose_reference is not None:
        reference = record.get("dose_reference", {})
        if reference.get("config") != spec.dose_reference or not reference.get("old_cells"):
            raise ValueError("Formal L2 lacks matched old-moment and slope evidence")
        for alternative in record["alternatives"].values():
            if alternative["status"] == "COMPLETE" and alternative.get("raw_strength") != spec.dose_reference["lambda_cct"]:
                raise ValueError("Formal L2 raw signed dose differs from the matched strength")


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


def _step_signature(model, optimizer, ema, adapter, value):
    return dict(model=v3.state_digest(model.state_dict()), optimizer=v3.state_digest(optimizer.state_dict()),
                ema=v3.state_digest(ema.state_dict()), adapter=v3.state_digest(adapter.state_dict()),
                prediction=v3.state_digest(value["pred"]))


def _selected_diagnostics(anchors, runtime, bundle, config, device):
    if not anchors:
        return []
    model, optimizer, ema, adapter, loader = runtime
    final = capture(*runtime, device)
    records = []
    try:
        for epoch in sorted({anchor["context"]["epoch"] for anchor in anchors.values()}):
            readouts = [name for name, anchor in anchors.items() if anchor["context"]["epoch"] == epoch]
            anchor = anchors[readouts[0]]
            started = time.perf_counter()
            restore(anchor["pre"], *runtime, device)
            x, y, rows = batch_inputs(bundle, anchor["positions"], device)
            if v3.state_digest(rows) != anchor["rows_hash"]:
                raise ValueError("Selected pre-step row identities differ from the executed step")
            value = adapter.step(model, optimizer, ema, x, y, rows, config, anchor["context"],
                                 diagnostics_level=2)
            if _step_signature(model, optimizer, ema, adapter, value) != anchor["expected"]:
                raise ValueError("Selected pre-step replay diverged from the actual ON update")
            records.append(dict(epoch=epoch, readouts=readouts, status="L2_COMPLETE",
                                global_step=anchor["context"]["global_step"], row_id_hash=anchor["rows_hash"],
                                pair_hashes=_pair_hashes(value["diagnostics"]),
                                pre_state_hash=anchor["pre_state_hash"], post_on=anchor["expected"],
                                diagnostics=value["diagnostics"]["L2"],
                                seconds=time.perf_counter() - started))
    finally:
        restore(final, *runtime, device)
    return records


def _pair_hashes(diagnostics):
    return {str(cell): row["pair_hash"] for cell, row in diagnostics.get("cells", {}).items()}


def _relationship(estimator, bundle, device):
    from .diagnostics import relationship_probe

    rng = v3.rng_state(device)
    try:
        return relationship_probe(estimator, bundle, device)
    finally:
        v3.restore_rng(rng, device)


def _external_step(model, optimizer, ema, adapter, x, y, rows, cfg, context, level):
    if adapter is not None:
        return adapter.step(model, optimizer, ema, x.T, y, rows, cfg, context, diagnostics_level=level)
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


def _clean_reference(initial, runtime, bundle, cfg, device, trace, stopped):
    from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.objectives import train_step

    model, optimizer, ema, _, loader = runtime
    final = capture(*runtime, device)
    try:
        restore(initial, *runtime, device)
        model.train()
        order = torch.randperm(len(bundle.train_y), generator=loader).numpy()
        order_hash = v3.state_digest(bundle.train_row_ids[order])
        expected = v3.config("A0", bundle.dataset)
        for batch, offset in enumerate(range(0, len(order), cfg["batch_size"]), 1):
            if stopped():
                return None
            x, y, rows = batch_inputs(bundle, order[offset:offset + cfg["batch_size"]], device)
            context = dict(dataset=bundle.dataset, seed=cfg["seed"], global_step=batch)
            value = train_step(model, optimizer, ema, x, y, rows, expected, context)
            actual = trace[batch - 1]
            if (actual["row_id_hash"] != v3.state_digest(rows) or actual["loss"] != value["loss"]
                    or actual["prediction_hash"] != v3.state_digest(value["pred"])):
                raise ValueError(f"Pinned Clean reference differs at natural update {batch}")
        reference = capture(*runtime, device)
        keys = ("model", "optimizer", "ema", "loader", "rng", "modes")
        hashes = {key: v3.state_digest(reference[key]) for key in keys}
        if any(v3.state_digest(final[key]) != value for key, value in hashes.items()):
            raise ValueError("Pinned Clean reference differs after the complete natural epoch")
        return dict(status="PASS", steps=len(trace), order_hash=order_hash, state_hashes=hashes,
                    implementation=train_step.__module__)
    finally:
        restore(final, *runtime, device)


def _trained_recovery(runtime, bundle, spec, cfg, device, journal, attempt, phase, allocation, stopped):
    """Compare a 12-step reference with a writer-exit replay from the fifth trained update."""
    model, optimizer, ema, adapter, loader = runtime
    path = journal.directory / "TRAINED_RECOVERY.json"
    if phase == "checkpoint":
        path = journal.directory / "RECOVERY_CHECKPOINT.json"
    if path.exists():
        outcome = read(path)
        if phase != "reference":
            _, readback = journal.recover()
            if readback != outcome["checkpoint"]:
                raise ValueError("Previously verified recovery checkpoint has changed")
        return outcome
    state, checkpoint = journal.recover()
    if phase == "checkpoint" and state is not None:
        result = dict(status="RECOVERY_CHECKPOINT", writer=state["writer"], steps=5, trace=state["trace"],
                      test_accesses=0, state_hash=v3.state_digest(state["runtime"]), selectors=state["selectors"],
                      log_count=len(state["trace"]), checkpoint=checkpoint)
        write(path, result)
        return result
    if phase == "resume":
        if state is None or state["writer"] == os.getpid() or state["global_step"] != 5:
            raise ValueError("Trained recovery needs the fifth update from a different writer")
        restore(state["runtime"], *runtime, device)
        if v3.state_digest(capture(*runtime, device)) != v3.state_digest(state["runtime"]):
            raise ValueError("Decoded trained runtime differs after restore")
        order, trace, selected, start = state["order"], state["trace"], state["selectors"], 5
    else:
        model.train()
        order = torch.randperm(len(bundle.train_y), generator=loader).numpy()
        trace, selected, start = [], {}, 0
    stop = 5 if phase == "checkpoint" else 12
    for index in range(start, stop):
        if stopped():
            return dict(status="BOUNDARY_STOP")
        batch = index + 1
        positions = order[index * cfg["batch_size"]:batch * cfg["batch_size"]]
        x, y, rows = batch_inputs(bundle, positions, device)
        context = dict(study="EMA02V2", split_id="original", dataset=spec.dataset, seed=spec.seed,
                       epoch=1, global_step=batch, batch=batch, last_batch=False, phase="train",
                       role="TRAINED_RAM_CHECK")
        value = adapter.step(model, optimizer, ema, x, y, rows, cfg, context)
        trace.append(dict(step=batch, row_id_hash=v3.state_digest(rows), pair_hashes=_pair_hashes(value["diagnostics"]),
                          loss=value["loss"], prediction_hash=v3.state_digest(value["pred"])))
        if index == start or batch == stop:
            allocation("first_completed_batch" if index == start else "last_completed_batch")
        if batch in (5, 12):
            for name, estimator in (("online", model), ("fixed_ema", ema)):
                metrics, _ = evaluate(estimator, bundle.val_x, bundle.val_y, device, cfg["batch_size"],
                                      train_counts=bundle.identity["train_domain_counts"])
                update_selected(selected, name, 1 if batch == 5 else 2, batch, metrics)
    snapshot = capture(*runtime, device)
    result = dict(status="RECOVERY_CHECKPOINT" if phase == "checkpoint" else "RECOVERY_CHECK_COMPLETE",
                  writer=os.getpid(), steps=stop, trace=trace, test_accesses=0,
                  state_hash=v3.state_digest(snapshot), selectors=selected, log_count=len(trace))
    if phase == "checkpoint":
        prefix = order[:stop * cfg["batch_size"]]
        value = dict(epoch=1, global_step=stop, cursor=len(prefix), permutation=prefix, order=order,
                     writer=os.getpid(), runtime=snapshot, trace=trace, selectors=selected)
        checkpoint = journal.commit_epoch(attempt, value)
        decoded, verified = journal.recover()
        if checkpoint != verified or v3.state_digest(decoded["runtime"]) != result["state_hash"]:
            raise ValueError("Trained recovery checkpoint failed the immediate named RAM readback")
        result["checkpoint"] = checkpoint
        write(journal.directory / "RECOVERY_CHECKPOINT.json", result)
        return result
    if phase == "resume":
        original = read(journal.directory / "RECOVERY_CHECKPOINT.json")
        result.update(checkpoint=checkpoint, exited_writer=state["writer"])
        if checkpoint != original["checkpoint"]:
            raise ValueError("Resumed writer read a different trained checkpoint")
    write(path, result)
    return result


def run_worker(artifacts, job, uuid, invocation, *, plan=PLAN, stopped=lambda: False,
               reconstruction_expected=None):
    """Run one frozen physical trajectory using only the audited Train/Validation bundle."""
    from .data import load_train_validation
    from .objectives import make_training_parts

    artifacts, invocation = Path(artifacts), Path(invocation)
    invocation.mkdir(parents=True, exist_ok=True)
    spec = RunSpec(**job["spec"])
    cfg = dict(spec.config, seed=spec.seed)
    if spec.dose_reference is not None:
        cfg["dose_reference"] = spec.dose_reference
    external = cfg["backbone"] != M3OE
    source = execution_source(artifacts, plan, scope="external" if external else "cct")
    if source["source_hash"] != spec.source_hash:
        raise ValueError("Worker implementation differs from the reviewed frozen identity")
    journal = journal_for(artifacts, job)
    device = torch.device("cuda:0")
    resource_rows = []
    throughput_batches = job.get("throughput_batches", 0)
    started = time.perf_counter()
    step = physical_steps = storage_epoch = epoch = 0
    allocation_path = invocation / "ALLOCATIONS.jsonl"

    def allocation(site):
        resource_rows.append(_cuda_residency(device, uuid, allocation_path, site, epoch, step))

    with journal.writer():
        throughput_path = journal.directory / "THROUGHPUT.json"
        if throughput_batches and throughput_path.exists():
            return read(throughput_path)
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
        if recovery_phase := job.get("recovery_smoke"):
            if spec.role != "check" or spec.method_id != "C05":
                raise ValueError("Trained recovery is a C05 smoke-only operation")
            torch.cuda.reset_peak_memory_stats(device)
            allocation("setup")
            return _trained_recovery(runtime, bundle, spec, cfg, device, journal, attempt,
                                     recovery_phase, allocation, stopped)
        clean_initial = (capture(*runtime, device) if spec.role == "check" and spec.method_id == "C00"
                         and not throughput_batches else None)
        selected, selected_models, anchors, epoch_resources = {}, {}, {}, []
        state, receipt = journal.recover()
        if state is not None:
            restore(state["runtime"], *runtime, device)
            storage_epoch, step = state["epoch"], state["global_step"]
            selected, selected_models, anchors = state["selected"], state["selected_models"], state["anchors"]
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
            diagnostic_seconds = 0.0
            run_l2 = spec.l2 and not external
            final_pre = None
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
                level = 1 if throughput_batches and physical_steps + 1 == throughput_batches and not external else 0
                if last_batch and phase != "search" and adapter is not None and (cfg["alpha_pair"] or
                        cfg["lambda_cct"] or cfg["gamma"]):
                    level = 2 if run_l2 and epoch in L2_EPOCHS else 1
                if last_batch and run_l2 and not external:
                    pre = capture(*runtime, device)
                    final_pre = dict(pre=pre, pre_state_hash=v3.state_digest(pre), positions=positions.copy(),
                                     rows_hash=v3.state_digest(rows), context=context)
                    del pre
                batch_start = time.perf_counter()
                if external:
                    value = _external_step(model, optimizer, ema, adapter, x, y, rows, cfg, context, level)
                else:
                    value = adapter.step(model, optimizer, ema, x, y, rows, cfg, context,
                                         diagnostics_level=level)
                if not all(math.isfinite(value[name]) for name in ("loss", "real_loss")):
                    raise FloatingPointError("Nonfinite optimization objective")
                if final_pre is not None and last_batch:
                    final_pre["expected"] = _step_signature(model, optimizer, ema, adapter, value)
                diagnostic = value["diagnostics"]
                diagnostic_seconds += diagnostic.get("observer_seconds", diagnostic.get("seconds", 0.0))
                row = dict(context=context, row_id_hash=v3.state_digest(rows), rows=len(rows),
                           loss=value["loss"], real_loss=value["real_loss"], diagnostics=diagnostic,
                           counts=value["counts"], step_seconds=time.perf_counter() - batch_start)
                if "pred" in value:
                    row["prediction_hash"] = v3.state_digest(value["pred"])
                if final_pre is not None and last_batch:
                    row["pre_state_hash"] = final_pre["pre_state_hash"]
                epoch_rows.append(row)
                sum_loss += len(rows) * row["loss"]
                sum_base += len(rows) * row["real_loss"]
                physical_steps += 1
                if physical_steps == 1 or last_batch:
                    allocation("first_completed_batch" if physical_steps == 1 else "last_completed_batch")
                if throughput_batches and physical_steps == throughput_batches:
                    allocation("throughput_completed_batch")
                    if any(row["rows"] != cfg["batch_size"] for row in epoch_rows):
                        raise ValueError("Throughput check requires complete natural batches")
                    elapsed = [item["step_seconds"] for item in epoch_rows]
                    projection_solve = [item["diagnostics"].get("projection_solve_seconds", 0.0)
                                        for item in epoch_rows]
                    replay = [item["diagnostics"].get("replay_seconds", 0.0) for item in epoch_rows]
                    diagnostic = [item["diagnostics"].get("observer_seconds", 0.0) for item in epoch_rows]
                    _, val_cost = evaluate(
                        model, bundle.val_x, bundle.val_y, device,
                        cfg.get("baseline_config", {}).get("eval_batch_size", cfg["batch_size"]),
                        external=external, train_counts=bundle.identity["train_domain_counts"])
                    timing = dict(status="THROUGHPUT_COMPLETE", method_id=spec.method_id, dataset=spec.dataset,
                                  source_hash=spec.source_hash, batches=throughput_batches, phase=phase,
                                  full_batch_size=cfg["batch_size"], training_seconds=elapsed,
                                  projection_solve_seconds=projection_solve, replay_seconds=replay,
                                  diagnostic_seconds=diagnostic, validation_cost=val_cost, gpu_samples=resource_rows,
                                  test_accesses=0)
                    write(throughput_path, timing)
                    return timing
                del x, y, value
            training_seconds = time.perf_counter() - started_epoch
            validation, validation_cost, relationships = {}, {}, {}
            if phase != "search":
                for name in spec.readouts:
                    estimator = model if name == "online" else ema
                    validation[name], validation_cost[name] = evaluate(
                        estimator, bundle.val_x, bundle.val_y, device,
                        cfg.get("baseline_config", {}).get("eval_batch_size", cfg["batch_size"]),
                        external=external, train_counts=bundle.identity["train_domain_counts"])
                    improved = update_selected(selected, name, epoch, step, validation[name])
                    if not external and (epoch in RELATIONSHIP_EPOCHS or improved):
                        probe_started = time.perf_counter()
                        relationships[name] = _relationship(estimator, bundle, device)
                        diagnostic_seconds += time.perf_counter() - probe_started
                    if improved:
                        selected_models[name] = v3.cpu_copy(estimator.state_dict())
                        if final_pre is not None:
                            anchors[name] = final_pre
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
                                  diagnostic_seconds=diagnostic_seconds, steps=len(epoch_rows),
                                  inference_seconds=sum(cost["inference_seconds"]
                                                        for cost in validation_cost.values()),
                                  peak_gpu_bytes=max(row["process_bytes"] for row in resource_rows),
                                  peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            epoch_resources.append(epoch_resource)
            record = dict(epoch=epoch, phase=phase, global_step=step, rows=len(order),
                          order_hash=v3.state_digest(bundle.train_row_ids[order]),
                          numerical_steps_hash=_numerical_steps_hash(epoch_rows),
                          loss=sum_loss / len(order), real_loss=sum_base / len(order),
                          validation=validation, validation_cost=validation_cost, relationships=relationships,
                          selected=copy.deepcopy(selected), resources=epoch_resource,
                          step_log=str(directory.relative_to(journal.directory) / f"{phase}_{epoch:02d}.jsonl"))
            if final_pre is not None:
                record.update(last_step_pre_state_hash=final_pre["pre_state_hash"],
                              last_step_l2=epoch_rows[-1]["diagnostics"].get("L2"))
            log = journal.directory / record["step_log"]
            for row in epoch_rows:
                append(log, row)
            state = dict(epoch=storage_epoch, phase=phase, phase_epoch=epoch, global_step=step,
                         cursor=len(order), permutation=order, runtime=capture(*runtime, device),
                         epoch_record=record, epoch_resources=epoch_resources, selected=selected,
                         selected_models=selected_models, anchors=anchors)
            receipt = journal.commit_epoch(attempt, state)
            write(journal.directory / "LAST_READBACK.json", receipt)
            report_path = f"search_{epoch:02d}.json" if phase == "search" else f"epoch_{epoch:02d}.json"
            write(journal.directory / report_path, record)
            del state, epoch_rows
            start_epoch = optimizer.epoch if external else epoch + 1
        selected_l2 = _selected_diagnostics(anchors, runtime, bundle, cfg, device)
        if selected_l2:
            write(journal.directory / "SELECTED_PRESTEP_L2.json", selected_l2)
        curve = [read(journal.directory / f"epoch_{index:02d}.json") for index in range(1, cfg["epochs"] + 1)]
        clean_parity = None
        if clean_initial is not None:
            trace = [json.loads(line) for line in (journal.directory / curve[0]["step_log"]).read_text().splitlines()]
            clean_parity = _clean_reference(clean_initial, runtime, bundle, cfg, device, trace, stopped)
            if clean_parity is None:
                return dict(status="BOUNDARY_STOP", attempt=attempt)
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
                       resources=epoch_resources, selected_prestep_l2=selected_l2,
                       initial_model_hash=model_hash, clean_parity=clean_parity, test_accesses=0)
        target = RunSpec(**job.get("required_spec", job["spec"]))
        if target.role not in ("dev", "check") and not external:
            _verify_formal_evidence(target, results, curve)
        if donor := job.get("numeric_owner"):
            original = complete_run(artifacts, donor, verify_ram=False)
            if (original is None or original["initial_model_hash"] != model_hash
                    or original["selected"] != selected or _numeric_curve(original["curve"]) != _numeric_curve(curve)):
                raise ValueError("Diagnostic replay differs from the original numerical trajectory")
        journal.complete(attempt, results, required)
        write(journal.directory / "COMPLETE.json", results)
        return dict(status="RECONSTRUCTED" if reconstruction_expected else "COMPLETE_VALIDATION",
                    attempt=attempt, epoch=epoch, physical_steps=physical_steps,
                    wall_seconds=time.perf_counter() - started,
                    measurement=dict(complete=True, epoch=epoch,
                                     cuda_usable=resource_rows[-1]["cuda_usable"],
                                     peak_process=max(row["process_bytes"] for row in resource_rows)))
