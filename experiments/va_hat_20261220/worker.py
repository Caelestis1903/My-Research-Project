"""Train one registered trajectory and transfer selected CPU states through a RAM pipe."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import torch

from . import models, provenance as p, selection, diagnostics
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_hapsc_r2_20261214.worker import epoch_parity
from experiments.m3oe_havat_r5_20261215 import worker as r5_worker


# Fixed bins include a distinct near-zero interval and both sides of unit radius.
BIN_EDGES = (0., .001, .01, .1, .25, .5, .75, .9, .99, 1.000001)
TARGETS = {
    "A0": (None, None), "A1": ("random", "teacher"), "A2": ("student", "student"),
    "A3": ("student", "teacher"), "A4": ("teacher_at_student_embedding", "teacher"),
    "A5": ("teacher", "teacher"), "A6": ("teacher", "student"), "A7": ("history_vjp", "teacher"),
    "A8": ("fast", "fast"),
}


def resources(device):
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemTotal", "MemAvailable"):
            memory[name] = int(value.split()[0]) * 1024
    total = memory["MemTotal"]
    used = total - memory["MemAvailable"]
    rss = next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
               if line.startswith("VmRSS:"))
    return dict(
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        cuda_allocated_bytes=torch.cuda.memory_allocated(device),
        cuda_reserved_bytes=torch.cuda.memory_reserved(device),
        cuda_usable_total_bytes=torch.cuda.mem_get_info(device)[1],
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        rss_bytes=rss,
        host_ram_used_bytes=used,
        host_ram_total_bytes=total,
        host_ram_percent=100. * used / total,
    )


class DoseAccumulator:
    """Aggregate each real batch on device, including the short tail."""
    def __init__(self, device, raw_gradient):
        self.raw_gradient = raw_gradient
        self.edges = torch.tensor(BIN_EDGES[1:], device=device, dtype=torch.float32)
        self.sums = torch.zeros((3, 7 + len(BIN_EDGES)), device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, dose, masks, difference):
        n = torch.ones_like(dose.radius)
        zeros = torch.zeros_like(dose.radius)
        grad = dose.raw_grad_norm if self.raw_gradient else zeros
        clamped = dose.clamped if self.raw_gradient else zeros
        zero = dose.zero if self.raw_gradient else zeros
        # Cumulative bin counts can be converted to disjoint counts at epoch end.
        bins = (dose.relative_radius[:, None] < self.edges).to(dtype=torch.float64)
        columns = torch.stack((n, dose.radius, dose.relative_radius, grad, clamped, zero,
                               difference.sum(dim=1)), dim=1).to(dtype=torch.float64)
        values = torch.cat((columns, bins, n[:, None].to(dtype=torch.float64)), dim=1)
        self.sums.add_(masks.to(dtype=torch.float64) @ values)

    def records(self):
        counts = torch.cat((self.sums.sum(dim=0, keepdim=True), self.sums), dim=0).cpu().tolist()
        out = []
        for domain, row in zip(("all", 0, 1, 2), counts, strict=True):
            n, radius, relative, raw, clamped, zero, abs_diff, *cumulative = row
            p.require(n > 0 and all(math.isfinite(value) for value in row), "Nonfinite or empty training dose")
            bins = []
            previous = 0
            for lower, upper, count in zip(BIN_EDGES, (*BIN_EDGES[1:], None), cumulative, strict=True):
                bins.append(dict(lower=lower, upper=upper, count=int(count - previous)))
                previous = count
            p.require(previous == n and all(b["count"] >= 0 for b in bins), "Training dose bin coverage differs")
            out.append(dict(
                d=domain, n=int(n), raw_grad_norm_mean=raw / n if self.raw_gradient else None,
                zero_count=int(zero) if self.raw_gradient else None,
                zero_frac=zero / n if self.raw_gradient else None,
                clamped_count=int(clamped) if self.raw_gradient else None,
                clamped_frac=clamped / n if self.raw_gradient else None,
                radius_mean=radius / n, relative_radius_mean=relative / n,
                relative_radius_bins=bins, mean_abs_adv_difference=abs_diff / (2 * n),
            ))
        return out


def count_forwards(config, updates, rows, active):
    arm = config["mechanism"]
    probe = int(active and arm != "A1")
    teacher = int(active and arm != "A2")
    student_clean = int(active and arm in ("A2", "A3", "A6", "A7"))
    teacher_clean_base = int(active and arm == "A4")
    return dict(
        embedding_forwards=updates, embedding_rows=rows, natural_forwards=updates, natural_rows=rows,
        perturbed_forwards=int(active) * updates, perturbed_rows=int(active) * rows,
        probe_forwards=probe * updates, probe_rows=probe * rows,
        teacher_forwards=teacher * updates, teacher_rows=teacher * rows,
        student_clean_forwards=student_clean * updates, student_clean_rows=student_clean * rows,
        teacher_base_forwards=teacher_clean_base * updates, teacher_base_rows=teacher_clean_base * rows,
        autograd_grad_calls=probe * updates,
        forward_calls=(1 + int(active) + probe + teacher + student_clean + teacher_clean_base) * updates,
    )


def training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device, generator, on_allocated=None):
    weight = models.consistency_weight(config, epoch)
    arm = config["mechanism"]
    dataset = config["dataset"]
    if dataset == p.KUAI:
        order_expected = p.r10.wd_reference()["references"][p.r5.WD][str(key[2])]["row_order_hashes"][epoch - 1]
    if dataset == p.KUAI and epoch <= 3:
        # R5 uses the native Step 2 scalar reduction, per-step finite check,
        # and exact reference loss summation. Readiness is a one-shot observer
        # after the native optimizer step and both required EMA updates.
        original_update = shadows.update
        if on_allocated is not None:
            def notify_after_update():
                original_update()
                on_allocated()
                shadows.update = original_update
            shadows.update = notify_after_update
        try:
            train = r5_worker.train_clean_fixed1(bundle, model, optimizer, shadows, config,
                                                key[2], epoch, step, device, order_expected)
        finally:
            shadows.update = original_update
        train.update(train_supervised_loss=train["train_sup_loss"], train_consistency_loss=None,
                     probe_target=None, consistency_target=None, dose=[],
                     ema_teacher_updates=0 if arm == "A8" else train["updates"],
                     **count_forwards(config, train["updates"], train["exposure_rows"], False))
        return train

    model.train()
    started = time.perf_counter()
    order = p.epoch_order(key, epoch, bundle, generator)
    order_hash = p.r7.ordered_row_hash(dataset, order, bundle)
    if dataset == p.KUAI:
        p.require(order_hash == order_expected, f"KuaiRand E{epoch} order differs")
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    dose = DoseAccumulator(device, arm != "A1") if weight else None
    batch_size = config["batch_size"]
    seen = 0
    for batch, offset in enumerate(range(0, len(order), batch_size), 1):
        window = order[offset:offset + batch_size]
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = models.membership(x[:, -1])
        step += 1
        optimizer.zero_grad(set_to_none=True)
        terms = models.loss_terms(model, shadows.teacher.model, config, x, y, masks, epoch, step)
        terms.total.backward()
        optimizer.step()
        shadows.update()
        if batch == 1 and on_allocated is not None:
            on_allocated()

        with torch.no_grad():
            rows = len(window)
            sums[0].add_(terms.supervised, alpha=rows)
            sums[2].add_(terms.total, alpha=rows)
            sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
            if dose is not None:
                sums[1].add_(terms.consistency, alpha=rows)
                dose.add(terms.dose, masks, terms.difference)
        seen += rows

    values = sums.cpu().tolist()
    dose_rows = dose.records() if dose is not None else []
    p.require(seen == config["train_rows"] and len(window) == config["tail_rows"]
              and batch == config["steps_per_epoch"] and step == epoch * batch
              and all(math.isfinite(value) for value in values)
              and (not dose_rows or dose_rows[0]["n"] == seen), f"Training geometry or nonfinite loss at E{epoch}")
    supervised, consistency, total, norm = (value / seen for value in values)
    probe_target, consistency_target = TARGETS[arm] if weight else (None, None)
    return dict(
        train_seconds=time.perf_counter() - started, updates=batch, optimizer_steps=step,
        backward_calls=batch, ema_updates=batch, ema_fast_updates=batch,
        ema_teacher_updates=0 if arm == "A8" else batch,
        exposure_rows=seen, covered_rows=seen if weight else 0, row_order_hash=order_hash,
        train_supervised_loss=supervised, train_consistency_loss=consistency if weight else None,
        train_total_loss=total, lambda_max=config["lambda_max"], **{"lambda": weight},
        train_sup_loss=supervised, train_vat_loss=consistency if weight else None,
        emb_nd_norm_mean=norm, probe_target=probe_target, consistency_target=consistency_target,
        dose=dose_rows, **count_forwards(config, batch, seen, bool(weight)),
    )


def run(key, output, fd, session, gpu_uuid, stopped):
    before = time.perf_counter()
    p.require(not stopped(), "Stop requested before worker initialization")
    p.require(not p.GLOBAL_FREEZE.exists(), "Global Validation selection is already frozen")
    sources = p.verify_sources()
    config = p.config(key)
    profile, arm, seed = key
    dataset = config["dataset"]
    runtime = p.runtime_identity()
    p.require(runtime["python"] == "3.13.5" and runtime["torch"] == "2.9.0+cu126" and runtime["cuda"] == "12.6",
              "Project runtime version differs")
    bundle = p.load_inputs(dataset)
    device = torch.device("cuda", 0)
    visible_uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    p.require(visible_uuid == gpu_uuid, f"Unexpected CUDA device: {visible_uuid}")
    model = models.initialize(bundle, config, device)
    init_hash = baseline.state_digest(model.state_dict())
    p.require(init_hash == p.expected_init(key), f"Frozen fixed1 initialization differs: {p.key_id(key)}")
    optimizer = baseline.make_optimizer(model, config)
    shadows = models.Shadows(model, config)
    readouts = shadows.readouts(model)
    p.require(all(baseline.state_digest(estimator.state_dict()) == init_hash for estimator in readouts.values()),
              "Initial shadow digest differs from online initialization")

    wd_row = p.r10.wd_reference()["references"][p.r5.WD][str(seed)] if dataset == p.KUAI else None
    generator = p.order_generator(key)
    identity = dict(key=list(key), session=session, dataset=dataset, profile=profile, arm_variant=arm,
                    seed=seed, split="validation", source_hash=p.digest(sources), data_hash=p.DATA_HASH[dataset],
                    config_hash=p.digest(config), init_hash=init_hash, test_access_count=0, saved_weights=0)
    identity["trajectory_id"] = p.digest(identity)
    p.write_json(output / "run_manifest.json", dict(
        **identity, config=config, pid=os.getpid(), gpu_uuid=visible_uuid, runtime=runtime,
        readouts=list(readouts), parameter_count=config["parameter_count"], data_root=str(p.INPUT_ROOT),
        data_receipt=p.DATA_PINS[dataset], local_sources=sources,
        torch=runtime["torch"], cuda=runtime["cuda"], attempt=str(output),
    ))

    def allocated():
        torch.cuda.synchronize(device)
        p.write_json(output / "allocated.json", dict(key=list(key), session=session, gpu_uuid=visible_uuid,
                                                      pid=os.getpid(), **resources(device)))

    best = selection.BestStates()
    order_hashes = []
    wd_parity = {}
    step = 0
    for epoch in p.EPOCHS:
        p.require(not stopped(), "Stop requested during Validation")
        begun = time.perf_counter()
        train = training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device,
                               generator, allocated if epoch == 1 else None)
        step = train["optimizer_steps"]
        order_hashes.append(train["row_order_hash"])
        val_begun = time.perf_counter()
        values = models.evaluate(readouts, dataset, epoch, bundle.val_x, bundle.val_y, config["eval_batch_size"], device)
        hashes = best.update(epoch, values, readouts)
        evaluations = {name: dict(metric, model_hash=hashes[name]) for name, metric in values.items()}
        validation_seconds = time.perf_counter() - val_begun
        if wd_row is not None and epoch in (1, 3):
            reference = p.r5.fixed1_epoch_reference(wd_row, epoch)
            proof = epoch_parity(reference, init_hash, train, evaluations, wd_row["row_order_hashes"][epoch - 1])
            if not proof["passed"]:
                p.write_json(output / f"wd_parity_failed_e{epoch:02d}.json", proof)
            p.r5.verify_fixed1_parity(wd_row, proof,
                                      {name: dict(metric, init_hash=init_hash, row_order_hash=train["row_order_hash"])
                                       for name, metric in evaluations.items()}, train, epoch)
            wd_parity[str(epoch)] = proof

        diag_begun = time.perf_counter()
        measured = diagnostics.measure(model, shadows.teacher.model, config, bundle, epoch, device) if config["diagnostics"] else None
        diagnostic_seconds = time.perf_counter() - diag_begun if measured is not None else 0.
        row = dict(epoch=epoch, train=train, evaluations=evaluations, resources=resources(device),
                   evaluation_kernel=models.eval_kernel(dataset, epoch), diagnostics=measured,
                   validation_seconds=validation_seconds, diagnostic_seconds=diagnostic_seconds,
                   wall_seconds=time.perf_counter() - begun, test_access_count=0)
        p.write_json(output / f"epoch_{epoch:03d}.json", row)
        print(json.dumps(dict(epoch=epoch, key=key, optimizer_steps=step, **row["resources"])), flush=True)

    p.require(not stopped() and step == config["expected_updates"] and p.digest(order_hashes) == p.expected_order(key),
              "Stop requested or full-trajectory order/update budget differs")
    endpoints = {name: entry.verify().endpoint for name, entry in best.entries.items()}
    parity = p.historical_parity(key, endpoints)
    receipt = dict(
        **identity, complete=True, epochs=len(order_hashes), row_order_digest=p.digest(order_hashes),
        selected=endpoints, wd_parity=wd_parity, incumbent_parity=parity, gpu_uuid=visible_uuid, pid=os.getpid(),
        optimizer_steps=step, wall_seconds=time.perf_counter() - before,
        manifest_sha256=p.sha_file(output / "run_manifest.json"),
        epoch_sha256={str(epoch): p.sha_file(output / f"epoch_{epoch:03d}.json") for epoch in p.EPOCHS},
    )
    p.write_json(output / "validation_frozen.json", receipt)
    # Release live CUDA allocation before transferring CPU state to the runner.
    del readouts, model, shadows, optimizer
    torch.cuda.empty_cache()
    selection.deposit(fd, best.entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=p.PROFILES, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ram-fd", type=int, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    key = args.profile, args.arm, args.seed
    p.require(Path(sys.executable).resolve() == p.PYTHON.resolve(), "Use the version-scoped project Python interpreter")
    p.require(p.digest(json.loads(args.model_config)) == p.digest(p.config(key)), "Explicit model config differs from registered key")
    p.validate_data_root(args.data_root)
    p.require(args.output.resolve() == args.output and args.output.parent == p.run_root(key)
              and args.output.is_dir() and not (args.output / "run_manifest.json").exists(),
              "Worker output must be a fresh registered attempt directory")
    p.require(bool(args.session) and args.gpu_uuid.startswith("GPU-"), "Missing runner session or GPU identity")
    cancelled = None

    def stop(signum, _frame):
        nonlocal cancelled
        cancelled = signal.Signals(signum).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        run(key, args.output, args.ram_fd, args.session, args.gpu_uuid, lambda: cancelled or p.stop_marker())
    except Exception as exc:
        p.write_json(args.output / "FAILED.json",
                     dict(key=list(key), reason=str(exc), exception=type(exc).__name__, signal=cancelled,
                          test_access_count=0, saved_weights=0))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
