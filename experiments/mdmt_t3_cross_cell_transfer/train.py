"""Run one registered Train/Validation attempt or replay a frozen Fast endpoint."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import copy
import csv
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from . import provenance as prov
from .provenance import V, p
from experiments.va_hat_20261220 import worker as native
from .selector import Selector
import torch
from torch.nn import functional as F

baseline = V.baseline


def terms_for_step(model, teacher, optimizer, config, x, y, masks, epoch, step, selector):
    """A2 operation order. Only the selected detached radius replaces its native radius."""
    weight = V.consistency_weight(config, epoch)
    if not weight or selector is None:
        return V.loss_terms(model, teacher, config, x, y, masks, epoch, step), None
    dataset, width = config["dataset"], config["non_domain_width"]
    embedding = V.embed(model, dataset, x)
    if dataset == p.KUAI:
        logits = V.r5.forward_from_embedding(model, embedding, masks)
    else:
        h, _ = V.r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
        logits = V.r7.logits_from_trunk(model, h, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(logits, y)
    target = V.clean_student_target(model, dataset, embedding, masks)
    radius, direction = selector.select(model, optimizer, embedding, masks, y, target, epoch, step)
    p.require(not radius.requires_grad and radius.shape == embedding[:, :width].shape,
              "Selected radius must be detached and match non-domain embedding")
    perturbed = torch.cat((embedding[:, :width] + radius, embedding[:, width:]), dim=1)
    if dataset == p.KUAI:
        with V.r5.isolated_dropout(embedding.device, config["seed"], epoch, step):
            adv = V.r5.forward_from_embedding(model, perturbed, masks)
    else:
        with V.r7._isolated_rng(perturbed.device, dataset, config["seed"], epoch, step, "vat_dropout"):
            h_adv = V.r7.trunk_from_embedding(model, perturbed, masks)
            adv = V.r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    consistency = F.binary_cross_entropy_with_logits(adv, target)
    terms = V.Terms(supervised, consistency, supervised + weight * consistency, direction.raw_norm,
                    V.dose_values(radius, config["eps_rel"], direction), (adv.detach().sigmoid() - target).abs())
    with torch.no_grad():
        cell_bce = F.binary_cross_entropy_with_logits(adv.detach(), target, reduction="none")
        entropy = F.binary_cross_entropy(target, target, reduction="none")
        extra = (cell_bce, cell_bce - entropy)
    return terms, extra


@torch.no_grad()
def require_finite(tensors, field):
    """Read-only batched max-absolute reductions, synchronizing once per tensor group."""
    groups = defaultdict(list)
    for tensor in tensors:
        if tensor is not None and tensor.numel() and (tensor.is_floating_point() or tensor.is_complex()):
            groups[tensor.device, tensor.dtype].append(tensor.detach())
    for group in groups.values():
        norms = torch._foreach_norm(group, float("inf"))
        p.require(torch.isfinite(torch.stack(norms)).all().item(), f"Nonfinite real step {field}")


def update_step(model, optimizer, shadows, config, x, y, masks, epoch, step, selector):
    optimizer.zero_grad(set_to_none=True)
    terms, extra = terms_for_step(model, shadows.teacher.model, optimizer, config, x, y,
                                  masks, epoch, step, selector)
    require_finite((terms.supervised, terms.consistency, terms.total), "loss")
    terms.total.backward()
    require_finite((param.grad for param in model.parameters()), "gradient")
    optimizer.step()
    update_state = [*model.parameters(), *model.buffers()]
    for state in optimizer.state.values():
        update_state.extend(value for value in state.values() if isinstance(value, torch.Tensor))
    require_finite(update_state, "parameter or Adam state")
    shadows.update()
    require_finite((*shadows.fast.model.state_dict().values(),
                    *shadows.teacher.model.state_dict().values()), "EMA state")
    if selector is not None and V.consistency_weight(config, epoch):
        selector.commit()
    return terms, extra


class StepTiming:
    def __init__(self):
        self.data = {}

    def add(self, label, rows, seconds):
        row = self.data.setdefault(label, dict(steps=0, rows=0, seconds=0.))
        row["steps"] += 1
        row["rows"] += rows
        row["seconds"] += seconds

    def records(self):
        result = {label: dict(row, wall_ms_per_1000_steps=row["seconds"] * 1e6 / row["steps"])
                  for label, row in self.data.items()}
        if "scheduled_full" in result and "native_full" in result:
            scored = result["scheduled_full"]["wall_ms_per_1000_steps"]
            native_ms = result["native_full"]["wall_ms_per_1000_steps"]
            result["scheduled_increment_ms_per_1000_steps"] = scored - native_ms
            result["mixed_full_ms_per_1000_steps"] = (
                sum(result[key]["seconds"] for key in ("native_full", "scheduled_full")) * 1e6
                / sum(result[key]["steps"] for key in ("native_full", "scheduled_full")))
        return result


def process_resources(device, lease):
    """Measure full own-process CUDA residency, in addition to PyTorch allocator counters."""
    torch.cuda.synchronize(device)
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True).splitlines()
    own = [(gpu, float(mib)) for line in rows for pid, gpu, mib in
           [tuple(value.strip() for value in line.split(","))] if pid == str(os.getpid())]
    p.require(len(own) == 1 and own[0][0] == lease["gpu_uuid"], "Own-process GPU residency/device not verified")
    values = native.resources(device)
    values.update(process_gpu_resident_mib=own[0][1], estimated_gpu_mib=lease["est_mib"],
                  gpu_uuid=own[0][0], pid=os.getpid())
    return values


def check_resources(values):
    p.require(values["process_gpu_resident_mib"] <= values["estimated_gpu_mib"],
              f"Full-process residency exceeds registered estimate: {values}")


def training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device,
                   generator, selector, stopped, observe):
    if epoch <= 3:
        expected = prov.reference_rows(key[0], key[2])[epoch]["row_order_hash"]
        order = p.epoch_order(key, epoch, bundle, copy.deepcopy(generator))
        p.require(p.r7.ordered_row_hash(config["dataset"], order, bundle) == expected,
                  f"Row order differs before E{epoch} updates")
        train = native.training_epoch(key, epoch, step, bundle, model, optimizer, shadows,
                                      config, device, generator, on_allocated=observe)
        train["timing"] = {}
        return train, selector.end_epoch()
    model.train()
    started = time.perf_counter()
    dataset = config["dataset"]
    order = p.epoch_order(key, epoch, bundle, generator)
    order_hash = p.r7.ordered_row_hash(dataset, order, bundle)
    p.require(order_hash == prov.reference_rows(key[0], key[2])[epoch]["row_order_hash"],
              f"Row order differs before E{epoch} updates")
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    consistency_sums = torch.zeros((3, 3), device=device, dtype=torch.float64)
    # Fixed absolute-radius histogram, including exact zeros and a high open bin.
    radius_edges = torch.tensor([1e-8, 1e-6, 1e-4, 1e-3, .01, .1, 1., 10.], device=device)
    radius_hist = torch.zeros((3, len(radius_edges) + 1), device=device, dtype=torch.float64)
    dose = native.DoseAccumulator(device, True)
    timing = StepTiming()
    seen = 0
    batch_size = config["batch_size"]
    for batch, offset in enumerate(range(0, len(order), batch_size), 1):
        p.require(not stopped(), "Stop requested at step boundary")
        window = order[offset:offset + batch_size]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = V.membership(x[:, -1])
        step += 1
        terms, extra = update_step(model, optimizer, shadows, config, x, y, masks, epoch, step, selector)
        with torch.no_grad():
            rows = len(window)
            sums[0].add_(terms.supervised, alpha=rows)
            sums[1].add_(terms.consistency, alpha=rows)
            sums[2].add_(terms.total, alpha=rows)
            sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
            dose.add(terms.dose, masks, terms.difference)
            bins = torch.bucketize(terms.dose.radius, radius_edges, right=True)
            radius_hist.add_(masks.to(torch.float64) @ F.one_hot(bins, num_classes=len(radius_edges) + 1).to(torch.float64))
            bce, kl = extra
            vals = torch.stack((torch.ones_like(terms.dose.radius), bce.mean(dim=1), kl.mean(dim=1)), dim=1)
            consistency_sums.add_(masks.to(torch.float64) @ vals.to(torch.float64))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        label = "scheduled" if (batch - 1) % 4 == 0 else "native"
        label += "_full" if rows == batch_size else "_tail"
        timing.add(label, rows, time.perf_counter() - start)
        seen += rows
        if batch == 1:
            observe()
    values = sums.cpu().tolist()
    p.require(seen == config["train_rows"] and len(window) == config["tail_rows"]
              and batch == config["steps_per_epoch"] and step == epoch * batch
              and all(math.isfinite(value) for value in values), f"Training geometry or loss differs at E{epoch}")
    dose_rows = dose.records()
    consistency_by_domain = consistency_sums.cpu().tolist()
    aggregate = consistency_sums.sum(dim=0).cpu().tolist()
    for record, (n, bce, kl) in zip(dose_rows, (aggregate, *consistency_by_domain), strict=True):
        p.require(n == record["n"] and n > 0, "Consistency/dose coverage differs")
        record.update(consistency_bce=bce / n, consistency_kl=kl / n)
    hist = torch.cat((radius_hist.sum(dim=0, keepdim=True), radius_hist), dim=0).cpu().tolist()
    edges = [0., *radius_edges.cpu().tolist(), None]
    for record, counts in zip(dose_rows, hist, strict=True):
        p.require(sum(counts) == record["n"], "Absolute radius histogram coverage differs")
        record["radius_bins"] = [dict(lower=lo, upper=hi, count=int(n))
                                 for lo, hi, n in zip(edges[:-1], edges[1:], counts, strict=True)]
    weight = V.consistency_weight(config, epoch)
    supervised, consistency, total, norm = (value / seen for value in values)
    train = dict(
        train_seconds=time.perf_counter() - started, updates=batch, optimizer_steps=step,
        backward_calls=batch, ema_updates=batch, ema_fast_updates=batch, ema_teacher_updates=batch,
        exposure_rows=seen, covered_rows=seen, row_order_hash=order_hash,
        train_supervised_loss=supervised, train_consistency_loss=consistency, train_total_loss=total,
        lambda_max=config["lambda_max"], **{"lambda": weight}, train_sup_loss=supervised,
        train_vat_loss=consistency, emb_nd_norm_mean=norm, probe_target="student",
        consistency_target="student", dose=dose_rows,
        timing=timing.records(), **native.count_forwards(config, batch, seen, True))
    selection = selector.end_epoch()
    train["panel_forwards"] = selection["panel_forwards"]
    train["panel_vjps"] = selection["panel_vjps"]
    return train, selection


def validate_epoch(reference, row, compare_model):
    train = row["train"]
    for field in ("row_order_hash",):
        p.require(train[field] == reference[field], f"E{row['epoch']} {field} differs")
    for field in ("updates", "optimizer_steps", "backward_calls", "ema_fast_updates",
                  "ema_teacher_updates", "exposure_rows", "covered_rows"):
        p.require(train[field] == int(reference[field]), f"E{row['epoch']} {field} differs")
    p.require(row["evaluation_kernel"] == reference["evaluation_kernel"],
              f"E{row['epoch']} evaluation kernel differs")
    actual = row["evaluations"][p.FAST]
    if compare_model:
        p.require(actual["model_hash"] == reference["model_hash"], f"E{row['epoch']} Fast hash differs")
    for field, value in actual.items():
        if field.endswith(("_n", "_negative", "_positives")):
            p.require(value == int(reference[field]), f"E{row['epoch']} support differs {field}")
        elif field != "model_hash" and compare_model:
            p.require(value == float(reference[field]), f"E{row['epoch']} Validation metric differs {field}")


def initialize(profile, seed, device):
    config = prov.config(profile, seed)
    key = prov.native_key(profile, seed)
    bundle = p.load_inputs(config["dataset"])
    model = V.initialize(bundle, config, device)
    optimizer = baseline.make_optimizer(model, config)
    shadows = V.Shadows(model, config)
    init_hash = baseline.state_digest(model.state_dict())
    p.require(init_hash == p.expected_init(key)
              and all(baseline.state_digest(estimator.state_dict()) == init_hash
                      for estimator in shadows.readouts(model).values()), "Initial model/shadow hash differs")
    p.require(sum(param.numel() for param in model.parameters()) == config["parameter_count"], "Parameter count differs")
    return key, config, bundle, model, optimizer, shadows, init_hash


def run_trajectory(profile, arm, variant, seed, mode, device, lease, stopped, output=None, replay_of=None):
    started = time.perf_counter()
    current_device, live_lease = prov.device_for_lease("EVAL" if replay_of else profile)
    p.require(device == current_device and lease["lease_id"] == live_lease["lease_id"], "GPU lease differs at trajectory entry")
    p.require(not stopped(), "Stop requested before initialization")
    sources = prov.verify_sources()
    key, config, bundle, model, optimizer, shadows, init_hash = initialize(profile, seed, device)
    selector = Selector(config, "HIST" if mode == "force-vat" else arm, variant, force_vat=mode == "force-vat")
    reference = prov.reference_rows(profile, seed)
    generator = p.order_generator(key)
    identity = dict(profile=profile, arm=arm, variant=variant, seed=seed, mode=mode,
                    dataset=config["dataset"], split="validation", readout=p.FAST,
                    study_id=prov.STUDY, track_id=prov.TRACK_ID, protocol_version=prov.PROTOCOL,
                    locked_sha=prov.LOCKED_SHA, config_hash=p.digest(config),
                    source_hash=prov.source_hash(), data_hash=p.DATA_HASH[config["dataset"]],
                    init_hash=init_hash, test_access_count=0, saved_weights=0)
    if output:
        p.write_json(output / "run_manifest.json", dict(
            **identity, config=config, sources=sources, data_receipt=p.DATA_PINS[config["dataset"]],
            runtime=p.runtime_identity(), command=[sys.executable, *sys.argv], attempt=str(output),
            lease=lease, pid=os.getpid(), secs_after_lease_acquisition=time.time() - lease["acquired_epoch"]))
    if replay_of:
        for field in ("profile", "arm", "variant", "seed", "config_hash", "source_hash",
                      "data_hash", "init_hash"):
            p.require(identity[field] == replay_of[field], f"Replay identity differs: {field}")
    order_hashes = []
    step = 0
    best = None
    best_state = None
    max_epoch = replay_of["selected_epoch"] if replay_of else 50
    for epoch in range(1, max_epoch + 1):
        p.require(not stopped(), "Stop requested before epoch")
        begun = time.perf_counter()
        observed = []

        def observe():
            values = process_resources(device, lease)
            observed.append(values)
            if output:
                p.write_json(output / f"allocated_e{epoch:03d}.json", values)
            check_resources(values)

        train, selection = training_epoch(key, epoch, step, bundle, model, optimizer, shadows,
                                          config, device, generator, selector, stopped, observe)
        step = train["optimizer_steps"]
        order_hashes.append(train["row_order_hash"])
        # Detect recovery mismatch before the next evaluation or update.
        model_hash = baseline.state_digest(shadows.fast.model.state_dict())
        if mode == "force-vat" or epoch <= 3:
            p.require(model_hash == reference[epoch]["model_hash"],
                      f"E{epoch} Fast hash differs: actual={model_hash}, expected={reference[epoch]['model_hash']}")
        eval_begun = time.perf_counter()
        values = V.evaluate({p.FAST: shadows.fast.model}, config["dataset"], epoch, bundle.val_x, bundle.val_y,
                            config["eval_batch_size"], device, readouts=(p.FAST,))[p.FAST]
        validation_seconds = time.perf_counter() - eval_begun
        resources = process_resources(device, lease)
        resources["allocated_observations"] = observed
        if output:
            p.write_json(output / f"resources_e{epoch:03d}.json", resources)
        check_resources(resources)
        row = dict(epoch=epoch, train=train, evaluations={p.FAST: dict(values, model_hash=model_hash)},
                   evaluation_kernel=V.eval_kernel(config["dataset"], epoch), selection=selection,
                   resources=resources, validation_seconds=validation_seconds,
                   wall_seconds=time.perf_counter() - begun, saved_weights=0, test_access_count=0)
        validate_epoch(reference[epoch], row, mode == "force-vat" or epoch <= 3)
        if replay_of:
            old_path = Path(replay_of["attempt"]) / f"epoch_{epoch:03d}.json"
            p.require(p.sha_file(old_path) == replay_of["epoch_sha256"][str(epoch)], "Replay epoch receipt SHA differs")
            old = p.read_json(old_path)
            p.require(old["evaluations"] == row["evaluations"] and old["evaluation_kernel"] == row["evaluation_kernel"]
                      and old["train"]["row_order_hash"] == row["train"]["row_order_hash"]
                      and old["selection"] == row["selection"], f"Replay E{epoch} differs")
        if output:
            p.write_json(output / f"epoch_{epoch:03d}.json", row)
            print(f"{profile} {arm} seed={seed} E{epoch} updates={step}", flush=True)
        if best is None or values["macro_auc"] > best["metrics"]["macro_auc"]:
            best = dict(selected_epoch=epoch, selected_model_hash=model_hash, metrics=values,
                        evaluation_kernel=row["evaluation_kernel"])
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in shadows.fast.model.state_dict().items()}
        p.require(not stopped(), "Stop requested after epoch")

    p.require(baseline.state_digest(best_state) == best["selected_model_hash"], "RAM selected hash differs")
    if replay_of:
        p.require(best["selected_epoch"] == max_epoch and best["selected_model_hash"] == replay_of["selected_model_hash"]
                  and best["metrics"] == replay_of["metrics"], "Replay selected endpoint differs")
        p.require(order_hashes == replay_of["row_order_hashes"][:max_epoch], "Replay row-order prefix differs")
        full = list(order_hashes)
        for epoch in range(max_epoch + 1, 51):
            order = p.epoch_order(key, epoch, bundle, generator)
            full.append(p.r7.ordered_row_hash(config["dataset"], order, bundle))
        p.require(full == replay_of["row_order_hashes"] and p.digest(full) == replay_of["row_order_digest"]
                  == p.expected_order(key), "Replay full 50-epoch order digest differs")
        selected = V.build_model(bundle, config).cpu()
        selected.load_state_dict(best_state)
        selected.eval()
        p.require(baseline.state_digest(selected.state_dict()) == replay_of["selected_model_hash"], "RAM replay hash differs")
        return selected
    p.require(step == config["expected_updates"] and p.digest(order_hashes) == p.expected_order(key),
              "Full trajectory budget/order differs")
    if mode == "force-vat":
        expected_epoch = max(p.EPOCHS, key=lambda e: float(reference[e]["macro_auc"]))
        with prov.reference_table("validation_selected.csv").open(newline="") as stream:
            selected_reference = [row for row in csv.DictReader(stream)
                                  if (row["profile"], row["arm_variant"], int(row["seed"])) == key
                                  and row["readout"] == p.FAST]
        p.require(len(selected_reference) == 1, "Force-VAT selected reference coverage differs")
        selected_reference = selected_reference[0]
        p.require(best["selected_epoch"] == expected_epoch == int(selected_reference["selected_epoch"])
                  and best["selected_model_hash"] == reference[expected_epoch]["model_hash"]
                  == selected_reference["selected_model_hash"]
                  and all(value == float(selected_reference[field]) for field, value in best["metrics"].items()),
                  "Force-VAT selected endpoint differs")
    receipt = dict(**identity, **best, complete=True, epochs=50, optimizer_steps=step,
                   attempt=str(output), row_order_hashes=order_hashes, row_order_digest=p.digest(order_hashes),
                   epoch_sha256={str(epoch): p.sha_file(output / f"epoch_{epoch:03d}.json") for epoch in p.EPOCHS},
                   manifest_sha256=p.sha_file(output / "run_manifest.json"),
                   wall_seconds=time.perf_counter() - started, exit_code=0)
    p.write_json(output / "validation_frozen.json", receipt)
    return receipt


def replay(endpoint):
    """Regenerate a verified selected Fast model in RAM from the recorded formal attempt."""
    prov.assert_runtime_environment()
    device, lease = prov.device_for_lease("EVAL")
    path = Path(endpoint["attempt"])
    p.require(path.is_relative_to(prov.TRACK / "output") and path.resolve() == path,
              "Replay attempt outside Track 3")
    receipt_path = path / "validation_frozen.json"
    p.require(p.sha_file(receipt_path) == endpoint["receipt_sha256"], "Frozen completion receipt SHA differs")
    original = p.read_json(receipt_path)
    p.require(original["complete"] and original["mode"] == "formal"
              and original["test_access_count"] == 0 and original["saved_weights"] == 0
              and p.sha_file(path / "run_manifest.json") == original["manifest_sha256"],
              "Replay attempt receipt invalid")
    for key in ("profile", "arm", "variant", "seed", "selected_epoch", "selected_model_hash",
                "init_hash", "row_order_hashes", "row_order_digest", "config_hash", "source_hash",
                "data_hash", "metrics", "evaluation_kernel", "epoch_sha256", "manifest_sha256"):
        p.require(original[key] == endpoint[key], f"Frozen replay receipt differs: {key}")
    try:
        return run_trajectory(original["profile"], original["arm"], original["variant"], original["seed"],
                              "formal", device, lease, prov.stop_requested, replay_of=original)
    finally:
        torch.cuda.empty_cache()


@contextmanager
def trajectory_lock(trajectory):
    """Keep the lock inode stable across attempts and crash-safe retries."""
    trajectory.mkdir(parents=True, exist_ok=True)
    with (trajectory / ".launch.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Trajectory attempt already active") from exc
        yield


def run_attempt(args, arm, trajectory):
    """Called under the per-trajectory lock for admission through cleanup."""
    p.require(not (prov.TRACK / "FREEZE.json").exists(), "Track already frozen")
    p.require(not prov.stop_requested(), "Stop requested before attempt admission")
    if args.mode == "formal":
        prov.require_formal_roster(args.profile, args.arm, args.seed, args.variant)
    attempts = list(trajectory.glob("attempt_*"))
    p.require(not any((attempt / "validation_frozen.json").exists() for attempt in attempts),
              "Trajectory already complete")
    p.require(args.mode != "force-vat" or len(attempts) < 12, "Screening attempt budget exhausted")
    lease = prov.require_lease(args.profile)
    output = trajectory / f"attempt_{uuid.uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    p.write_json(output / "attempt_manifest.json", dict(
        profile=args.profile, arm=arm, variant=args.variant, seed=args.seed, mode=args.mode,
        command=[sys.executable, *sys.argv], source_hash=prov.source_hash(),
        config_hash=p.digest(prov.config(args.profile, args.seed)), lease=lease, pid=os.getpid(),
        attempt=str(output), started_epoch=time.time(), saved_weights=0, test_access_count=0))
    cancelled = None

    def stop(signum, _frame):
        nonlocal cancelled
        cancelled = signal.Signals(signum).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    stopped = lambda: cancelled or prov.stop_requested()
    stage = "source_verification"
    try:
        prov.verify_sources()
        p.require(not stopped(), "Stop requested before CUDA initialization")
        stage = "cuda_initialization"
        device, live_lease = prov.device_for_lease(args.profile)
        p.require(live_lease == lease, "GPU lease changed during attempt admission")
        if args.mode == "force-vat":
            stage = "device_fixture"
            from .checks import parity
            from .check_selector import run as selector_checks
            p.write_json(output / "device_parity.json", dict(
                parity=parity(device, profiles=(args.profile,)), selector=selector_checks(device)))
        stage = "training_validation"
        run_trajectory(args.profile, arm, args.variant, args.seed, args.mode, device, lease, stopped, output)
    except BaseException as exc:
        p.write_json(output / "FAILED.json", dict(reason=str(exc), exception=type(exc).__name__,
                                                   profile=args.profile, arm=arm, seed=args.seed,
                                                   variant=args.variant, command=[sys.executable, *sys.argv],
                                                   lease=lease, signal=cancelled, exit_code=1, failure_stage=stage,
                                                   test_access_count=0, saved_weights=0))
        raise
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=prov.PROFILES, required=True)
    parser.add_argument("--mode", choices=("force-vat", "formal"), required=True)
    parser.add_argument("--arm", choices=prov.ARMS)
    parser.add_argument("--variant", choices=prov.VARIANTS, default="A0.5")
    parser.add_argument("--seed", choices=prov.SEEDS, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p.require(args.output.resolve() == prov.TRACK / "output", "Use the Track 3 output directory")
    p.require(args.mode != "force-vat" or (args.seed == 2022 and args.arm is None), "Force-VAT requires seed 2022")
    p.require(args.mode != "formal" or args.arm in prov.ARMS, "Formal arm required")
    prov.assert_runtime_environment()
    arm = args.arm if args.mode == "formal" else "FORCE_VAT"
    trajectory = args.output / args.profile / arm / f"s{args.seed}"
    with trajectory_lock(trajectory):
        return run_attempt(args, arm, trajectory)


if __name__ == "__main__":
    raise SystemExit(main())
