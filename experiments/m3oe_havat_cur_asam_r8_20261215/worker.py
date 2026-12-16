"""Train one pinned Round 8 trajectory and retain scalar Validation receipts."""

import argparse
import copy
import json
import math
import os
import resource
import signal
import time
from collections import deque
from pathlib import Path

from . import provenance

import numpy as np
import torch

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_step2_20261207 import worker as step2

from . import models

VERSION = provenance.VERSION
KUAI, ML = provenance.KUAI, provenance.ML
CUR, ASAM = provenance.ARMS
ONLINE, FAST, TEACHER, SLOW, MH_LOGIT, SWA = provenance.READOUTS
TRAIN_ROWS = provenance.EXPOSURE
VAL_ROWS = {dataset: sum(counts) for dataset, counts in provenance.VAL_COUNTS.items()}
CLEAN_EPOCHS = 3
SWA_WINDOW = 5
PARITY_FIELDS = {1: "epoch1_parity", 3: "epoch3_parity"}
DOMAIN_DISCREPANCY = tuple(f"mean_abs_adv_diff_d{domain}" for domain in range(3))
FORWARD_COUNTS = tuple(
    f"{path}_{unit}"
    for path in ("embedding", "natural", "probe", "perturbed", "teacher")
    for unit in ("rows", "forwards")
)
UPDATE_COUNTS = ("updates", "backward_calls", "ema_updates", "ema_fast_updates", "ema_teacher_updates",
                 "ema_slow_updates")
VALIDATION_COUNTS = ("validation_rows", "validation_batches", "validation_forwards")
TOTAL_FIELDS = (
    "train_seconds", "validation_seconds", "exposure_rows", "covered_rows", "probe_backward_calls",
    *UPDATE_COUNTS, *FORWARD_COUNTS, *VALIDATION_COUNTS,
)


def native_clean(config, epoch):
    return config["dataset"] == KUAI and epoch <= CLEAN_EPOCHS


def configuration(args):
    dataset, arm = args.dataset, args.arm
    if arm not in provenance.ARMS_BY_DATASET[dataset]:
        raise ValueError(f"{arm} is not registered for {dataset}")
    rho, rho_teacher, rho_slow = provenance.ema_coefficients(dataset, arm)
    protocol = dict(provenance.PROTOCOL[dataset], model=provenance.MODEL_BY_ARM[arm], rho=rho,
                    rho_teacher=rho_teacher, rho_slow=rho_slow)
    for name in ("model", "epochs", "batch_size", "eval_batch_size", "lr", "weight_decay", "dropout",
                 "rho", "rho_teacher", "rho_slow"):
        argument = getattr(args, name, None)
        if argument is not None and argument != protocol[name]:
            raise ValueError(f"{dataset}/{arm} requires {name}={protocol[name]}")

    steps = provenance.UPDATES[dataset]
    active_epochs = protocol["epochs"] - CLEAN_EPOCHS
    ramp = 3 if arm == CUR else 6
    return dict(
        **protocol, dataset=dataset, arm=arm, split="validation",
        base_arm=baseline.A1, optimizer="Adam",
        decoupled_weight_decay=False, regularizer="none", dombal=False,
        lambda_tr=None, kappa=None, lambda_p=None,
        clean_epochs=CLEAN_EPOCHS,
        clean_supervised_kernel="probability_bce" if dataset == KUAI else "bce_with_logits",
        active_supervised_kernel="bce_with_logits", vat_kernel="bce_with_logits",
        learning_rate_schedule="constant", lambda_schedule=f"clip((epoch - 3) / {ramp}, 0, 1)",
        eps_rel_schedule="0.02 + 0.14 * clip((epoch - 4) / 8, 0, 1)" if arm == CUR else "0.10",
        asam_rho_schedule=None if arm == CUR else "0.05 * lambda",
        non_domain_width=provenance.NONDOMAIN_DIM[dataset], xi=.01, temperature=1.,
        fast_training_feedback=False, teacher_training_feedback=True, slow_training_feedback=False,
        swa_window=SWA_WINDOW, swa_snapshot_device="cpu",
        steps_per_epoch=steps, expected_short_batch=provenance.TAIL[dataset],
        expected_exposure_rows=TRAIN_ROWS[dataset] * protocol["epochs"],
        expected_clean_updates=steps * CLEAN_EPOCHS, expected_clean_rows=TRAIN_ROWS[dataset] * CLEAN_EPOCHS,
        expected_active_updates=steps * active_epochs, expected_active_rows=TRAIN_ROWS[dataset] * active_epochs,
    )


initialize_model = models.initialize_model
make_optimizer = baseline.make_optimizer


class TripleShadow:
    """Track three independent frozen shadows and a CPU-only Fast snapshot window."""

    def __init__(self, model, config):
        self.fast = baseline.Shadow(model, config["rho"])
        self.teacher = baseline.Shadow(model, config["rho_teacher"])
        self.slow = baseline.Shadow(model, config["rho_slow"])
        self.swa = copy.deepcopy(model).requires_grad_(False).eval()
        self.snapshots = deque(maxlen=SWA_WINDOW)
        self.fast.model.eval()
        self.teacher.model.eval()
        self.slow.model.eval()
        self.fast_updates = 0
        self.teacher_updates = 0
        self.slow_updates = 0

    def update(self):
        self.fast.update()
        self.fast_updates += 1
        self.teacher.update()
        self.teacher_updates += 1
        self.slow.update()
        self.slow_updates += 1

    def readouts(self):
        return {FAST: self.fast.model, TEACHER: self.teacher.model, SLOW: self.slow.model, SWA: self.swa}

    @torch.no_grad()
    def snapshot_fast(self):
        self.snapshots.append({
            name: value.detach().to(device="cpu", copy=True) for name, value in self.fast.model.state_dict().items()
        })
        if len(self.snapshots) == 1:
            self.swa.load_state_dict(self.snapshots[0])
            return
        average = {}
        for name, value in self.snapshots[0].items():
            values = [state[name] for state in self.snapshots]
            if value.is_floating_point() or value.is_complex():
                average[name] = torch.stack(values).mean(dim=0)
            else:
                if any(not torch.equal(value, candidate) for candidate in values[1:]):
                    raise ValueError(f"Non-floating Fast buffer changed in the SWA window: {name}")
                average[name] = value
        self.swa.load_state_dict(average)


def optimizer_groups(optimizer):
    return [
        dict(weight_decay=group["weight_decay"], tensor_count=len(group["params"]),
             parameter_count=sum(param.numel() for param in group["params"]))
        for group in optimizer.param_groups
    ]


def forward_counts(rows, updates, active, config):
    second = int(active and config["arm"] == ASAM)
    passes = dict(embedding=1 + second, natural=1 + second, probe=int(active),
                  perturbed=int(active) + second, teacher=int(active))
    return {f"{name}_{unit}": count * amount
            for name, count in passes.items() for unit, amount in (("rows", rows), ("forwards", updates))}


def training_diagnostics(supervised, vat, total, emb_norm, trunk_norm, arm, epoch, *,
                         asam_loss=None, asam_pert_norm=None, grad_nonzero=None, difference=(None,) * 3):
    diagnostics = dict(
        train_sup_loss=supervised, train_vat_loss=vat, train_total_loss=total, train_asam_loss=asam_loss,
        eps_rel=models.epsilon_relative(arm, epoch), asam_rho=models.asam_radius(arm, epoch),
        asam_pert_norm=asam_pert_norm, emb_nd_norm_mean=emb_norm, trunk_h_norm_mean=trunk_norm,
        adv_grad_nonzero_frac=grad_nonzero,
    )
    diagnostics["lambda"] = models.consistency_weight(arm, epoch)
    diagnostics.update(zip(DOMAIN_DISCREPANCY, difference, strict=True))
    if not all(value is None or math.isfinite(value) for value in diagnostics.values()):
        raise FloatingPointError("Nonfinite training diagnostics")
    return dict(diagnostics, train_objective=dict(loss=total, **diagnostics))


def train_clean_fixed1(bundle, model, optimizer, shadows, config, seed, epoch, step, device):
    norm_sums = torch.zeros(2, device=device, dtype=torch.float64)
    embedding_calls = trunk_calls = 0
    skip = None

    @torch.no_grad()
    def measure_embedding(_layer, _args, output):
        nonlocal embedding_calls
        embedding_calls += 1
        norm_sums[0].add_(output[:, :config["non_domain_width"]].norm(dim=1).sum(dtype=torch.float64))

    def capture_skip(_layer, _args, output):
        nonlocal skip
        skip = output.detach()

    @torch.no_grad()
    def measure_trunk(_layer, _args, output):
        nonlocal skip, trunk_calls
        trunk_calls += 1
        norm_sums[1].add_((output + skip).norm(dim=1).sum(dtype=torch.float64))
        skip = None

    with (model.embedding.register_forward_hook(measure_embedding),
          model.skip_conn.register_forward_hook(capture_skip),
          model.star_mlp.register_forward_hook(measure_trunk)):
        train = step2.train_epoch(bundle, model, optimizer, shadows, config, None, None, seed, epoch, step, device)
    loss = train["train_objective"]["loss"]
    rows, updates = train["exposure_rows"], train["updates"]
    if embedding_calls != updates or trunk_calls != updates:
        raise AssertionError(f"Unexpected native forward budget at epoch {epoch}")
    emb_norm, trunk_norm = (value / rows for value in norm_sums.cpu().tolist())
    return dict(
        train, **forward_counts(rows, updates, False, config), probe_backward_calls=0,
        **training_diagnostics(loss, None, loss, emb_norm, trunk_norm, config["arm"], epoch),
    )


def train_batch(model, optimizer, shadows, config, x, y, seed, epoch, step):
    masks = models.membership(x[:, -1])
    terms = models.backward_batch(
        model, shadows.teacher.model, optimizer, x, y, masks,
        dataset=config["dataset"], arm=config["arm"], seed=seed, epoch=epoch, step=step,
    )
    optimizer.step()
    shadows.update()
    return terms, masks


class EpochDiagnostics:
    """Accumulate detached row sums on the training device."""

    def __init__(self, device):
        self.sums = torch.zeros(14, device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, terms, masks):
        rows = masks.size(1)
        self.sums[0].add_(terms.supervised, alpha=rows)
        self.sums[1].add_(terms.loss, alpha=rows)
        self.sums[2].add_(terms.emb_norm.sum(dtype=torch.float64))
        self.sums[3].add_(terms.trunk_norm.sum(dtype=torch.float64))
        self.sums[8:11].add_(masks.sum(dim=1))
        if terms.vat is not None:
            self.sums[4].add_(terms.vat, alpha=rows)
            self.sums[5].add_(terms.grad_nonzero.sum())
            per_row = terms.abs_difference.sum(dim=1, dtype=torch.float64)
            self.sums[11:14].add_((masks * per_row).sum(dim=1))
        if terms.asam_loss is not None:
            self.sums[6].add_(terms.asam_loss, alpha=rows)
            self.sums[7].add_(terms.asam_pert_norm, alpha=rows)

    def finish(self, rows, model, arm, epoch):
        (supervised, total, emb, trunk, vat, grad_nonzero, asam, ascent_norm,
         *domain_values) = self.sums.cpu().tolist()
        domain_counts, discrepancies = domain_values[:3], domain_values[3:]
        if sum(domain_counts) != rows:
            raise AssertionError("Unexpected training domain count")
        active = epoch > CLEAN_EPOCHS
        active_asam = active and arm == ASAM
        difference = tuple(value / (count * model.task_num) if active and count else None
                           for count, value in zip(domain_counts, discrepancies, strict=True))
        return training_diagnostics(
            supervised / rows, vat / rows if active else None, total / rows, emb / rows, trunk / rows, arm, epoch,
            asam_loss=asam / rows if active_asam else None, asam_pert_norm=ascent_norm / rows if active_asam else None,
            grad_nonzero=grad_nonzero / rows if active else None, difference=difference,
        )


def train_logits_epoch(bundle, model, optimizer, shadows, config, seed, epoch, step, device, expected_order):
    dataset, arm = config["dataset"], config["arm"]
    order = provenance.epoch_order(dataset, seed, epoch, bundle)
    order_hash = provenance.ordered_row_hash(dataset, order, bundle)
    if order_hash != expected_order:
        raise ValueError(f"Frozen row order differs for {dataset}, seed {seed}, epoch {epoch}")
    active = epoch > CLEAN_EPOCHS
    model.train()
    diagnostics = EpochDiagnostics(device)
    start = time.perf_counter()
    seen = 0
    batch_size = config["batch_size"]
    for batch, offset in enumerate(range(0, len(order), batch_size), 1):
        rows = order[offset:offset + batch_size]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        terms, masks = train_batch(model, optimizer, shadows, config, x, y, seed, epoch, step)
        diagnostics.add(terms, masks)
        seen += len(rows)
    if len(rows) != config["expected_short_batch"]:
        raise AssertionError(f"Unexpected tail batch at epoch {epoch}")
    epoch_metrics = diagnostics.finish(seen, model, arm, epoch)
    return dict(
        train_seconds=time.perf_counter() - start, optimizer_steps=step, updates=batch,
        backward_calls=batch * (1 + int(active and arm == ASAM)), ema_updates=batch,
        exposure_rows=seen, covered_rows=seen if active else 0,
        row_order_hash=order_hash, probe_backward_calls=batch if active else 0,
        **forward_counts(seen, batch, active, config), **epoch_metrics,
    )


def train_epoch(bundle, model, optimizer, shadows, config, seed, epoch, step, device, expected_order):
    fast_start, teacher_start, slow_start = shadows.fast_updates, shadows.teacher_updates, shadows.slow_updates
    if native_clean(config, epoch):
        train = train_clean_fixed1(bundle, model, optimizer, shadows, config, seed, epoch, step, device)
    else:
        train = train_logits_epoch(bundle, model, optimizer, shadows, config, seed, epoch, step, device, expected_order)
    train.update(ema_fast_updates=shadows.fast_updates - fast_start,
                 ema_teacher_updates=shadows.teacher_updates - teacher_start,
                 ema_slow_updates=shadows.slow_updates - slow_start)
    updates = config["steps_per_epoch"]
    expected_backwards = updates * (1 + int(config["arm"] == ASAM and epoch > CLEAN_EPOCHS))
    if (train["row_order_hash"] != expected_order or train["optimizer_steps"] != epoch * updates
            or train["exposure_rows"] != TRAIN_ROWS[config["dataset"]]
            or train["backward_calls"] != expected_backwards
            or any(train[key] != updates for key in UPDATE_COUNTS if key != "backward_calls")):
        raise ValueError(f"Frozen row order or update budget differs at epoch {epoch}")
    return train


def validation_metrics(bundle, predictions):
    values = baseline.metrics(bundle.val_y, np.concatenate(predictions), bundle.val_x[:, -1])
    for cell in provenance.CELLS:
        values[f"{cell}_n"] = values.pop(f"{cell}_count")
        values[f"{cell}_positives"] = values.pop(f"{cell}_positive")
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Validation metrics require all six finite cells")
    return values


@torch.inference_mode()
def evaluate_readouts(model, shadows, bundle, config, device, epoch):
    evaluators = {ONLINE: model, **shadows.readouts()}
    hashes = {name: baseline.state_digest(estimator.state_dict()) for name, estimator in evaluators.items()}
    hashes[MH_LOGIT] = provenance.digest([hashes[FAST], hashes[SLOW]])
    predictions = {name: [] for name in provenance.READOUTS}
    legacy = native_clean(config, epoch)
    modes = {name: estimator.training for name, estimator in evaluators.items()}
    for estimator in evaluators.values():
        estimator.eval()
    try:
        batch_size = config["eval_batch_size"]
        for start in range(0, len(bundle.val_y), batch_size):
            x = torch.as_tensor(bundle.val_x[start:start + batch_size].copy(), device=device)
            masks = models.membership(x[:, -1])
            if legacy:
                online = model(x.T)
                fast, z_fast = models.native_probabilities_and_logits(evaluators[FAST], x, masks)
            else:
                online = models.forward_clean_logits(model, x, masks).sigmoid()
                z_fast = models.forward_clean_logits(evaluators[FAST], x, masks)
                fast = z_fast.sigmoid()
            z_slow = models.forward_clean_logits(evaluators[SLOW], x, masks)
            probabilities = {
                ONLINE: online, FAST: fast, SLOW: z_slow.sigmoid(),
                TEACHER: models.forward_clean_logits(evaluators[TEACHER], x, masks).sigmoid(),
                MH_LOGIT: models.mh_logits(z_fast, z_slow).sigmoid(),
                SWA: models.forward_clean_logits(evaluators[SWA], x, masks).sigmoid(),
            }
            for name, values in probabilities.items():
                predictions[name].append(values.cpu().numpy())
    finally:
        for name, estimator in evaluators.items():
            estimator.train(modes[name])
    return {name: dict(validation_metrics(bundle, predictions[name]), model_hash=hashes[name])
            for name in provenance.READOUTS}


def resources(device):
    return dict(
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        cuda_reserved_bytes=torch.cuda.memory_reserved(device),
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def runtime_identity(device):
    props = torch.cuda.get_device_properties(device)
    return dict(device=str(device), device_name=props.name, device_uuid=str(props.uuid),
                pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                cuda=torch.version.cuda, torch=torch.__version__)


def selected_readouts(rows):
    return {name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
            for name, row in baseline.best_by_readout(rows).items()}


def run(args, config, device, stopped):
    started = time.perf_counter()
    dataset, arm, seed = args.dataset, args.arm, args.seed
    output = args.output
    torch.set_num_threads(1)
    sources = provenance.verify_local_sources()
    reference = provenance.verify_reference_receipt(dataset, args.reference_manifest, seed)
    bundle = provenance.load_inputs(dataset, args.data_root)
    model = initialize_model(bundle, dataset, arm, seed, device)
    init_hash = baseline.state_digest(model.state_dict())
    if init_hash != reference["init_hash"]:
        raise ValueError(f"Base initialization differs from frozen {dataset} seed {seed}")
    optimizer = make_optimizer(model, config)
    shadows = TripleShadow(model, config)
    shadow_init_hashes = {name: baseline.state_digest(estimator.state_dict())
                          for name, estimator in shadows.readouts().items()}
    if any(hash_ != init_hash for hash_ in shadow_init_hashes.values()):
        raise ValueError("Initial EMA parameters differ from online parameters")
    identity = dict(
        arm=arm, seed=seed, dataset=dataset, split="validation", base_init_hash=init_hash,
        data_hash=provenance.DATA_HASH[dataset], source_hash=provenance.digest(sources),
        config_hash=provenance.digest(config), init_hash=init_hash, version=VERSION, test_access_count=0,
        reference_hash=reference["reference_hash"],
    )
    identity["trajectory_id"] = provenance.digest(identity)
    runtime = runtime_identity(device)
    readouts = list(provenance.READOUTS)
    calibration_stop = getattr(args, "stop_after_epoch", None)
    groups = optimizer_groups(optimizer)
    expected_parameters = provenance.PARAM_COUNTS[dataset][arm]
    if len(groups) != 1 or groups[0]["parameter_count"] != expected_parameters:
        raise ValueError(f"Unexpected Adam parameter group for {dataset}/{arm}")
    provenance.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=sources, data_root=str(args.data_root),
        inputs=provenance.DATA_PINS[dataset], attempt=str(output.resolve()), attempt_started=time.time(),
        reference_manifest=str(args.reference_manifest), readouts=readouts, shadow_init_hashes=shadow_init_hashes,
        parameter_count=groups[0]["parameter_count"], optimizer_groups=groups,
        stop_after_epoch=calibration_stop,
    ))
    print(json.dumps(dict(dataset=dataset, arm=arm, seed=seed, device=str(device), init_hash=init_hash,
                          reference_hash=reference["reference_hash"])), flush=True)
    parity = dict.fromkeys(PARITY_FIELDS.values())
    step = 0
    rows = []
    epochs = {}
    csv_path = output / "validation_epochs.csv"
    expected_val_rows = VAL_ROWS[dataset]
    validation_batches = math.ceil(expected_val_rows / config["eval_batch_size"])
    model_evaluations = len(shadows.readouts()) + 1
    if len(bundle.val_y) != expected_val_rows:
        raise ValueError(f"Unexpected Validation rows for {dataset}")
    for epoch in range(1, (calibration_stop or config["epochs"]) + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        expected_order = reference["order_hashes"][epoch]
        train = train_epoch(bundle, model, optimizer, shadows, config, seed, epoch, step, device, expected_order)
        step = train["optimizer_steps"]
        eval_start = time.perf_counter()
        shadows.snapshot_fast()
        evaluated = evaluate_readouts(model, shadows, bundle, config, device, epoch)
        memory = resources(device)
        train.update(
            validation_seconds=time.perf_counter() - eval_start, wall_seconds=time.perf_counter() - epoch_start,
            validation_batches=validation_batches, validation_rows=expected_val_rows * model_evaluations,
            validation_forwards=validation_batches * model_evaluations, **memory,
            swa_snapshot_count=len(shadows.snapshots),
            batch_size=config["batch_size"], last_batch_size=config["expected_short_batch"],
            lr=optimizer.param_groups[0]["lr"],
        )
        epoch_proofs = dict.fromkeys(PARITY_FIELDS.values())
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        if native_clean(config, epoch) and epoch in PARITY_FIELDS:
            wd = reference["wd_record"]
            proof = provenance.fixed1_parity_proof(wd, epoch)
            provenance.verify_fixed1_parity(wd, proof, {row["readout"]: row for row in epoch_rows}, train, epoch)
            parity[PARITY_FIELDS[epoch]] = epoch_proofs[PARITY_FIELDS[epoch]] = proof
        rows.extend(epoch_rows)
        epochs[epoch] = dict(rows=epoch_rows, train=train, resources=memory, **epoch_proofs)
        provenance.write_json(output / f"epoch_{epoch:03d}.json", epochs[epoch])
        baseline.write_csv(csv_path, rows)
        print(json.dumps(dict(
            dataset=dataset, arm=arm, seed=seed, epoch=epoch, optimizer_steps=step,
            **{key: train[key] for key in ("train_seconds", "validation_seconds", "peak_cuda_reserved_bytes")},
        )), flush=True)
    if stopped():
        return False

    online = [row for row in rows if row["readout"] == ONLINE]
    totals = {key: sum(row[key] for row in online) for key in TOTAL_FIELDS}
    clean_epochs = min(CLEAN_EPOCHS, len(online))
    active_epochs = len(online) - clean_epochs
    expected_backward_calls = step + active_epochs * config["steps_per_epoch"] * int(arm == ASAM)
    expected_forwards = forward_counts(TRAIN_ROWS[dataset] * clean_epochs,
                                       config["steps_per_epoch"] * clean_epochs, False, config)
    active_forwards = forward_counts(TRAIN_ROWS[dataset] * active_epochs,
                                    config["steps_per_epoch"] * active_epochs, True, config)
    if (len(online) != (calibration_stop or config["epochs"]) or len(rows) != len(readouts) * len(online)
            or step != config["steps_per_epoch"] * len(online)
            or totals["backward_calls"] != expected_backward_calls
            or any(totals[key] != step for key in UPDATE_COUNTS if key != "backward_calls")
            or totals["exposure_rows"] != len(online) * TRAIN_ROWS[dataset]
            or totals["covered_rows"] != active_epochs * TRAIN_ROWS[dataset]
            or totals["probe_backward_calls"] != active_epochs * config["steps_per_epoch"]
            or any(totals[key] != value + active_forwards[key] for key, value in expected_forwards.items())):
        raise AssertionError("Unexpected final epoch, optimizer, EMA, forward or exposure budget")
    if not calibration_stop:
        best = baseline.best_by_readout(rows)
        for row in rows:
            row.update(training_seconds=totals["train_seconds"], best_epoch=best[row["readout"]]["epoch"])
            row["selected"] = int(row["epoch"] == row["best_epoch"])
        for epoch, payload in epochs.items():
            provenance.write_json(output / f"epoch_{epoch:03d}.json", payload)
        baseline.write_csv(csv_path, rows)
    provenance.write_json(output / ("CALIBRATED.json" if calibration_stop else "_SUCCESS.json"), dict(
        **identity, **totals, **runtime, **resources(device), complete=calibration_stop is None, optimizer_steps=step,
        epochs=len(online), row_count=len(rows), readouts=readouts, csv_sha256=provenance.sha_file(csv_path),
        training_seconds=totals["train_seconds"], wall_seconds=time.perf_counter() - started, **parity,
        selected=selected_readouts(rows),
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(KUAI, ML), required=True)
    parser.add_argument("--arm", choices=provenance.ARMS, required=True)
    parser.add_argument("--model", choices=tuple(dict.fromkeys(provenance.MODEL_BY_ARM.values())))
    parser.add_argument("--seed", type=int, choices=provenance.SEEDS, required=True)
    parser.add_argument("--device", required=True)
    for name in ("data-root", "output", "reference-manifest"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("lr", "weight-decay", "dropout", "rho", "rho-teacher", "rho-slow"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--stop-after-epoch", type=int, choices=(4,))
    args = parser.parse_args()
    try:
        config = configuration(args)
        device = torch.device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if not all(path.is_absolute() for path in (args.output, args.data_root, args.reference_manifest)):
        parser.error("--output, --data-root and --reference-manifest require absolute paths")
    if device.type != "cuda" or device.index is None or not 0 <= device.index < torch.cuda.device_count():
        parser.error("An explicit available CUDA device such as cuda:0 is required")
    args.output.mkdir(parents=True, exist_ok=False)
    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        provenance.write_json(args.output / "STARTED.json", dict(
            dataset=args.dataset, arm=args.arm, seed=args.seed, **runtime_identity(device), started=time.time(),
        ))
        with torch.autocast(device_type="cuda", enabled=False):
            complete = run(args, config, device, lambda: stop_signal is not None)
    except Exception as exc:
        provenance.write_json(args.output / "FAILED.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    if not complete:
        provenance.write_json(args.output / "INTERRUPTED.json", dict(signal=stop_signal, retry="fresh attempt"))
        return 128 + stop_signal
    return 0
