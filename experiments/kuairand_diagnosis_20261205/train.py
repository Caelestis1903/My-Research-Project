"""Execute one source-pinned, validation-only KuaiRand diagnostic trajectory."""
import argparse
import copy
import csv
import json
import math
import os
import random
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.evaluate import metrics
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.protocol import state_digest
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import views
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.protocol import setup as setup_exp069

from ._gaussian_objectives import losses as gaussian_losses
from ._hypergate import HyperGateAdapter
from .provenance import HERE, LOCK, RECSTUDIO, REPO, TRAIN_COUNTS, bytes_sha, digest, load_inputs, sha_file, verify_local_sources
from .sources import verify_recstudio

ARMS = {
    "B1_GD0_DETACH_EMB": (0,),
    "B2_GD02_DETACH_EMB": (0, 2),
    "A2_HG_SHADOW_EMA": (),
    "A1_M3_HG_PROTO": (),
}
HG = "A2_HG_SHADOW_EMA"
A1 = "A1_M3_HG_PROTO"
SEEDS = tuple(range(2022, 2027))
GA = REPO / "experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2"
EXP068 = LOCK["exp068_hypergate"]


class DetachedViewModel(views.MDMTRec):
    def forward(self, x, test_flag=False, *, view=None, kappa=.1):
        if view is None:
            return super().forward(x, test_flag=test_flag)
        hook = self.embedding.register_forward_hook(
            lambda module, inputs, output: views.apply_view(
                output.detach(), self.perturb_slices, view, kappa
            )
        )
        try:
            return super().forward(x, test_flag=test_flag)
        finally:
            hook.remove()


def config_for(arm):
    domains = ARMS[arm]
    fixed = bool(domains)
    return dict(
        batch_size=40960 if fixed else EXP068["batch_size"],
        eval_batch_size=EXP068["eval_batch_size"] if arm == HG else 40960,
        epochs=EXP068["epochs"], lr=.01 if fixed else EXP068["lr"],
        weight_decay=1e-5 if fixed else EXP068["weight_decay"],
        betas=EXP068["betas"], eps=EXP068["eps"], domains=domains,
        rho={"fixed_ema": .995} if fixed else {"ema_equiv": .995 ** (49 / 1959), "ema_fast": .999},
        dropout=0. if fixed else EXP068["dropout"], mix_lambda=.5 if fixed else 0.,
        kappa=.1 if fixed else 0., precision="float32", amp=False, tf32=False,
        expected_updates=2450 if fixed else 98000,
        adam_backend={"foreach": False, "fused": False, "amsgrad": False} if fixed else {},
    )


def build_model(bundle, arm):
    if arm == HG:
        cfg = EXP068
        mapped = {
            "embed_dim": cfg["embedding_dim"],
            "enable_embedding_gate": cfg["gates"]["embedding"],
            "enable_biasing_gate": cfg["gates"]["expert_bias"],
            "enable_fusion_gate": cfg["gates"]["fusion"],
            "gate_input_type": cfg["gate_input_type"],
            "aug_embed_dim": cfg["aug_dim"], "aug_layers": cfg["aug_dims"],
            "aug_dropout": cfg["aug_dropout"], "lambda_d": cfg["lambda_domain"],
            "lambda_t": cfg["lambda_task"], "num_experts": cfg["expert_num"],
        }
        for name in ("expert", "gate", "tower"):
            mapped.update({f"{name}_mlp_layer": cfg[f"{name}_dims"],
                           f"{name}_activation": cfg["activation"],
                           f"{name}_dropout": cfg["dropout"],
                           f"{name}_batch_norm": cfg["batch_norm"]})
        return HyperGateAdapter(vars(bundle.features), mapped, RECSTUDIO)

    source_conf = json.loads((GA / "vendor_ga31" / "resolved_protocol.json").read_text())
    model = views.make_model(bundle, source_conf["datasets"]["kuairand"])
    if sum(p.numel() for p in model.parameters()) != 1614254:
        raise ValueError("M3oE fixed1 parameter count changed")
    if arm == A1:
        for expert in (*model.expert, *model.domain_expert, *model.task_expert):
            expert.domain_specific.append(nn.Dropout(EXP068["dropout"]))
        for tower in model.tower:
            layers = list(tower.named_children())
            tower._modules.clear()
            for name, layer in layers:
                tower.add_module(name, layer)
                if isinstance(layer, nn.ReLU):
                    tower.add_module("dropout", nn.Dropout(EXP068["dropout"]))
    else:
        model.__class__ = DetachedViewModel
    return model


def setup(seed, arm, device):
    if ARMS[arm]:
        setup_exp069(seed, device)
    else:
        torch.set_num_threads(1)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)


def make_optimizer(model, config):
    return torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=config["lr"], weight_decay=config["weight_decay"], betas=tuple(config["betas"]),
        eps=config["eps"], **config["adam_backend"],
    )


def epoch_order(seed, size, epoch, loader):
    if loader is not None:
        return torch.randperm(size, generator=loader).numpy()
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, 1, 1, 1, epoch]))
    ).permutation(size)


class Shadow:
    def __init__(self, model, rho):
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.rho = rho
        self.target_params = tuple(self.model.parameters())
        self.source_params = tuple(model.parameters())
        self.target_buffers = tuple(self.model.buffers())
        self.source_buffers = tuple(model.buffers())

    @torch.no_grad()
    def update(self):
        torch._foreach_mul_(self.target_params, self.rho)
        torch._foreach_add_(self.target_params, self.source_params, alpha=1 - self.rho)
        for target, source in zip(self.target_buffers, self.source_buffers):
            target.copy_(source)


def trace_view(view, x, ids):
    domain = view["domain"]
    return dict(domain=domain, rows=view["rows"], key=view["key"], seed=view["seed"],
                noise_hash=view["hash"], row_ids_hash=bytes_sha(ids[x[:, -1] == domain]))


def objective(model, x, y, arm, config, seed, step):
    if arm == HG:
        return model.objective(x, y, torch.ones_like(y, dtype=torch.bool)), ()
    domains = config["domains"]
    if not domains:
        return {"loss": F.binary_cross_entropy(model(x.T), y)}, ()
    loss, info = gaussian_losses(model, x.T, y, domains, seed=seed, step=step,
                                 mix_lambda=config["mix_lambda"], kappa=config["kappa"])
    return {"loss": loss, "real_loss": info["real"].detach().mean()}, info["domain_views"]


def update(model, optimizer, shadows, x, y, arm, config, seed, step):
    optimizer.zero_grad(set_to_none=True)
    terms, views_info = objective(model, x, y, arm, config, seed, step)
    loss = terms["loss"]
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise FloatingPointError(f"Nonfinite or non-scalar objective at step {step}")
    loss.backward()
    optimizer.step()
    for shadow in shadows.values():
        shadow.update()
    return terms, views_info


def train_epoch(bundle, model, optimizer, shadows, loader, arm, config, seed, epoch, step, device):
    order = epoch_order(seed, len(bundle.train_y), epoch, loader)
    order_hash = bytes_sha(bundle.train_row_ids[order])
    model.train()
    sums = {}
    batch_trace = []
    start = time.perf_counter()
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        input_array = bundle.train_x[rows]
        x = torch.as_tensor(input_array, dtype=torch.float32, device=device)
        y = torch.as_tensor(bundle.train_y[rows], dtype=torch.float32, device=device)
        step += 1
        terms, view_info = update(model, optimizer, shadows, x, y, arm, config, seed, step)
        values = torch.stack([value.detach() for value in terms.values()]).cpu().tolist()
        for name, value in zip(terms, values):
            sums[name] = sums.get(name, 0.) + value * len(rows)
        if config["domains"]:
            ids = bundle.train_row_ids[rows]
            batch_trace.append(dict(epoch=epoch, batch=batch, global_step=step, rows=len(rows),
                                    original_row_hash=bytes_sha(ids),
                                    views=[trace_view(view, input_array, ids) for view in view_info]))
    torch.cuda.synchronize(device)
    covered = sum(view["rows"] for item in batch_trace for view in item["views"])
    expected_coverage = sum(TRAIN_COUNTS[d] for d in config["domains"])
    if covered != expected_coverage or batch != config["expected_updates"] // config["epochs"]:
        raise AssertionError(f"Unexpected perturbation coverage or update count at epoch {epoch}")
    return dict(
        train_seconds=time.perf_counter() - start, optimizer_steps=step, updates=batch,
        backward_calls=batch, ema_updates=batch, exposure_rows=len(order), covered_rows=covered,
        train_objective={name: acc / len(order) for name, acc in sums.items()},
        row_order_hash=order_hash,
    ), batch_trace


@torch.inference_mode()
def evaluate(model, bundle, arm, config, device):
    was_training = model.training
    model.eval()
    predictions = []
    batch = config["eval_batch_size"]
    try:
        for start in range(0, len(bundle.val_y), batch):
            x = torch.as_tensor(bundle.val_x[start:start + batch].copy(), device=device)
            output = model(x).float().sigmoid() if arm == HG else model(x.T)
            predictions.append(output.cpu().numpy())
    finally:
        model.train(was_training)
    values = metrics(bundle.val_y, np.concatenate(predictions), bundle.val_x[:, -1])
    for d in range(3):
        for t in range(2):
            cell = f"d{d}t{t}"
            values[f"{cell}_n"] = values.pop(f"{cell}_count")
            values[f"{cell}_positives"] = values.pop(f"{cell}_positive")
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Validation metrics require all six finite cells")
    return values


def best_by_readout(rows):
    best = {}
    for row in rows:
        readout = row["readout"]
        if readout not in best or (row["macro_auc"], -row["epoch"]) > (
            best[readout]["macro_auc"], -best[readout]["epoch"]
        ):
            best[readout] = row
    return best


def write_json(path, payload):
    destination = path.with_suffix(".tmp")
    with destination.open("w") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    destination.replace(path)


def write_csv(path, rows):
    destination = path.with_suffix(".tmp")
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, train_objective=json.dumps(row["train_objective"], sort_keys=True)))
        stream.flush()
        os.fsync(stream.fileno())
    destination.replace(path)


def run(arm, seed, device, output, stopped):
    started = time.perf_counter()
    config = config_for(arm)
    local_sources = verify_local_sources()
    if arm == HG:
        verify_recstudio(RECSTUDIO)
    bundle = load_inputs()
    setup(seed, arm, device)
    model = build_model(bundle, arm).to(device)
    init_hash = state_digest(model.state_dict())
    optimizer = make_optimizer(model, config)
    shadows = {name: Shadow(model, rho) for name, rho in config["rho"].items()}
    readouts = {"online": model, **{name: shadow.model for name, shadow in shadows.items()}}
    loader = torch.Generator().manual_seed(seed + 11000) if config["domains"] else None
    source_hash = digest(local_sources)
    config_hash = digest(dict(config, hypergate=EXP068 if arm == HG else None))
    identity = dict(arm=arm, seed=seed, dataset="kuairand", split="validation",
                    data_hash=LOCK["data"]["data_hash"], source_hash=source_hash,
                    config_hash=config_hash, init_hash=init_hash, test_access_count=0)
    trajectory_id = digest(identity)
    identity["trajectory_id"] = trajectory_id
    properties = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=properties.name, device_uuid=str(properties.uuid),
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=torch.__version__)
    write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=local_sources,
        history=LOCK["history"], recstudio=LOCK["recstudio"] if arm == HG else [],
        hypergate=EXP068 if arm == HG else None, exp069_source_hash=LOCK["exp069_source_hash"],
        attempt=str(output.resolve()), attempt_started=time.time(), inputs=LOCK["data"],
    ))

    step = 0
    rows = []
    amp = torch.autocast(device_type="cuda", enabled=False)
    if stopped():
        return False
    with amp:
        for epoch in range(1, config["epochs"] + 1):
            epoch_start = time.perf_counter()
            train, batch_trace = train_epoch(
                bundle, model, optimizer, shadows, loader, arm, config, seed, epoch, step, device
            )
            step = train["optimizer_steps"]
            eval_start = time.perf_counter()
            evaluated = {
                name: dict(evaluate(estimator, bundle, arm, config, device),
                           model_hash=state_digest(estimator.state_dict()))
                for name, estimator in readouts.items()
            }
            train["validation_seconds"] = time.perf_counter() - eval_start
            train["wall_seconds"] = time.perf_counter() - epoch_start
            epoch_rows = [
                dict(**identity, epoch=epoch, readout=name, **train, **values)
                for name, values in evaluated.items()
            ]
            rows.extend(epoch_rows)
            write_json(output / f"epoch_{epoch:03d}.json", dict(rows=epoch_rows, batch_trace=batch_trace))
            print(json.dumps(dict(arm=arm, seed=seed, epoch=epoch, updates=step,
                                  train_seconds=train["train_seconds"], validation_seconds=train["validation_seconds"])),
                  flush=True)
            if stopped() and epoch != config["epochs"]:
                return False

    online = [row for row in rows if row["readout"] == "online"]
    exposures = sum(row["exposure_rows"] for row in online)
    if step != config["expected_updates"] or exposures != 100306600:
        raise AssertionError("Unexpected full-trajectory optimizer or exposure budget")
    best = best_by_readout(rows)
    cost = {field: sum(row[field] for row in online)
            for field in ("train_seconds", "validation_seconds", "covered_rows")}
    cost.update(training_seconds=cost["train_seconds"], wall_seconds=time.perf_counter() - started,
                exposure_rows=exposures, optimizer_steps=step,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    for row in rows:
        row["training_seconds"] = cost["training_seconds"]
        row["best_epoch"] = best[row["readout"]]["epoch"]
        row["selected"] = int(row["best_epoch"] == row["epoch"])
    csv_path = output / "validation_epochs.csv"
    write_csv(csv_path, rows)
    write_json(output / "_SUCCESS.json", dict(
        **identity, **runtime, **cost, complete=True, epochs=config["epochs"],
        row_count=len(rows), csv_sha256=sha_file(csv_path),
        selected={name: dict(epoch=row["epoch"], model_hash=row["model_hash"],
                             macro_auc=row["macro_auc"]) for name, row in best.items()},
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="New attempt directory")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        parser.error("--device requires an explicit available CUDA device such as cuda:0")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "STARTED.json").open("x") as stream:
        json.dump(dict(arm=args.arm, seed=args.seed, device=args.device, pid=os.getpid(),
                       started=time.time()), stream)
        stream.write("\n")
    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        completed = run(args.arm, args.seed, device, args.output, lambda: stop_signal is not None)
    except Exception as error:
        write_json(args.output / "FAILED.json", dict(type=type(error).__name__, message=str(error)))
        raise
    if not completed:
        write_json(args.output / "INTERRUPTED.json", dict(signal=stop_signal,
                   retry="Reseed and start from epoch 1 in a fresh attempt directory."))
        return 128 + stop_signal
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
