"""Train one frozen KuaiRand Step 2 trajectory and retain Validation scalars."""
import argparse
import json
import os
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205.provenance import INPUT_ROOT
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.protocol import derive_seed

HERE = Path(__file__).resolve().parent
M3 = "m3oe-fixed1-a1"
HG = "hypergate-a2"
ARMS = {
    "S2_M3_WD": (M3, ("none",), False),
    "S2_M3_TRUST": (M3, ("trust",), False),
    "S2_M3_PERTURB": (M3, ("perturb",), False),
    "S2_M3_DOMBAL_TRUST": (M3, ("trust",), True),
    "S2_M3_DOMBAL_PERTURB": (M3, ("perturb",), True),
    "S2_HG_BEST_REG": (HG, ("trust", "perturb"), False),
    "S2_HG_DOMBAL_BEST": (HG, ("trust", "perturb"), True),
}
PINNED_BASE = {
    "train.py": "0b4906768f8fe42b90bdbf5eb36f8d7712b161f82b1c1144717ff696a95dc220",
    "SOURCE_LOCK.json": "8bfe0807f1fdbbec9b133e9abe19bf295822e66288d77b1fded46a1b15180558",
}


def configuration(args):
    model, regularizers, dombal = ARMS[args.arm]
    if (args.model != model or args.regularizer not in regularizers or args.dombal != dombal):
        raise ValueError(f"Model, regularizer or DOMBAL inconsistent with {args.arm}")
    if not args.data_root.is_absolute() or args.data_root.resolve() != INPUT_ROOT.resolve():
        raise ValueError(f"Expected frozen data root {INPUT_ROOT}")
    if args.regularizer == "trust":
        expected_coefficients = (.05, None, None)
    elif args.regularizer == "perturb":
        expected_coefficients = (None, .1, .5)
    else:
        expected_coefficients = (None, None, None)
    if (args.lambda_tr, args.kappa, args.lambda_p) != expected_coefficients:
        raise ValueError(f"Invalid coefficients for {args.regularizer}: expected {expected_coefficients}")

    base_arm = baseline.HG if model == HG else baseline.A1
    original = baseline.config_for(base_arm)
    protocol = dict(
        batch_size=original["batch_size"], eval_batch_size=original["eval_batch_size"],
        epochs=original["epochs"], lr=original["lr"], dropout=original["dropout"],
        weight_decay=0. if model == HG else 1e-5, rho=original["rho"]["ema_fast"],
    )
    for key, expected in protocol.items():
        if getattr(args, key) != expected:
            raise ValueError(f"{args.arm} requires {key}={expected}")
    if model == HG:
        architecture = baseline.EXP068
    else:
        source = baseline.GA / "vendor_ga31" / "resolved_protocol.json"
        architecture = dict(json.loads(source.read_text())["model"], hidden_relu_dropout=args.dropout)
    return dict(
        **protocol, base_arm=base_arm, model=model, architecture=architecture,
        regularizer=args.regularizer, dombal=dombal, lambda_tr=args.lambda_tr,
        kappa=args.kappa, lambda_p=args.lambda_p, expected_updates=original["expected_updates"],
        betas=original["betas"], eps=original["eps"], adam_backend=original["adam_backend"],
        precision="float32", amp=False, tf32=False,
    )


def domain_statistics(x, y):
    domain = x[:, -1].astype(np.int64)
    counts = np.bincount(domain, minlength=3)
    positives = np.stack([np.bincount(domain, weights=task, minlength=3) for task in y.T], axis=1)
    minimum = positives.min(axis=1)
    alpha = np.sqrt(minimum.min() / minimum)
    balance = counts.sum() / (np.sqrt(counts) * np.sqrt(counts).sum())
    return dict(rows=counts.tolist(), positives=positives.astype(np.int64).tolist(),
                alpha=alpha.tolist(), balance=balance.tolist())


def embedding_layer(model, hypergate):
    return model.network.embedding if hypergate else model.embedding


def prediction_terms(model, x, y, hypergate, *, natural):
    if hypergate:
        logits, aux = model._forward_terms(x, labels=y if natural else None)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        return bce.sum(dim=1), {key: aux[key] for key in ("domain_aux", "task_aux")} if natural else {}
    bce = F.binary_cross_entropy(model(x.T), y, reduction="none")
    return bce.mean(dim=1), {}


def perturb_embedding(embedding, teacher, alpha, seed, step, kappa):
    with torch.no_grad():
        drift = (embedding - teacher).abs() + 1e-6
        direction = drift / (drift.square().mean(dim=1, keepdim=True).sqrt() + 1e-8)
        scale = embedding.square().mean(dim=1, keepdim=True).sqrt()
        key = derive_seed(f"kuairand-step2-20261207|{seed}|{step}")
        rng = torch.Generator(device=embedding.device).manual_seed(key)
        noise = torch.randn(embedding.shape, device=embedding.device, dtype=embedding.dtype, generator=rng)
        delta = kappa * alpha[:, None] * scale * direction * noise
    return embedding + delta


def objective(model, shadow, x, y, config, alpha, balance, seed, step):
    regularizer = config["regularizer"]
    if regularizer == "none":
        # The WD reference uses the original A1 reduction and changes Adam weight decay.
        return baseline.objective(model, x, y, baseline.A1, {"domains": ()}, seed, step)[0]
    hypergate = config["base_arm"] == baseline.HG
    layer = embedding_layer(model, hypergate)
    shadow_layer = embedding_layer(shadow.model, hypergate)
    domain = x[:, -1].long()
    sample_alpha = alpha[domain]
    embedding = teacher = None

    def capture(_layer, args, kwargs, output):
        nonlocal embedding, teacher
        embedding = output.flatten(1)
        with torch.no_grad():
            teacher = shadow_layer(*args, **kwargs).flatten(1)

    with layer.register_forward_hook(capture, with_kwargs=True):
        per_row, aux = prediction_terms(model, x, y, hypergate, natural=True)
    predictive = (balance[domain] * per_row).mean() if config["dombal"] else per_row.mean()
    natural = sum(aux.values(), predictive)
    if regularizer == "trust":
        distance = (embedding - teacher).square().sum(dim=1) / (teacher.square().sum(dim=1) + 1e-8)
        penalty = config["lambda_tr"] * (sample_alpha * distance).mean()
    else:
        view = perturb_embedding(embedding, teacher, sample_alpha, seed, step, config["kappa"])
        with layer.register_forward_hook(lambda module, args, original: view.reshape_as(original)):
            perturbed, _ = prediction_terms(model, x, y, hypergate, natural=False)
        penalty = config["lambda_p"] * (sample_alpha * perturbed).mean()
    return dict(loss=natural + penalty, predictive=predictive, **aux, **{regularizer: penalty})


def update(model, optimizer, shadow, x, y, config, alpha, balance, seed, step):
    optimizer.zero_grad(set_to_none=True)
    terms = objective(model, shadow, x, y, config, alpha, balance, seed, step)
    if not torch.isfinite(terms["loss"]):
        raise FloatingPointError(f"Nonfinite training objective at step {step}")
    terms["loss"].backward()
    optimizer.step()
    shadow.update()
    return terms


def train_epoch(bundle, model, optimizer, shadow, config, alpha, balance, seed, epoch, step, device):
    order = baseline.epoch_order(seed, len(bundle.train_y), epoch, None)
    order_hash = baseline.bytes_sha(bundle.train_row_ids[order])
    sums = {}
    model.train()
    start = time.perf_counter()
    for batch, offset in enumerate(range(0, len(order), config["batch_size"]), 1):
        rows = order[offset:offset + config["batch_size"]]
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        step += 1
        terms = update(model, optimizer, shadow, x, y, config, alpha, balance, seed, step)
        values = torch.stack([value.detach() for value in terms.values()]).cpu().tolist()
        for name, value in zip(terms, values, strict=True):
            sums[name] = sums.get(name, 0.) + len(rows) * value
    torch.cuda.synchronize(device)
    if batch != config["expected_updates"] // config["epochs"]:
        raise AssertionError(f"Unexpected update count at epoch {epoch}")
    return dict(train_seconds=time.perf_counter() - start, updates=batch, optimizer_steps=step,
                backward_calls=batch, ema_updates=batch, exposure_rows=len(order),
                covered_rows=len(order) if config["regularizer"] == "perturb" else 0,
                train_objective={name: value / len(order) for name, value in sums.items()},
                row_order_hash=order_hash)


def run(args, config, device, stopped):
    started = time.perf_counter()
    base_arm = config["base_arm"]
    sources = baseline.verify_local_sources()
    for name, expected in PINNED_BASE.items():
        if baseline.sha_file(baseline.HERE / name) != expected:
            raise ValueError(f"EXP085 source differs from Step 2 specification: {name}")
    for path in (Path(__file__).resolve(), HERE / "examples" / "train.py"):
        sources[str(path.relative_to(baseline.REPO))] = baseline.sha_file(path)
    if base_arm == baseline.HG:
        baseline.verify_recstudio(baseline.RECSTUDIO)
    bundle = baseline.load_inputs()
    stats = domain_statistics(bundle.train_x, bundle.train_y)
    baseline.setup(args.seed, base_arm, device)
    model = baseline.build_model(bundle, base_arm).to(device)
    init_hash = baseline.state_digest(model.state_dict())
    optimizer = baseline.make_optimizer(model, config)
    shadow = baseline.Shadow(model, config["rho"])
    readouts = dict(online=model, ema_fast=shadow.model)
    alpha, balance = [torch.tensor(stats[key], device=device, dtype=torch.float32)
                      for key in ("alpha", "balance")]
    identity = dict(arm=args.arm, seed=args.seed, dataset="kuairand", split="validation",
                    data_hash=baseline.LOCK["data"]["data_hash"], source_hash=baseline.digest(sources),
                    config_hash=baseline.digest(config), init_hash=init_hash, test_access_count=0)
    identity["trajectory_id"] = baseline.digest(identity)
    props = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=props.name, device_uuid=str(props.uuid),
                   pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=torch.__version__)
    output = args.output
    baseline.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=sources, domain_statistics=stats,
        recstudio=baseline.LOCK["recstudio"] if base_arm == baseline.HG else [],
        data_root=str(args.data_root), inputs=baseline.LOCK["data"], attempt=str(output.resolve()),
        attempt_started=time.time(), readouts=list(readouts),
    ))
    rows = []
    step = 0
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        train = train_epoch(bundle, model, optimizer, shadow, config, alpha, balance,
                            args.seed, epoch, step, device)
        step = train["optimizer_steps"]
        eval_start = time.perf_counter()
        evaluated = {
            name: dict(baseline.evaluate(estimator, bundle, base_arm, config, device),
                       model_hash=baseline.state_digest(estimator.state_dict()))
            for name, estimator in readouts.items()
        }
        train["validation_seconds"] = time.perf_counter() - eval_start
        train["wall_seconds"] = time.perf_counter() - epoch_start
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        baseline.write_json(output / f"epoch_{epoch:03d}.json", dict(rows=epoch_rows))
        print(json.dumps(dict(arm=args.arm, seed=args.seed, epoch=epoch, optimizer_steps=step,
                              train_seconds=train["train_seconds"], validation_seconds=train["validation_seconds"])),
              flush=True)
    online = [row for row in rows if row["readout"] == "online"]
    exposures = sum(row["exposure_rows"] for row in online)
    if step != config["expected_updates"] or exposures != 100306600:
        raise AssertionError("Unexpected final optimizer or exposure budget")
    best = baseline.best_by_readout(rows)
    cost = {name: sum(row[name] for row in online) for name in ("train_seconds", "validation_seconds")}
    cost.update(training_seconds=cost["train_seconds"], wall_seconds=time.perf_counter() - started,
                exposure_rows=exposures, optimizer_steps=step,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    for row in rows:
        row["training_seconds"] = cost["training_seconds"]
        row["best_epoch"] = best[row["readout"]]["epoch"]
        row["selected"] = int(row["epoch"] == row["best_epoch"])
    csv_path = output / "validation_epochs.csv"
    baseline.write_csv(csv_path, rows)
    baseline.write_json(output / "_SUCCESS.json", dict(
        **identity, **cost, **runtime, complete=True, epochs=len(online), row_count=len(rows),
        readouts=list(readouts), csv_sha256=baseline.sha_file(csv_path),
        selected={name: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
                  for name, row in best.items()},
    ))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", choices=(M3, HG), required=True)
    parser.add_argument("--seed", type=int, choices=baseline.SEEDS, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("lr", "weight-decay", "dropout", "rho"):
        parser.add_argument(f"--{name}", type=float, required=True)
    parser.add_argument("--regularizer", choices=("none", "trust", "perturb"), required=True)
    parser.add_argument("--dombal", action="store_true")
    for name in ("lambda-tr", "kappa", "lambda-p"):
        parser.add_argument(f"--{name}", type=float)
    args = parser.parse_args()
    try:
        config = configuration(args)
    except ValueError as exc:
        parser.error(str(exc))
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        parser.error("An explicit available CUDA device such as cuda:0 is required")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "STARTED.json").open("x") as stream:
        json.dump(dict(arm=args.arm, seed=args.seed, device=args.device, pid=os.getpid(),
                       started=time.time()), stream)
    stop_signal = None

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        with torch.autocast(device_type="cuda", enabled=False):
            complete = run(args, config, device, lambda: stop_signal is not None)
    except Exception as exc:
        baseline.write_json(args.output / "FAILED.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    if not complete:
        baseline.write_json(args.output / "INTERRUPTED.json", dict(signal=stop_signal, retry="fresh attempt"))
        return 128 + stop_signal
    return 0
