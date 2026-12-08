"""Run one registered Direction A Phase 1 trajectory and retain Validation scalars."""
import argparse
import json
import os
import resource
import signal
import time
from pathlib import Path

import torch

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205.provenance import INPUT_ROOT, VAL_COUNTS

from .diagnostics import EmbeddingGroups, GateMoments
from .models import D1, D2, D3, D4, D5, GATES, GATE_KEYS, build_model, make_optimizer

HERE = Path(__file__).resolve().parent
M3 = "m3oe-fixed1-a1"
HG = "hypergate-a2"
ARMS = {D1: M3, D2: M3, D3: M3, D4: HG, D5: HG}
REF = {M3: "S2_M3_WD", HG: baseline.HG}
PINNED_BASE = {
    "train.py": "0b4906768f8fe42b90bdbf5eb36f8d7712b161f82b1c1144717ff696a95dc220",
    "build_tables.py": "9f23a0576169186c9f9fd6392d82364daf2e5bfdf5c742b2be6ff37acb056c08",
    "provenance.py": "3601440e017e0e291a28a91ebac1b51ac0a834c19f2d91bd098ff4ed5a57d178",
    "sources.py": "07d8a8f39f470c8d5763b4764da0271b584f466342be6ac9bd1d42319e7a76c6",
    "SOURCE_LOCK.json": "8bfe0807f1fdbbec9b133e9abe19bf295822e66288d77b1fded46a1b15180558",
}
PINNED_STEP2 = {
    "experiments/kuairand_step2_20261207/worker.py": "b04ddcc78b119632fdeb5368e5e2e767dcffd17d30d46f62bc1ef31b52e10764",
    "experiments/kuairand_step2_20261207/dispatch.py": "b5ff5104f905f837c109edcae6394d3643fd41194c3718ce7b107a540bd30eff",
}


def configuration(args):
    model = ARMS[args.arm]
    if args.model != model:
        raise ValueError(f"{args.arm} requires model {model}")
    if not args.data_root.is_absolute() or args.data_root.resolve() != INPUT_ROOT.resolve():
        raise ValueError(f"Expected frozen data root {INPUT_ROOT}")
    base_arm = baseline.HG if model == HG else baseline.A1
    original = baseline.config_for(base_arm)
    protocol = {key: original[key] for key in ("batch_size", "eval_batch_size", "epochs", "lr", "dropout")}
    protocol.update(weight_decay=0. if model == HG else 1e-5, rho=original["rho"]["ema_fast"])
    for key, value in protocol.items():
        if getattr(args, key) != value:
            raise ValueError(f"{args.arm} requires {key}={value}")

    if model == HG:
        architecture = dict(baseline.EXP068)
        architecture["gates"] = dict(zip(("embedding", "expert_bias", "fusion"), GATES[args.arm], strict=True))
        architecture.update(zip(GATE_KEYS, GATES[args.arm], strict=True))
        architecture.update(lambda_domain=0. if args.arm == D4 else .1,
                            lambda_task=0. if args.arm == D4 else .1)
    else:
        resolved = baseline.GA / "vendor_ga31" / "resolved_protocol.json"
        architecture = dict(json.loads(resolved.read_text())["model"], hidden_relu_dropout=args.dropout)
        if args.arm == D2:
            architecture.update(star_rank=16, star_relu_dropout=.3,
                                star_u_init="kaiming_uniform", star_v_init="zero")
        if args.arm == D3:
            architecture.update(fusion=dict(architecture["fusion"], bal_d=.5), shared_task_towers=2,
                                film_dim=64, film_init="zero", task_tower_source_indices=[0, 3])
    config = dict(
        **protocol, base_arm=base_arm, model=model, architecture=architecture, domains=(),
        expected_updates=original["expected_updates"], expected_exposure_rows=100_306_600,
        betas=original["betas"], eps=original["eps"], adam_backend=original["adam_backend"],
        precision="float32", amp=False, tf32=False,
    )
    if args.arm == D1:
        config["embedding_weight_decay"] = 0.
    return config


def verify_sources(reference_path, hypergate):
    pinned_base = {}
    for name, expected in PINNED_BASE.items():
        path = baseline.HERE / name
        actual = baseline.sha_file(path)
        if actual != expected:
            raise ValueError(f"EXP085 source differs from the pinned commit: {name}")
        pinned_base[str(path.relative_to(baseline.REPO))] = actual
    sources = baseline.verify_local_sources()
    sources.update(pinned_base)
    for path, expected in PINNED_STEP2.items():
        if baseline.sha_file(baseline.REPO / path) != expected:
            raise ValueError(f"EXP086 source differs from the pinned commit: {path}")
        sources[path] = expected

    paths = [HERE / name for name in
             ("models.py", "diagnostics.py", "worker.py", "dispatch.py", "build_tables.py", "examples/train.py")]
    paths.append(reference_path)
    if hypergate:
        baseline.verify_recstudio(baseline.RECSTUDIO)
        paths.extend(baseline.RECSTUDIO / entry["path"] for entry in baseline.LOCK["recstudio"])
    for path in paths:
        absolute = path.resolve()
        key = absolute.relative_to(baseline.REPO) if absolute.is_relative_to(baseline.REPO) else absolute
        sources[str(key)] = baseline.sha_file(absolute)
    return sources


def evaluate_hypergate(model, bundle, config, device):
    moments = GateMoments()

    def collect(_model, inputs, kwargs):
        return inputs, dict(kwargs, moments=moments)

    with model.register_forward_pre_hook(collect, with_kwargs=True):
        values = baseline.evaluate(model, bundle, baseline.HG, config, device)
    return values, moments.summarize(VAL_COUNTS)


def resource_peaks(device):
    return dict(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def run(args, config, device, stopped):
    from .build_tables import load_reference

    started = time.perf_counter()
    hypergate = args.model == HG
    output = args.output
    sources = verify_sources(args.references, hypergate)
    reference_sha = baseline.sha_file(args.references)
    reference = load_reference(args.references, REF[args.model], args.seed)
    bundle = baseline.load_inputs()
    base_arm = config["base_arm"]
    baseline.setup(args.seed, base_arm, device)
    model = build_model(bundle, args.arm, args.seed).to(device)
    init_hash = baseline.state_digest(model.state_dict())
    if args.arm in (D1, D4) and init_hash != reference["init_hash"]:
        raise ValueError(f"{args.arm} initial state differs from its frozen reference")
    optimizer = make_optimizer(model, args.arm, config)
    shadow = baseline.Shadow(model, config["rho"])
    readouts = dict(online=model, ema_fast=shadow.model)
    embedding_groups = None if hypergate else EmbeddingGroups(model, bundle)
    data_hash = baseline.LOCK["data"]["data_hash"]
    if reference["data_hash"] != data_hash:
        raise ValueError("Historical reference data hash differs from frozen inputs")
    identity = dict(arm=args.arm, seed=args.seed, dataset="kuairand", split="validation",
                    data_hash=data_hash, source_hash=baseline.digest(sources),
                    config_hash=baseline.digest(config), init_hash=init_hash, test_access_count=0)
    identity["trajectory_id"] = baseline.digest(identity)
    props = torch.cuda.get_device_properties(device)
    runtime = dict(device=str(device), device_name=props.name, device_uuid=str(props.uuid),
                   pid=os.getpid(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   cuda=torch.version.cuda, torch=torch.__version__)
    baseline.write_json(output / "run_manifest.json", dict(
        **identity, **runtime, config=config, local_sources=sources,
        recstudio=baseline.LOCK["recstudio"] if hypergate else [],
        data_root=str(args.data_root), inputs=baseline.LOCK["data"], attempt=str(output.resolve()),
        attempt_started=time.time(), readouts=list(readouts),
        references_sha256=reference_sha, reference_arm=reference["arm"],
        reference_trajectory_id=reference["trajectory_id"], reference_init_hash=reference["init_hash"],
        train_rows=len(bundle.train_y), validation_rows=len(bundle.val_y),
        train_domain_rows=list(baseline.TRAIN_COUNTS), validation_domain_rows=list(VAL_COUNTS),
    ))

    rows = []
    step = 0
    for epoch in range(1, config["epochs"] + 1):
        if stopped():
            return False
        epoch_start = time.perf_counter()
        train, _ = baseline.train_epoch(
            bundle, model, optimizer, {"ema_fast": shadow}, None, base_arm, config,
            args.seed, epoch, step, device,
        )
        step = train["optimizer_steps"]
        reference_order = reference["row_order_hashes"][epoch - 1]
        if train["row_order_hash"] != reference_order:
            raise ValueError(f"Training row order differs from frozen reference at epoch {epoch}")
        train["reference_row_order_hash"] = reference_order

        evaluated, diagnostics = {}, {}
        eval_start = time.perf_counter()
        for name, estimator in readouts.items():
            if stopped():
                return False
            if hypergate:
                values, diagnostic = evaluate_hypergate(estimator, bundle, config, device)
            else:
                values = baseline.evaluate(estimator, bundle, base_arm, config, device)
                diagnostic = embedding_groups.summarize(estimator, args.arm)
            for d in range(3):
                values[f"d{d}_auc"] = values[f"domain{d}_macro_auc"]
            evaluated[name] = dict(**values, model_hash=baseline.state_digest(estimator.state_dict()))
            diagnostics[name] = diagnostic
        train["validation_seconds"] = time.perf_counter() - eval_start
        train["wall_seconds"] = time.perf_counter() - epoch_start
        epoch_rows = [dict(**identity, epoch=epoch, readout=name, **train, **values)
                      for name, values in evaluated.items()]
        rows.extend(epoch_rows)
        baseline.write_json(output / f"epoch_{epoch:03d}.json", dict(
            rows=[dict(row, diagnostics=diagnostics[row["readout"]]) for row in epoch_rows],
            resources=resource_peaks(device),
        ))
        print(json.dumps(dict(arm=args.arm, seed=args.seed, epoch=epoch, optimizer_steps=step,
                              train_seconds=train["train_seconds"], validation_seconds=train["validation_seconds"])),
              flush=True)

    online = [row for row in rows if row["readout"] == "online"]
    exposures = sum(row["exposure_rows"] for row in online)
    if step != config["expected_updates"] or exposures != config["expected_exposure_rows"]:
        raise AssertionError("Unexpected final optimizer or exposure budget")
    if {name: [row["epoch"] for row in rows if row["readout"] == name] for name in readouts} != {
        name: list(range(1, config["epochs"] + 1)) for name in readouts
    }:
        raise AssertionError("Unexpected readout coverage")
    best = baseline.best_by_readout(rows)
    cost = {name: sum(row[name] for row in online) for name in ("train_seconds", "validation_seconds")}
    cost.update(training_seconds=cost["train_seconds"], wall_seconds=time.perf_counter() - started,
                exposure_rows=exposures, optimizer_steps=step, **resource_peaks(device))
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
    for name in ("data-root", "output", "references"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("epochs", "batch-size", "eval-batch-size"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("lr", "weight-decay", "dropout", "rho"):
        parser.add_argument(f"--{name}", type=float, required=True)
    args = parser.parse_args()
    try:
        config = configuration(args)
        if not args.references.is_absolute() or not args.references.is_file():
            raise ValueError("An absolute validated references manifest path is required")
        device = torch.device(args.device)
        if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
            raise ValueError("An explicit available CUDA device such as cuda:0 is required")
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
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
