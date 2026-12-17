"""Train one registered trajectory and deposit its Validation selections in RAM."""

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

from . import models, provenance as p, selection
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_hapsc_r2_20261214.worker import epoch_parity
from experiments.m3oe_havat_r5_20261215 import worker as r5_worker


def training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device, generator):
    order = p.epoch_order(key, epoch, bundle, generator)
    order_hash = p.r7.ordered_row_hash(key[0], order, bundle)
    if key[0] == p.KUAI:
        archived = p.wd_reference()["references"][p.r5.WD][str(key[2])]
        p.require(order_hash == archived["row_order_hashes"][epoch - 1], f"KuaiRand E{epoch} order differs")
        before = r5_worker.train_clean_fixed1 if epoch <= 3 else r5_worker.train_logits_epoch
        return before(bundle, model, optimizer, shadows, config, key[2], epoch, step, device, order_hash)

    model.train()
    started = time.perf_counter()
    sums = torch.zeros(11, device=device, dtype=torch.float64)
    batch_size = config["batch_size"]
    weight = models.consistency_weight(config, epoch)
    seen = 0
    for batch, offset in enumerate(range(0, len(order), batch_size), 1):
        window = order[offset:offset + batch_size]
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = models.r7.membership(x[:, -1])
        step += 1
        optimizer.zero_grad(set_to_none=True)
        terms = models.loss_terms(model, shadows.teacher.model, config, x, y, masks, epoch, step)
        terms.total.backward()
        optimizer.step()
        shadows.update()
        with torch.no_grad():
            rows = len(window)
            sums[0].add_(terms.supervised, alpha=rows)
            sums[2].add_(terms.total, alpha=rows)
            sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
            if terms.vat is not None:
                sums[1].add_(terms.vat, alpha=rows)
                sums[4].add_(terms.gradient_nonzero.sum())
                sums[5:8].add_(masks.sum(dim=1))
                sums[8:11].add_((masks * terms.difference.sum(dim=1, dtype=torch.float64)).sum(dim=1))
        seen += rows
    values = sums.cpu().tolist()
    p.require(seen == p.TRAIN_ROWS[key[0]] and len(window) == config["tail_rows"]
              and batch == config["steps_per_epoch"] and step == epoch * batch
              and all(math.isfinite(value) for value in values)
              and (not weight or sum(values[5:8]) == seen), f"Training geometry or diagnostics differ at E{epoch}")
    difference = tuple(value / (2 * count) if count else None
                       for count, value in zip(values[5:8], values[8:11], strict=True))
    return dict(
        train_seconds=time.perf_counter() - started, updates=batch, optimizer_steps=step,
        backward_calls=batch, ema_updates=batch, ema_fast_updates=batch, ema_teacher_updates=batch,
        exposure_rows=seen, covered_rows=seen if weight else 0, row_order_hash=order_hash,
        **r5_worker.forward_counts(seen, batch, bool(weight)),
        **r5_worker.training_diagnostics(values[0] / seen, values[1] / seen if weight else None,
                                         values[2] / seen, weight, values[3] / seen,
                                         values[4] / seen if weight else None, difference),
    )


def resources(device):
    return dict(
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
        cuda_reserved_bytes=torch.cuda.memory_reserved(device),
        rss_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def run(key, output, fd, session, gpu_uuid, stopped):
    before = time.perf_counter()
    p.require(not stopped(), "Stop requested before worker initialization")
    sources = p.verify_sources()
    config = p.config(key)
    dataset, arm, seed = key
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
    wd_row = p.wd_reference()["references"][p.r5.WD][str(seed)] if dataset == p.KUAI else None
    generator = p.order_generator(key)
    identity = dict(key=list(key), session=session, dataset=dataset, arm=arm, seed=seed, split="validation",
                    source_hash=p.digest(sources), data_hash=p.r7.DATA_HASH[dataset], config_hash=p.digest(config),
                    init_hash=init_hash, test_access_count=0, saved_weights=0)
    identity["trajectory_id"] = p.digest(identity)
    p.write_json(output / "run_manifest.json", dict(
        **identity, config=config, pid=os.getpid(), gpu_uuid=visible_uuid,
        torch=torch.__version__, cuda=torch.version.cuda, readouts=list(readouts) + [p.MH],
        parameter_count=p.PARAM_COUNTS[dataset], data_receipt=p.r7.DATA_PINS[dataset],
    ))

    best = selection.BestStates()
    order_hashes = []
    wd_parity = {}
    step = 0
    for epoch in p.EPOCHS:
        p.require(not stopped(), "Stop requested during Validation")
        begun = time.perf_counter()
        train = training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device, generator)
        step = train["optimizer_steps"]
        order_hashes.append(train["row_order_hash"])
        val_begun = time.perf_counter()
        values = models.evaluate(readouts, dataset, epoch, bundle.val_x, bundle.val_y,
                                 config["eval_batch_size"], device)
        hashes = best.update(epoch, values, readouts)
        evaluations = {name: dict(metric, model_hash=hashes[name]) for name, metric in values.items()}
        if wd_row is not None and epoch in (1, 3):
            reference = p.r5.fixed1_epoch_reference(wd_row, epoch)
            proof = epoch_parity(reference, init_hash, dict(train, train_supervised_loss=train["train_sup_loss"]),
                                 evaluations, wd_row["row_order_hashes"][epoch - 1])
            if not proof["passed"]:
                p.write_json(output / f"wd_parity_failed_e{epoch:02d}.json", proof)
            p.r5.verify_fixed1_parity(wd_row, proof,
                                      {name: dict(values_, init_hash=init_hash, row_order_hash=train["row_order_hash"])
                                       for name, values_ in evaluations.items()}, train, epoch)
            wd_parity[str(epoch)] = proof
        row = dict(epoch=epoch, train=train, evaluations=evaluations, resources=resources(device),
                   evaluation_kernel=models.eval_kernel(dataset, epoch),
                   validation_seconds=time.perf_counter() - val_begun, wall_seconds=time.perf_counter() - begun,
                   test_access_count=0)
        p.write_json(output / f"epoch_{epoch:03d}.json", row)
        print(json.dumps(dict(epoch=epoch, key=key, optimizer_steps=step, **row["resources"])), flush=True)

    p.require(not stopped() and step == config["expected_updates"] and p.digest(order_hashes) == p.expected_order(key),
              "Stop requested or the frozen full-trajectory order/update budget differs")
    endpoints = {name: entry.verify().endpoint for name, entry in best.entries.items()}
    parity = p.replay_parity(key, endpoints[p.FAST])
    receipt = dict(
        **identity, complete=True, epochs=len(order_hashes), row_order_digest=p.digest(order_hashes),
        selected=endpoints, wd_parity=wd_parity, incumbent_parity=parity, gpu_uuid=visible_uuid, pid=os.getpid(),
        optimizer_steps=step, wall_seconds=time.perf_counter() - before,
        manifest_sha256=p.sha_file(output / "run_manifest.json"),
        epoch_sha256={str(epoch): p.sha_file(output / f"epoch_{epoch:03d}.json") for epoch in p.EPOCHS},
    )
    p.write_json(output / "validation_frozen.json", receipt)
    # Do not retain the CUDA allocation while transferring selected CPU states.
    del readouts, model, shadows, optimizer
    torch.cuda.empty_cache()
    selection.deposit(fd, best.entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=p.DATASETS, required=True)
    parser.add_argument("--arm", choices=p.recipes(), required=True)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ram-fd", type=int, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    key = args.dataset, args.arm, args.seed
    p.require(Path(sys.executable).resolve() == p.PYTHON.resolve(), "Use the project Python interpreter")
    p.require(args.output.resolve() == args.output and args.output.parent == p.run_root(key)
              and args.output.is_dir(), "Worker output must be a registered attempt directory")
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
