"""Validation-only preflight and synthetic checks for R10 Test gating and RAM custody."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

from . import dispatch, models, provenance as p, selection, test_evaluation


def check_registration():
    roster = p.roster()
    p.require(len(set(roster)) == 35 and sum(key[0] == p.KUAI for key in roster) == 10
              and set(p.memory_class(key) for key in roster) == {
                  (p.KUAI, "ordinary"), (p.ML, "ordinary"), (p.ML, "a00")
              }, "Incorrect roster or memory classes")
    for key in roster:
        config = p.config(key)
        schedule = [models.consistency_weight(config, epoch) for epoch in (1, 2, 3, 4, 9, 50)]
        wanted = [0., 0., 0., config["lambda_max"] / 6, config["lambda_max"], config["lambda_max"]]
        p.require(all(abs(a - b) < 1e-15 for a, b in zip(schedule, wanted, strict=True))
                  and config["rho_slow"] == 0.5 ** (1 / (3 * config["steps_per_epoch"]))
                  and (p.TRAIN_ROWS[key[0]] - 1) % config["batch_size"] + 1 == config["tail_rows"],
                  f"Bad schedule, slow half-life or training tail: {key}")
    config = p.config((p.ML, p.A00, 2022))
    p.require(config["rho_fast"] == 0.9828205985452511 and config["rho_teacher"] == 0.9913731318
              and config["dropout"] == 0. and config["batch_size"] == 40960
              and config["lr"] == .01 and config["steps_per_epoch"] == 20, "Bad A00 profile")


def synthetic_batch(bundle):
    x = torch.zeros((12, len(bundle.features.columns)), dtype=torch.float32)
    for i, name in enumerate(bundle.features.columns[:-1]):
        if name in bundle.features.dense_columns:
            x[:, i] = torch.linspace(-.8, .8, len(x))
        else:
            x[:, i] = torch.arange(len(x)) % min(5, bundle.features.vocab_sizes[name])
    x[:, -1] = torch.arange(len(x)) // 4
    y = torch.tensor([[0., 1.], [1., 0.], [0., 0.], [1., 1.]] * 3)
    return x, y


def check_kernels(dataset, bundle, device):
    key = (dataset, p.INCUMBENTS[dataset], p.SEEDS[0])
    config = p.config(key)
    model = models.initialize(bundle, config, device)
    shadow = models.Shadows(model, config)
    x, y = (value.to(device) for value in synthetic_batch(bundle))
    mask = models.r7.membership(x[:, -1])
    model.eval()
    with torch.inference_mode():
        native, logits = models._native_with_logits(model, x, mask)
        routed = models.forward_clean_logits(model, dataset, x, mask)
        if dataset == p.KUAI:
            p.require(torch.equal(logits, routed) and torch.equal(native, routed.sigmoid()),
                      f"KuaiRand native and routed forward differ on a synthetic batch ({device})")
        result = models.evaluate(shadow.readouts(model), dataset, 1, x.cpu().numpy(), y.cpu().numpy(), 5, device)
        direct = models.evaluate({p.FAST: shadow.fast.model, p.SLOW: shadow.slow.model}, dataset, 1,
                                 x.cpu().numpy(), y.cpu().numpy(), 5, device, readouts=(p.MH,))
        p.require(result[p.MH] == direct[p.MH], "Multi-horizon inference depends on additional readout forwards")
    model.train()
    rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    result = models.loss_terms(model, shadow.teacher.model, config, x, y, mask, 4, 8)
    after = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    p.require(model.training and not shadow.teacher.model.training and torch.isfinite(result.total)
              and result.vat is not None and not torch.equal(rng, after), "Active training forward is invalid")
    result.total.backward()
    p.require(all(tensor.grad is None for historical in (shadow.fast, shadow.teacher, shadow.slow)
                  for tensor in historical.model.parameters())
              and all(torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None),
              "Historical states have gradients or the student gradient is nonfinite")
    # The R7 incumbent training kernel must match its source through all active terms.
    if dataset == p.ML:
        torch.set_rng_state(rng) if device.type == "cpu" else torch.cuda.set_rng_state(rng, device)
        reference = models.r7.objective(model, shadow.teacher.model, x, y, mask, 1 / 6,
                                        dataset=dataset, arm=p.r7.INCUMBENT, seed=key[2], epoch=4, step=8)
        p.require(all(torch.equal(a.detach(), b.detach()) for a, b in (
            (reference.supervised, result.supervised), (reference.vat, result.vat), (reference.loss, result.total)
        )), "R10 MovieLens incumbent objective differs from R7")
    return True


def check_orders_and_init():
    order_count = 0
    init_count = 0
    for dataset in p.DATASETS:
        bundle = p.load_inputs(dataset)
        profiles = (p.INCUMBENTS[dataset], p.A00) if dataset == p.ML else (p.INCUMBENTS[dataset],)
        for arm in profiles:
            for seed in p.SEEDS:
                key = dataset, arm, seed
                config = p.config(key)
                model = models.initialize(bundle, config, torch.device("cpu"))
                p.require(models.baseline.state_digest(model.state_dict()) == p.expected_init(key),
                          f"Frozen initialization mismatch: {p.key_id(key)}")
                init_count += 1
                generator = p.order_generator(key)
                digests = [p.r7.ordered_row_hash(dataset, p.epoch_order(key, epoch, bundle, generator), bundle)
                           for epoch in p.EPOCHS]
                p.require(p.digest(digests) == p.expected_order(key), f"Fixed row order mismatch: {p.key_id(key)}")
                order_count += len(digests)
    return order_count, init_count


def check_ram():
    model = torch.nn.Linear(3, 2)
    estimators = {name: model for name in p.SINGLE_READOUTS}
    # Make the co-epoch Fast/Slow states disagree so order and timing can be checked.
    estimators[p.FAST] = torch.nn.Linear(3, 2)
    estimators[p.SLOW] = torch.nn.Linear(3, 2)
    states = selection.BestStates()
    metrics = dict.fromkeys(p.READOUTS, {"macro_auc": 0.6})
    states.update(1, metrics, estimators)
    with torch.no_grad():
        estimators[p.FAST].weight.add_(1)
        estimators[p.SLOW].weight.add_(2)
    states.update(2, metrics | {p.FAST: {"macro_auc": .7}}, estimators)
    p.require(states.entries[p.MH].endpoint["selected_epoch"] == 1
              and states.entries[p.FAST].endpoint["selected_epoch"] == 2
              and states.entries[p.MH].endpoint["component_hashes"][0] !=
              states.entries[p.FAST].endpoint["component_hashes"][0],
              "Strict earliest peak or co-epoch Fast/Slow selection failed")
    read_fd, write_fd = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as executor:
        receiver = executor.submit(selection.receive, read_fd, 8)
        selection.deposit(write_fd, states.entries)
        deposited = receiver.result(timeout=5)
    p.require(all(entry.verify().endpoint == states.entries[name].endpoint for name, entry in deposited.items()),
              "Synthetic selected state deposit/readback failed")
    with torch.no_grad():
        deposited[p.MH].states[1]["weight"][0, 0].add_(1)
    try:
        deposited[p.MH].verify()
    except ValueError:
        return
    raise AssertionError("Corrupt synthetic RAM readback was accepted")


def check_test_denial():
    # Keep the frozen source module unopened. Any accidental path into the loader fails here.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.object(p, "REPORT", root), patch.object(p, "GLOBAL_FREEZE", root / "VALIDATION_SELECTION_FROZEN.json"):
            for operation in (
                lambda: test_evaluation.authorize(p.GLOBAL_FREEZE, {}, {}, {}, {}, lambda: None),
                lambda: test_evaluation.load_verified_cache(p.KUAI, None, {}, lambda: None),
                lambda: test_evaluation.load_verified_cache(p.ML, None, {}, lambda: "synthetic stop"),
            ):
                try:
                    operation()
                except (PermissionError, ValueError):
                    continue
                raise AssertionError("Test gate accepted a missing freeze, custody and authorization")
        p.require(not any(root.iterdir()), "Synthetic Test-gate denial produced an unexpected artifact")


def check_admission():
    key = (p.ML, p.INCUMBENTS[p.ML], 2022)
    card = dict(used_mib=8000, total_mib=10000, power_w=84., limit_w=100., index=0, pids={})
    p.require(dispatch.choose({"A": card}, .89, [], {}, [key], set()) == (key, "A", 0),
              "Eligible isolated E4 calibration denied")
    p.require(dispatch.choose({"A": card | {"power_w": 85.}}, .89, [], {}, [key], set()) is None
              and dispatch.choose({"A": card | {"used_mib": 8500}}, .89, [], {}, [key], set()) is None
              and dispatch.choose({"A": card}, .90, [], {}, [key], set()) is None,
              "Admission accepted a GPU or host at its threshold")


def check_hard_cap_release():
    key = (p.ML, p.INCUMBENTS[p.ML], 2022)

    def lease(pid):
        process = Mock(pid=pid)
        process.poll.return_value = None
        return dispatch.Lease(key, "A", Path("synthetic"), process, Mock(), False, 0)

    first, second = lease(100), lease(101)
    card = {"A": {"pids": {100: 5000, 101: 4000}}}
    with patch.object(dispatch, "event") as recorded:
        dispatch.enforce_hard_caps(card, .70, [first, second], "synthetic")
    first.process.kill.assert_not_called()
    second.process.kill.assert_called_once_with()
    second.process.terminate.assert_not_called()
    p.require(second.release_reason == "session_gpu_over_budget"
              and recorded.call_args.kwargs["card_session_resident_mib"] == 9000
              and recorded.call_args.kwargs["signal"] == "SIGKILL", "GPU hard release lacks budget evidence")

    worker = lease(102)
    card = {"A": {"pids": {102: 800}}}
    with patch.object(dispatch, "event") as recorded:
        dispatch.enforce_hard_caps(card, .90, [worker], "synthetic")
    worker.process.kill.assert_called_once_with()
    worker.process.terminate.assert_not_called()
    p.require(worker.release_reason == "host_ram_over_budget" and recorded.call_args.kwargs["host_ram_used"] == .90,
              "Host hard release lacks budget evidence")

    worker = lease(103)
    card = {"A": {"pids": {103: 8193}}}
    with patch.object(dispatch, "event"):
        try:
            dispatch.enforce_hard_caps(card, .70, [worker], "synthetic")
        except ValueError:
            worker.process.kill.assert_called_once_with()
        else:
            raise AssertionError("An isolated worker that cannot fit the session budget did not stop the run")


def main():
    p.assert_no_weights()
    sources = p.preflight_inputs()
    check_registration()
    check_admission()
    check_hard_cap_release()
    check_test_denial()
    check_ram()
    order_count, init_count = check_orders_and_init()
    for dataset in p.DATASETS:
        check_kernels(dataset, p.load_inputs(dataset), torch.device("cpu"))
    print(json.dumps(dict(
        status="PASS", check="check_training", registered_trajectories=len(p.roster()),
        synthetic_ram_custody=True, synthetic_test_denial=True, synthetic_cpu_kernels=True,
        synthetic_immediate_budget_release=True,
        order_hashes_verified=order_count, initializations_verified=init_count,
        warmup_reference_proofs_available=20, source_hash=p.digest(sources), test_access_count=0,
        saved_weights=0,
    )))


if __name__ == "__main__":
    main()
