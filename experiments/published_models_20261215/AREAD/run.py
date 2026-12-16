"""Model-local AREAD entry into the frozen EXP068 runner."""

from contextlib import ExitStack, contextmanager
from functools import partial
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.published_models_20261215 import AREAD, runner
from experiments.published_models_20261215.AREAD.augmentation import resolve_train_items
from experiments.published_models_20261215.AREAD.model import AREAD as Predictor
from experiments.published_models_20261215.AREAD.training import elapsed, stage, train_epoch
from experiments.published_models_20261215.data import exp068

IDENTITY_KEY = "aread_train_item_identity"
HELPER_DIGESTS = {
    "MGOE/graph_keys.py": "87be5cec9f58c4c20bfb508323332cdaaeade202954fcaa6c1855ff10787c78b",
    "MGOE/_cache.py": "7a77ad73816ecd68168a0e7834d1434cb2e08f3c1442beb0bf93f5c6d92040ba",
}
TIMES = ("seconds", "accelerator_seconds")
COUNTS = ("natural_rows", "natural_labels", "counterfactual_rows", "counterfactual_labels",
          "optimizer_calls", "forwards")


def aggregate_stages(stages):
    grouped = {}
    for stage_record in stages:
        grouped.setdefault(stage_record["stage"], []).append(stage_record)
    return {
        name: {**{key: math.fsum(value[key] for value in group) for key in TIMES},
               **{key: sum(value[key] for value in group) for key in COUNTS}}
        for name, group in sorted(grouped.items())
    }


def native_cost(fits):
    stages = aggregate_stages([
        dict(stage=name, **record) for cost in fits for name, record in cost["native_stages"].items()
    ])
    return dict(native_stages=stages,
                natural_optimizer_calls=sum(cost["optimizer_calls"] for cost in fits),
                native_optimizer_calls=sum(cost["native_optimizer_calls"] for cost in fits),
                optimizer_calls_including_native=sum(cost["optimizer_calls_including_native"]
                                                     for cost in fits))


class Dispatch:
    """Hold Train-only identities and receipt state for one runner invocation."""

    def __init__(self):
        self.started = time.perf_counter()
        self.log = None
        self.seed = None
        self.items = None
        self.identity_stage = None
        self.identity_unallocated = True
        self.fit_costs = {}
        self.epoch_stage_totals = []
        self.epoch_resources = []
        self.fit_lr = None
        self.failed_fit_lr = None

    def source_receipt(self, original, name):
        receipt = original(name)
        if name != "AREAD":
            return receipt
        additional = {}
        for relative, expected in HELPER_DIGESTS.items():
            path = runner.HERE / relative
            actual = runner.sha(path)
            if actual != expected:
                raise RuntimeError(f"AREAD identity helper differs from the approved hash: {path}")
            additional[path.relative_to(runner.HERE.parents[1]).as_posix()] = actual
        files = dict(sorted({**receipt["files"], **additional}.items()))
        return dict(files=files, sha256=exp068.digest(files), additional_files=additional)

    def resolved_config(self, original, model, path):
        return original(model, path or AREAD.CONFIG_PATH)

    def identity_record(self, original, args, config, routing, population, sources, graph_receipt):
        tick = time.perf_counter()
        self.items = resolve_train_items(population, args.data, args.graph_source)
        self.identity_stage = stage("train_item_identity", elapsed(time.perf_counter() - tick),
                                    verified_train_rows=self.items.identity["rows"],
                                    scope="shared_attempt_preprocessing",
                                    identity=self.items.identity)
        config[IDENTITY_KEY] = self.items.identity
        return original(args, config, routing, population, sources, graph_receipt)

    def epoch(self, member, train, positions, config, device, epoch):
        if self.fit_lr is None or self.items is None or self.log is None:
            raise RuntimeError("AREAD native fit lacks the runner's Train identity or attempt context")
        shared = ()
        if self.identity_unallocated:
            self.identity_unallocated = False
            shared = (self.identity_stage,)
            self.journal("aread_stage", epoch=epoch, route=member.route, **self.identity_stage)
        return train_epoch(member, train, positions, config, device, epoch,
                           dataset=self.items.identity["dataset"], items=self.items,
                           shared_stages=shared, journal=self.journal)

    def fit(self, original, module, config, population, train, validation, seed, lr, device, cache_dir, log):
        self.fit_lr = lr
        self.epoch_stage_totals = []
        self.epoch_resources = []
        try:
            selected, members, summary = original(module, config, population, train, validation,
                                                  seed, lr, device, cache_dir, log)
            for member in members:
                del member.model.native
            return selected, members, summary
        except (Exception, KeyboardInterrupt):
            self.failed_fit_lr = lr
            raise
        finally:
            self.fit_lr = None

    def journal(self, event, **record):
        lr = self.fit_lr if self.fit_lr is not None else self.failed_fit_lr
        with self.log.open("a") as handle:
            handle.write(json.dumps(dict(event=event, seed=self.seed, lr=lr, **record),
                                    allow_nan=False) + "\n")

    def emit(self, original, log, record):
        event = record["event"]
        if event == "start":
            self.log = log
            self.seed = record["seed"]
        elif event == "data":
            preprocessing = record["preprocessing"]
            preprocessing[IDENTITY_KEY] = self.items.identity
            preprocessing["train_item_identity_seconds"] = self.identity_stage["seconds"]
            preprocessing["wall_seconds_including_train_item_identity"] = preprocessing["total_seconds"]
            preprocessing["total_seconds"] -= self.identity_stage["seconds"]
        elif event == "validation":
            for route in record["training"]:
                self.epoch_stage_totals.extend(
                    {key: stage_record[key] for key in ("stage", *TIMES, *COUNTS)}
                    for stage_record in route["native_stages"])
                self.epoch_resources.append(route["resource_sample"])
        elif event == "fit_complete":
            cost = record["cost"]
            stages = aggregate_stages(self.epoch_stage_totals)
            calls = sum(value["optimizer_calls"] for value in stages.values())
            shared_seconds = stages.get("train_item_identity", {}).get("seconds", 0)
            cost.update(native_stages=stages, native_optimizer_calls=calls,
                        optimizer_calls_including_native=cost["optimizer_calls"] + calls,
                        measured_fit_wall_seconds=cost["seconds"],
                        best_last_validation_macro_auc_gap=(record["validation"]["macro_auc"]
                                                            - record["last_validation"]["macro_auc"]))
            # This stage occurred before the frozen runner's fit timer.
            cost["seconds"] += shared_seconds
            if any("device_resident_bytes" in sample for sample in self.epoch_resources):
                cost["sampled_peak_device_resident_bytes"] = max(
                    sample["device_resident_bytes"] for sample in self.epoch_resources)
            self.fit_costs[record["lr"]] = cost
        original(log, record)

    def write_json(self, original, path, record):
        if record.get("event") == "complete":
            lr = record["fit"]["lr"]
            record["native_cost"] = dict(
                promoted_fit=native_cost([self.fit_costs[lr]]),
                extra_search=native_cost([cost for rate, cost in self.fit_costs.items() if rate != lr]),
                all_fits=native_cost(list(self.fit_costs.values())),
            )
        original(path, record)


def snapshot(original, member):
    result = original(member)
    if isinstance(member.model, Predictor):
        native = getattr(member.model, "native", None)
        if native is not None:
            result["aread_native"] = native.snapshot()
        elif hasattr(member.model, "_pending_native"):
            result["aread_native"] = exp068.cpu_copy(member.model._pending_native)
    return result


def restore(original, member, state):
    original(member, state)
    if isinstance(member.model, Predictor):
        native_state = state.get("aread_native")
        member.model.__dict__.pop("_pending_native", None)
        if native_state is None:
            member.model.__dict__.pop("native", None)
        elif hasattr(member.model, "native"):
            device = next(member.model.parameters()).device
            member.model.native.restore(native_state, device)
        else:
            member.model._pending_native = exp068.cpu_copy(native_state)


@contextmanager
def installed(session):
    """Install hooks only while the local CLI owns the shared runner."""
    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "MODELS", ("AREAD",)))
        for name in ("source_receipt", "resolved_config", "identity_record", "fit", "emit", "write_json"):
            original = getattr(runner, name)
            stack.enter_context(patch.object(runner, name, partial(getattr(session, name), original)))
        stack.enter_context(patch.object(runner, "train_epoch", session.epoch))
        for name, hook in (("snapshot", snapshot), ("restore", restore)):
            original = getattr(runner.Member, name)
            stack.enter_context(patch.object(runner.Member, name, partial_method(hook, original)))
        yield


def partial_method(hook, original):
    def method(member, *args):
        return hook(original, member, *args)
    return method


def main(argv=None):
    session = Dispatch()
    args = sys.argv[1:] if argv is None else list(argv)
    with installed(session):
        try:
            return runner.main([*args, "--model", "AREAD"], default_model="AREAD")
        except (Exception, KeyboardInterrupt) as error:
            if session.log is not None:
                session.journal("aread_attempt_interrupted", error_type=type(error).__name__,
                                message=str(error), wall_seconds=time.perf_counter() - session.started)
            raise


if __name__ == "__main__":
    main()
