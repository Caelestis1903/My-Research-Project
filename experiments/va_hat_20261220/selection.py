"""CPU RAM state selection, bounded pipe custody and the global freeze."""

from dataclasses import dataclass
import json
import math
import os
import stat
from multiprocessing.connection import Connection
from pathlib import Path

import torch

from . import provenance as p
from experiments.kuairand_diagnosis_20261205.train import state_digest

STATE_ROLES = {name: (name,) for name in p.READOUTS}
MAX_METADATA = 1 << 20


def state_copy(model):
    result = {name: tensor.detach().to(device="cpu", copy=True).contiguous()
              for name, tensor in model.state_dict().items()}
    validate_cpu_state(result)
    return result


def validate_cpu_state(state):
    p.require(bool(state) and all(
        tensor.device.type == "cpu" and tensor.dtype == torch.float32
        and tensor.is_contiguous() and not tensor.requires_grad for tensor in state.values()
    ), "Selected fixed1 state must contain detached contiguous FP32 CPU tensors")


def model_hash(components):
    return components[0] if len(components) == 1 else p.digest(list(components))


@dataclass
class Selection:
    endpoint: dict
    states: tuple

    def verify(self):
        p.require(len(self.states) == 1 and self.endpoint["readout"] in STATE_ROLES
                  and self.endpoint["component_roles"] == [self.endpoint["readout"]]
                  and type(self.endpoint["selected_epoch"]) is int
                  and self.endpoint["selected_epoch"] in p.EPOCHS, "Invalid selected endpoint roles/epoch")
        for state in self.states:
            validate_cpu_state(state)
        digests = tuple(state_digest(state) for state in self.states)
        p.require(digests == tuple(self.endpoint["component_hashes"])
                  and model_hash(digests) == self.endpoint["selected_model_hash"],
                  "Selected state digest disagrees with frozen Validation readout")
        return self


class BestStates:
    def __init__(self):
        self.entries = {}

    def update(self, epoch, values, evaluators):
        # Hash each resident state once, using its CPU staging tensor for a selected update.
        staged = {}
        copies = {}
        for role in p.READOUTS:
            model = evaluators[role]
            if id(model) not in copies:
                copies[id(model)] = state_copy(model)
            staged[role] = copies[id(model)]
        hashes = {role: state_digest(state) for role, state in staged.items()}
        for name, roles in STATE_ROLES.items():
            p.require(math.isfinite(values[name]["macro_auc"]), "Invalid Validation AUC")
            components = tuple(hashes[role] for role in roles)
            best = self.entries.get(name)
            if best is None or values[name]["macro_auc"] > best.endpoint["metrics"]["macro_auc"]:
                self.entries[name] = Selection(
                    dict(readout=name, selected_epoch=epoch, selected_model_hash=model_hash(components),
                         component_hashes=list(components), component_roles=list(roles), metrics=values[name]),
                    tuple(staged[role] for role in roles),
                )
        return {name: model_hash(tuple(hashes[role] for role in roles)) for name, roles in STATE_ROLES.items()}


def _send_json(channel, value):
    channel.send_bytes(json.dumps(value, allow_nan=False).encode())


def deposit(fd, selections):
    """Send JSON metadata and raw tensor buffers through an anonymous pipe."""
    p.require(stat.S_ISFIFO(os.fstat(fd).st_mode), "RAM custody requires a pipe descriptor")
    with Connection(fd, readable=False, writable=True) as channel:
        for name in p.READOUTS:
            selected = selections[name].verify()
            _send_json(channel, selected.endpoint)
            for state in selected.states:
                fields = [(key, list(tensor.shape)) for key, tensor in state.items()]
                _send_json(channel, fields)
                for tensor in state.values():
                    channel.send_bytes(memoryview(tensor.reshape(-1).numpy()).cast("B"))


def receive(fd, expected_scalars):
    """Bound each state before allocation and verify the digest on deposit."""
    selections = {}
    p.require(stat.S_ISFIFO(os.fstat(fd).st_mode), "RAM custody requires a pipe descriptor")
    with Connection(fd, readable=True, writable=False) as channel:
        for name in p.READOUTS:
            endpoint = json.loads(channel.recv_bytes(MAX_METADATA))
            roles = STATE_ROLES[name]
            p.require(endpoint["readout"] == name and tuple(endpoint["component_roles"]) == roles,
                      "Unexpected selected state pipe readout")
            states = []
            for _ in roles:
                fields = json.loads(channel.recv_bytes(MAX_METADATA))
                scalars = 0
                state = {}
                for key, shape in fields:
                    p.require(isinstance(key, str) and key not in state and isinstance(shape, list)
                              and all(type(dim) is int and dim > 0 for dim in shape),
                              "Invalid state field metadata")
                    size = math.prod(shape)
                    scalars += size
                    p.require(scalars <= expected_scalars, "State exceeds fixed1 RAM custody bound")
                    tensor = torch.empty(shape, dtype=torch.float32)
                    count = channel.recv_bytes_into(memoryview(tensor.reshape(-1).numpy()).cast("B"))
                    p.require(count == 4 * size, "Short tensor message from selected state pipe")
                    state[key] = tensor
                p.require(scalars == expected_scalars, "Incomplete selected state payload")
                states.append(state)
            selections[name] = Selection(endpoint, tuple(states)).verify()
    return selections


def verify_deposit(key, receipt, entries):
    config = p.config(key)
    p.require(receipt["complete"] is True and receipt["split"] == "validation"
              and receipt["epochs"] == len(p.EPOCHS) and tuple(receipt["key"]) == key
              and receipt["test_access_count"] == receipt["saved_weights"] == 0
              and receipt["optimizer_steps"] == config["expected_updates"]
              and receipt["init_hash"] == p.expected_init(key)
              and receipt["row_order_digest"] == p.expected_order(key)
              and receipt["config_hash"] == p.digest(config)
              and receipt["data_hash"] == p.load_inputs(config["dataset"]).data_hash
              and set(entries) == set(receipt["selected"]) == set(p.READOUTS)
              and all(entries[name].verify().endpoint == receipt["selected"][name] for name in p.READOUTS),
              f"Validation receipt or RAM readback differs: {p.key_id(key)}")
    p.require(p.historical_parity(key, receipt["selected"]) == receipt["incumbent_parity"],
              f"Historical Validation parity evidence differs: {p.key_id(key)}")
    return True


def verify_trajectory(key, path, receipt, entries, session, sources, panels=None):
    """Check every immutable epoch and reconstruct each earliest-best selection."""
    from . import build_tables, diagnostics, models

    verify_deposit(key, receipt, entries)
    config = p.config(key)
    if panels is None:
        panels = {}
    dataset = config["dataset"]
    if config["diagnostics"] and dataset not in panels:
        _, panels[dataset] = diagnostics.panel(dataset, p.load_inputs(dataset))
    p.require(path.parent == p.run_root(key) and path.resolve() == path
              and p.read_json(path / "validation_frozen.json") == receipt
              and receipt["session"] == session and receipt["source_hash"] == p.digest(sources)
              and receipt["manifest_sha256"] == p.sha_file(path / "run_manifest.json"),
              f"Trajectory identity differs: {key}")
    manifest = p.read_json(path / "run_manifest.json")
    p.require(p.digest(manifest["config"]) == receipt["config_hash"]
              and all(manifest[field] == receipt[field]
                      for field in ("key", "session", "source_hash", "data_hash", "config_hash",
                                    "init_hash", "pid", "gpu_uuid"))
              and manifest["test_access_count"] == manifest["saved_weights"] == 0,
              f"Manifest identity differs: {key}")
    epochs = receipt["epoch_sha256"]
    p.require(set(epochs) == {str(e) for e in p.EPOCHS}, "Incomplete epoch digests")
    winners, orders = {}, []
    for epoch in p.EPOCHS:
        filename = path / f"epoch_{epoch:03d}.json"
        p.require(p.sha_file(filename) == epochs[str(epoch)], f"Changed epoch record: {filename}")
        row = p.read_json(filename)
        train = row["train"]
        p.require(row["epoch"] == epoch and row["test_access_count"] == 0
                  and row["evaluation_kernel"] == models.eval_kernel(config["dataset"], epoch)
                  and train["optimizer_steps"] == epoch * config["steps_per_epoch"]
                  and train["exposure_rows"] == config["train_rows"]
                  and set(row["evaluations"]) == set(p.READOUTS),
                  f"Epoch completeness differs: {filename}")
        orders.append(train["row_order_hash"])
        if config["diagnostics"]:
            diag = row["diagnostics"]
            p.require(diag["probe_key"] == f"va_hat_20261220|{dataset}|{key[2]}|{epoch}|diagnostic_probe",
                      f"Diagnostic probe identity differs: {filename}")
            build_tables.validate_diagnostics(diag, panels, dataset)
        if epoch > 3 and config["mechanism"] != "A0":
            build_tables.validate_dose(train["dose"], config)
        if config["mechanism"] == "A8":
            p.require(row["evaluations"][p.FAST] == row["evaluations"][p.TEACHER],
                      f"A8 Validation alias differs: {filename}")
        for name, estimate in row["evaluations"].items():
            metrics = {field: value for field, value in estimate.items() if field != "model_hash"}
            build_tables.validate_metrics(metrics)
            if name not in winners or metrics["macro_auc"] > winners[name]["metrics"]["macro_auc"]:
                winners[name] = dict(readout=name, selected_epoch=epoch,
                                     selected_model_hash=estimate["model_hash"],
                                     component_hashes=[estimate["model_hash"]],
                                     component_roles=[name], metrics=metrics)
    p.require(p.digest(orders) == receipt["row_order_digest"] and winners == receipt["selected"],
              f"Selection is inconsistent with full Validation history: {key}")
    if config["mechanism"] == "A8":
        fast, teacher = winners[p.FAST], winners[p.TEACHER]
        p.require(all(fast[field] == teacher[field] for field in
                      ("selected_epoch", "selected_model_hash", "component_hashes", "metrics")),
                  f"A8 selected Fast/Teacher identity differs: {key}")
    return True


def validation_ranking(receipts):
    ranking, winners = {}, {}
    settings = ("BASE", "EPS_UP", "LAM_UP")
    for profile in ("KR_R5", "ML_A00"):
        ranking[profile], winners[profile] = {}, {}
        for arm in ("A1", "A2", "A4", "A5"):
            rows = []
            for setting in settings:
                variant = f"{arm}_{setting}"
                metrics = [receipts[profile, variant, seed]["selected"]["ema_fast"]["metrics"]
                           for seed in p.SEEDS]
                rows.append(dict(arm_variant=variant, n=len(p.SEEDS),
                                 macro_auc=math.fsum(m["macro_auc"] for m in metrics) / len(metrics),
                                 macro_logloss=math.fsum(m["macro_logloss"] for m in metrics) / len(metrics)))
            rows.sort(key=lambda row: (-row["macro_auc"], row["macro_logloss"],
                                       settings.index(row["arm_variant"].removeprefix(f"{arm}_"))))
            ranking[profile][arm], winners[profile][arm] = rows, rows[0]
    return ranking, winners


def exclusive_json(path, payload):
    """Publish a complete immutable receipt with no overwrite race."""
    from uuid import uuid4

    stage = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with stage.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, allow_nan=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def check_parity(key, receipt):
    """Preserve exact-reuse candidates and require independent disposition of mismatches."""
    parity = receipt["incumbent_parity"]
    if parity is None or parity["passed"] is True:
        return None
    decision = p.REPORT / "replay_dispositions" / key[0] / key[1] / f"s{key[2]}.json"
    p.require(decision.is_file(), f"Independent review of A5 replay discrepancy required: {key}")
    review = p.read_json(decision)
    p.require(review["key"] == list(key) and review["disposition"] == "new_trajectory"
              and review["parity_hash"] == p.digest(parity)
              and review["review_verdict"] == "PASS" and bool(review["hardware_or_library_evidence"]),
              f"Invalid independent replay disposition: {key}")
    return dict(path=str(decision), sha256=p.sha_file(decision), review=review)


def verify_clean_warmup(paths):
    """Check same-profile, same-seed clean warmup state identity across arms."""
    reference = {}
    for key in p.roster():
        roles = ("online", "ema_fast") if key[1] == "A8_BASE" else p.READOUTS
        for epoch in (1, 2, 3):
            row = p.read_json(paths[key] / f"epoch_{epoch:03d}.json")
            for role in roles:
                shared = key[0], key[2], epoch, role
                values = row["evaluations"][role]
                expected = reference.setdefault(shared, values)
                p.require(values == expected, f"Clean warmup state/metrics differ: {key}/{epoch}/{role}")


def freeze(sources, session, paths, receipts, states, stopped):
    p.require(not stopped(), "Stop requested before Validation freeze")
    roster = p.roster()
    p.require(set(receipts) == set(states) == set(paths) == set(roster) and len(roster) == 195,
              "Global freeze requires all 195 registered trajectories")
    trajectories = []
    panels = {}
    for key in roster:
        p.require(not stopped(), "Stop requested during Validation freeze")
        receipt = receipts[key]
        verify_trajectory(key, paths[key], receipt, states[key], session, sources, panels)
        disposition = check_parity(key, receipt)
        trajectories.append(dict(
            key=list(key), path=str(paths[key]), selected=receipt["selected"],
            receipt_sha256=p.sha_file(paths[key] / "validation_frozen.json"),
            incumbent_parity=receipt["incumbent_parity"], replay_disposition=disposition,
            config_hash=receipt["config_hash"], data_hash=receipt["data_hash"],
            init_hash=receipt["init_hash"], row_order_digest=receipt["row_order_digest"],
        ))
    verify_clean_warmup(paths)
    p.require(p.verify_sources() == sources, "Source identities changed before freeze")
    ranking, winners = validation_ranking(receipts)
    payload = dict(study="va_hat_20261220", session=session, split="validation",
                   authorization="g_start.md §9",
                   authorization_sha256=p.sha_file(p.HISTORICAL_ROOT / "g_start.md"),
                   trajectories=trajectories, sources=sources,
                   source_hash=p.digest(sources), design_sha256=p.sha_file(p.REPORT / "DESIGN.md"),
                   runtime=p.runtime_identity(), ranking=ranking, winners=winners,
                   roster=[list(key) for key in roster], endpoint_rule="selected",
                   actual_selected_ram_get_hash_verified=True, adaptive_changes_after_test=False,
                   test_access_count=0, saved_weights=0)
    payload["freeze_hash"] = p.digest(payload)
    p.require(not stopped(), "Stop requested before Validation freeze publication")
    exclusive_json(p.GLOBAL_FREEZE, payload)
    return payload


def verified_freeze(path, expected):
    payload = p.read_json(path)
    core = {key: value for key, value in payload.items() if key != "freeze_hash"}
    p.require(Path(path) == p.GLOBAL_FREEZE and payload["freeze_hash"] == p.digest(core)
              and payload == expected and payload["study"] == "va_hat_20261220"
              and payload["authorization"] == "g_start.md §9" and payload["split"] == "validation"
              and payload["endpoint_rule"] == "selected" and payload["test_access_count"] == 0
              and payload["adaptive_changes_after_test"] is False
              and payload["actual_selected_ram_get_hash_verified"] is True
              and tuple(tuple(item["key"]) for item in payload["trajectories"]) == p.roster(),
              "Global Validation freeze identity differs")
    return payload
