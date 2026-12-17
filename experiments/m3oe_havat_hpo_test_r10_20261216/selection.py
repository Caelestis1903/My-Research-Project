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

STATE_ROLES = {name: (name,) for name in p.SINGLE_READOUTS} | {p.MH: (p.FAST, p.SLOW)}
PIECES = 6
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
        staged = {role: state_copy(model) for role, model in evaluators.items()}
        hashes = {role: state_digest(state) for role, state in staged.items()}
        for name, roles in STATE_ROLES.items():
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


def validation_ranking(receipts):
    """Rank fixed arm/readout pairs with all five seeds before any Test invocation."""
    out = {}
    for dataset in p.DATASETS:
        rows = []
        for arm, recipe in p.recipes().items():
            if recipe["dataset"] != dataset:
                continue
            for name in p.READOUTS:
                selected = [receipts[(dataset, arm, seed)]["selected"][name] for seed in p.SEEDS]
                means = {
                    key: math.fsum(row["metrics"][key] for row in selected) / len(p.SEEDS)
                    for key in ("macro_auc", "macro_logloss")
                }
                rows.append(dict(arm=arm, readout=name, n=len(p.SEEDS), **means))
        out[dataset] = sorted(rows, key=lambda row: (-row["macro_auc"], row["macro_logloss"], row["arm"], row["readout"]))
    return out


def freeze(sources, session, paths, receipts, states):
    roster = set(p.roster())
    p.require(set(receipts) == set(states) == set(paths) == roster, "Global freeze requires all 35 registered trajectories")
    p.require(all(verify_deposit(key, receipts[key], states[key]) for key in p.roster()),
              "Cannot freeze incomplete or unauthenticated Validation selections")
    ranked = validation_ranking(receipts)
    trajectories = [
        dict(key=list(key), path=str(paths[key]), receipt_sha256=p.sha_file(paths[key] / "validation_frozen.json"),
             selected=receipts[key]["selected"])
        for key in p.roster()
    ]
    payload = dict(study=p.VERSION, session=session, approval=list(p.APPROVALS),
                   split="validation", trajectories=trajectories, sources=sources, source_hash=p.digest(sources),
                   ranking=ranked, winners={dataset: rows[0] for dataset, rows in ranked.items()},
                   best_tuned={dataset: next(row for row in rows if row["arm"] != p.INCUMBENTS[dataset])
                               for dataset, rows in ranked.items()}, test_access_count=0,
                   endpoint_rule="selected", adaptive_changes_after_test=False,
                   actual_selected_ram_get_hash_verified=True, saved_weights=0)
    p.require(not p.GLOBAL_FREEZE.exists(), f"Refusing to replace existing global freeze: {p.GLOBAL_FREEZE}")
    payload["freeze_hash"] = p.digest(payload)
    p.write_json(p.GLOBAL_FREEZE, payload)
    return payload


def verify_deposit(key, receipt, entries):
    p.require(receipt["complete"] is True and receipt["split"] == "validation" and receipt["epochs"] == 50
              and tuple(receipt["key"]) == key and receipt["test_access_count"] == 0 and receipt["saved_weights"] == 0
              and receipt["init_hash"] == p.expected_init(key) and receipt["row_order_digest"] == p.expected_order(key)
              and tuple(entries) == p.READOUTS and set(receipt["selected"]) == set(p.READOUTS)
              and all(entries[name].verify().endpoint == receipt["selected"][name] for name in p.READOUTS),
              f"Frozen receipt or RAM readback differs: {p.key_id(key)}")
    expected_parity = p.replay_parity(key, receipt["selected"][p.FAST])
    p.require(expected_parity == receipt["incumbent_parity"], f"Historical Validation proof differs: {p.key_id(key)}")
    expected_warmup = {"1", "3"} if key[0] == p.KUAI else set()
    p.require(set(receipt["wd_parity"]) == expected_warmup
              and all(proof["passed"] is True for proof in receipt["wd_parity"].values()),
              f"Warmup parity proof differs: {p.key_id(key)}")
    return True


def verified_freeze(path: Path, expected):
    payload = p.read_json(path)
    freeze_hash = payload.pop("freeze_hash")
    p.require(freeze_hash == p.digest(payload), "Global freeze digest differs")
    payload["freeze_hash"] = freeze_hash
    p.require(payload == expected and payload["study"] == p.VERSION and payload["test_access_count"] == 0
              and tuple(payload["approval"]) == p.APPROVALS and payload["endpoint_rule"] == "selected"
              and payload["adaptive_changes_after_test"] is False and payload["actual_selected_ram_get_hash_verified"]
              and tuple(tuple(item["key"]) for item in payload["trajectories"]) == p.roster(),
              "Global Validation freeze or R10 authorization differs")
    return payload
