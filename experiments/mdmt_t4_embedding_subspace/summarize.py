"""Validation-only roster, deterministic selection and preregistered paired tables.

Read the immutable scalar receipts. This module does not load model states or
dataset arrays. Incomplete and invalid attempts are retained in the roster but
cannot contribute to the formal summaries or conditional budget decisions.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT.parents[1]
TRACK = STUDY / "tracks/track4"
REFERENCE = STUDY / "control/reference_manifest.json"
HISTORICAL = ROOT / "research_report/26-12-20/tables"
PROFILES = ("ML_A00", "KR_R5")
SEEDS = (2022, 2023, 2024, 2025, 2026)
EPOCHS = tuple(range(1, 51))
FAST = "ema_fast"
CELLS = tuple(f"d{d}t{t}" for d, t in product(range(3), range(2)))
SCOPES = ("macro", *CELLS, *(f"domain{d}_macro" for d in range(3)),
          "task0_macro", "task1_macro", "task0_pooled", "task1_pooled")
METRICS = tuple(f"{scope}_{metric}" for scope in SCOPES for metric in ("auc", "logloss")) + (
    "sample_weighted_cell_auc", "sample_weighted_cell_logloss", "pooled_task_mean_auc",
    "pooled_logloss", "worst_cell_auc", "worst_cell_logloss",
)
COUNTS = tuple(f"{cell}_{name}" for cell in CELLS for name in ("n", "negative", "positives"))
A2 = {"ML_A00": "A2_LAM_UP", "KR_R5": "A2_BASE"}
A5 = {"ML_A00": "A5_LAM_UP", "KR_R5": "A5_BASE"}
EXTERNAL = {"ML_A00": "M3OE_FIXED1_ADAPTED", "KR_R5": "HYPERGATE"}
EXTERNAL_MANIFEST = {"ML_A00": "M3oE_fixed1_online_EXP068", "KR_R5": "HyperGate_online_EXP068"}
DATASET = {"ML_A00": "movielens", "KR_R5": "kuairand"}
PRIMARY_SCREEN = ("G_PAR", "G_ORTH", "P_PAR", "P_ORTH")
BACKUP_SCREEN = ("B_PAR", "B_ORTH")
ARMS = tuple(f"{family}_{orientation}" for family in ("P", "G", "R", "B", "BG", "BR")
             for orientation in ("PAR", "ORTH"))
ARMS += tuple(f"L_{family}_{orientation}" for family in ("P", "G", "B", "BG")
              for orientation in ("PAR", "ORTH"))
T5 = 2.7764451052
REFERENCE_SHA = "43adc957699506716b9102678efc1360d804cfd537c3868a0e5978d868455e64"
HISTORICAL_SHA = {
    "validation_selected.csv": "47b1ab1e67e48bd478e9e41b3ad557eea1f0cffda572070be9822c58b94876e7",
    "validation_epochs.csv": "85022e1ceddedf4d47f7791b2792e73395a9e3647d69da5abbe06b7b7e77541b",
    "domain_attributes.csv": "affe6ae1398d5703eb30e8207323175fa35a11a7c9c6cccbb6b5260518e0d12b",
    "trajectory_costs.csv": "d8b904067f1c6e80f7ec008c00c2ea74a8b4695ce05e69a26df5ae9f9b1743ef",
}
FREEZE_SHA = "e76e7e160a6cd309c335a8b5b89619373713ed8ff68d952fae52862131013d83"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def mean(values):
    return math.fsum(values) / len(values) if values else None


def equal_number(a, b):
    # The reference manifest can round the last serialized decimal place.
    return math.isclose(a, b, rel_tol=0.0, abs_tol=2e-15)


def raw_metrics(row):
    result = {field: float(row[field]) for field in METRICS if row.get(field) not in ("", None)}
    result.update({field: int(row[field]) for field in COUNTS if row.get(field) not in ("", None)})
    result["worst_cell_logloss"] = max(result[f"{cell}_logloss"] for cell in CELLS)
    return result


def check_metrics(metrics, profile, support, require_all=True):
    required = (*CELLS, "macro")
    for field in (f"{scope}_{metric}" for scope in required for metric in ("auc", "logloss")):
        value = metrics[field]
        require(math.isfinite(value) and value >= 0 and (not field.endswith("auc") or value <= 1),
                f"Invalid {field} for {profile}")
    if require_all:
        require(set(METRICS) <= set(metrics), f"Incomplete metric vector for {profile}")
    require(all(math.isfinite(value) for value in metrics.values()), "Nonfinite metric")
    for d in range(3):
        expected = support[d]
        for t in range(2):
            cell = f"d{d}t{t}"
            n, pos, neg = (metrics[f"{cell}_{field}"] for field in ("n", "positives", "negative"))
            require((n, pos, neg) == (expected["n"], expected["positives"][t],
                                       expected["n"] - expected["positives"][t]),
                    f"Validation population differs at {profile}/{cell}")
    for metric in ("auc", "logloss"):
        require(equal_number(metrics[f"macro_{metric}"],
                             mean([metrics[f"{cell}_{metric}"] for cell in CELLS])),
                f"Macro {metric} differs from six-cell mean for {profile}")


def base_identity(profile, arm, seed, **fields):
    return dict(profile=profile, dataset=DATASET[profile], arm_variant=arm, seed=seed,
                split="validation", **fields)


def historical_identity(row, order_digest):
    fields = ("source_digest", "source_hash", "data_hash", "init_hash", "config_hash",
              "trajectory_id", "freeze_hash", "attempt", "validation_receipt_sha256")
    return base_identity(row["profile"], row["arm_variant"], int(row["seed"]),
                         **{f: row[f] for f in fields}, row_order_digest=order_digest,
                         readout=FAST, evidence="historical_reuse", phase="reference",
                         verified=True)


def reference_arms(profile):
    return tuple(dict.fromkeys(("A0_BASE", A2[profile], A5[profile], "A5_BASE")))


def load_references():
    """Check exactly the designated historical Validation sources and identities."""
    require(sha_file(REFERENCE) == REFERENCE_SHA, "Locked reference manifest changed")
    reference = read_json(REFERENCE)
    require(reference["main_sha"] == "804739550a309f84c825854ece26a265cfe4e613"
            and tuple(reference["seeds"]) == SEEDS, "Reference manifest identity differs")
    for name, expected in HISTORICAL_SHA.items():
        require(sha_file(HISTORICAL / name) == expected, f"Changed Validation source: {name}")
    preflight = read_json(TRACK / "output/preflight_stage1.json")
    require(preflight["status"] == "PASS" and preflight["git_head"] == reference["main_sha"],
            "Historical preflight identity differs")
    expected_orders = preflight["exp094_validation"]["recomputed_cpu_initialization_and_50_epoch_order"]
    support = {p: preflight["load_inputs"]["datasets"][DATASET[p]]["validation_by_domain"]
               for p in PROFILES}
    keys = {(p, arm, s) for p in PROFILES for arm in reference_arms(p) for s in SEEDS}

    def eligible(row):
        return row["split"] == "validation" and row["readout"] == FAST and (
            row["profile"], row["arm_variant"], int(row["seed"])) in keys

    epochs = defaultdict(dict)
    selected = {}
    with (HISTORICAL / "validation_epochs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not eligible(row):
                continue
            key = row["profile"], row["arm_variant"], int(row["seed"])
            epoch = int(row["epoch"])
            require(epoch not in epochs[key], f"Duplicate historical epoch: {key}/{epoch}")
            epochs[key][epoch] = row
    with (HISTORICAL / "validation_selected.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not eligible(row):
                continue
            key = row["profile"], row["arm_variant"], int(row["seed"])
            require(key not in selected, f"Duplicate historical selection: {key}")
            selected[key] = row
    require(set(epochs) == set(selected) == keys, "A designated historical reference is missing")

    raw_epochs, endpoints = {}, {}
    for key in sorted(keys):
        profile, arm, seed = key
        rows, row = epochs[key], selected[key]
        require(set(rows) == set(EPOCHS), f"Missing historical epoch: {key}")
        order_digest = digest([rows[e]["row_order_hash"] for e in EPOCHS])
        expected = expected_orders[profile]["cpu_init_and_order"][str(seed)]
        identity = historical_identity(row, order_digest)
        require(order_digest == expected["row_order_digest"] and row["init_hash"] == expected["init_hash"]
                and row["freeze_hash"] == FREEZE_SHA and row["data_hash"]
                == reference["read_only_data"]["data_hash"][DATASET[profile]]
                and row["test_access_count"] == "0", f"Historical identity differs: {key}")
        if arm == A2[profile]:
            require(row["config_hash"] == expected["config_hash"], f"Historical A2 config differs: {key}")
        parsed = {}
        for e in EPOCHS:
            current = rows[e]
            require(all(current[f] == row[f] for f in ("config_hash", "init_hash", "trajectory_id",
                                                         "source_hash", "data_hash", "freeze_hash",
                                                         "validation_receipt_sha256"))
                    and current["test_access_count"] == "0", f"Historical epoch identity differs: {key}/{e}")
            metrics = raw_metrics(current)
            check_metrics(metrics, profile, support[profile])
            # The locked historical schema's training, operation and timing
            # fields start at train_seconds and extend through wall_seconds.
            fields = {f: current[f] for f in list(current)[list(current).index("train_seconds"):]}
            fields.update({f: current[f] for f in ("epoch_sha256", "evaluation_kernel")})
            parsed[e] = dict(**identity, epoch=e, state_hash=current["model_hash"], **fields, **metrics)
        winner = earliest_peak(parsed)
        metrics = raw_metrics(row)
        manifest = reference["reusable_exp094_baselines"][profile][arm]
        frozen_e = int(row["selected_epoch"])
        require(winner["epoch"] == frozen_e == int(row["epoch"])
                == manifest["validation_per_seed_epoch"][str(seed)]
                and winner["state_hash"] == row["model_hash"] == row["selected_model_hash"]
                == manifest["validation_per_seed_model_hash"][str(seed)]
                and all(metrics[f] == winner[f] for f in (*METRICS, *COUNTS))
                and equal_number(metrics["macro_auc"], manifest["validation_per_seed_auc"][str(seed)])
                and equal_number(metrics["macro_logloss"], manifest["validation_per_seed_logloss"][str(seed)]),
                f"Historical selected state differs: {key}")
        raw_epochs[key] = parsed
        endpoints[key] = dict(**winner, selected_epoch=frozen_e, selected_model_hash=winner["state_hash"])
    for profile in PROFILES:
        for arm in reference_arms(profile):
            manifest = reference["reusable_exp094_baselines"][profile][arm]
            group = [endpoints[profile, arm, s] for s in SEEDS]
            for metric in ("auc", "logloss"):
                require(equal_number(mean([r[f"macro_{metric}"] for r in group]),
                                     manifest[f"validation_fast_macro_{metric}_mean"]),
                        f"Historical group {metric} differs: {profile}/{arm}")
            for cell in CELLS:
                require(equal_number(mean([r[f"{cell}_auc"] for r in group]), manifest["val_cells_auc"][cell]),
                        f"Historical group cell differs: {profile}/{arm}/{cell}")

    external = load_external(reference, support)
    costs = load_historical_costs(keys)
    populations = []
    for p in PROFILES:
        info = preflight["load_inputs"]["datasets"][DATASET[p]]
        for split, field in (("train", "train_by_domain"), ("validation", "validation_by_domain")):
            for d, domain in enumerate(info[field]):
                total = sum(x["n"] for x in info[field])
                for t, positive in enumerate(domain["positives"]):
                    populations.append(dict(profile=p, dataset=DATASET[p], split=split, d=d, t=t,
                                            n=domain["n"], positives=positive,
                                            negatives=domain["n"] - positive,
                                            prevalence=positive/domain["n"], traffic=domain["n"]/total,
                                            difficulty_split="validation", a0_fast_auc=mean([endpoints[p, "A0_BASE", s][f"d{d}t{t}_auc"]
                                                              for s in SEEDS]),
                                            a0_fast_logloss=mean([endpoints[p, "A0_BASE", s][f"d{d}t{t}_logloss"]
                                                                  for s in SEEDS])))
    return reference, expected_orders, support, endpoints, raw_epochs, external, costs, populations


def load_external(reference, support):
    groups = defaultdict(dict)
    with (HISTORICAL / "domain_attributes.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "validation":
                continue
            profile = next((p for p in PROFILES if DATASET[p] == row["dataset"]), None)
            if (profile is None or row["readout"] != "online" or row["reference"] != EXTERNAL[profile]
                    or row["reference_protocol"] != "FULLTRAIN_NATURAL80_10_10/AUC_SELECTED_V1"):
                continue
            seed, d, t = int(row["seed"]), int(row["d"]), int(row["t"])
            require(seed in SEEDS and d in range(3) and t in range(2), "External reference key differs")
            group = groups[profile, EXTERNAL[profile], seed]
            cell = f"d{d}t{t}"
            require(cell not in group, "Duplicate external reference cell")
            group[cell] = row
    result = {}
    for profile in PROFILES:
        for seed in SEEDS:
            key = profile, EXTERNAL[profile], seed
            group = groups[key]
            require(set(group) == set(CELLS), f"Missing external Validation cells: {key}")
            metrics = {}
            for cell, row in group.items():
                for field in ("auc", "logloss"):
                    metrics[f"{cell}_{field}"] = float(row[field])
                for field, col in (("n", "n"), ("positives", "positives"), ("negative", "negatives")):
                    metrics[f"{cell}_{field}"] = int(row[col])
            derive_cell_metrics(metrics)
            check_metrics(metrics, profile, support[profile], require_all=False)
            first = group[CELLS[0]]
            require(all(row["epoch"] == first["epoch"] and row["reference_sha256"] == first["reference_sha256"]
                        and row["model_hash"] == first["model_hash"] for row in group.values()),
                    f"External reference cell identity differs: {key}")
            result[key] = dict(**base_identity(*key, readout="online", evidence="historical_published",
                                              phase="reference", verified=True),
                               selected_epoch=int(first["epoch"]), epoch=int(first["epoch"]),
                               state_hash=first["model_hash"], selected_model_hash=first["model_hash"],
                               source_hash=first["reference_sha256"], source=first["source"],
                               reference_protocol=first["reference_protocol"], **metrics)
        avg = mean([result[profile, EXTERNAL[profile], seed]["macro_auc"] for seed in SEEDS])
        expected = reference["published_baselines"][DATASET[profile]][EXTERNAL_MANIFEST[profile]]
        # The manifest's external aggregates are display precision.
        require(math.isclose(avg, expected["validation_macro_auc_mean"], rel_tol=0, abs_tol=5.1e-7),
                f"External published Validation mean differs: {profile}")
    return result


def derive_cell_metrics(metrics):
    """Cell-derived metrics, leaving unavailable pooled AUC explicitly missing."""
    for metric in ("auc", "logloss"):
        metrics[f"macro_{metric}"] = mean([metrics[f"{cell}_{metric}"] for cell in CELLS])
        metrics.update({f"domain{d}_macro_{metric}": mean([metrics[f"d{d}t{t}_{metric}"]
                                                           for t in range(2)]) for d in range(3)})
        metrics.update({f"task{t}_macro_{metric}": mean([metrics[f"d{d}t{t}_{metric}"]
                                                         for d in range(3)]) for t in range(2)})
        n = sum(metrics[f"{cell}_n"] for cell in CELLS)
        metrics[f"sample_weighted_cell_{metric}"] = math.fsum(metrics[f"{cell}_{metric}"] *
                                                                metrics[f"{cell}_n"] for cell in CELLS) / n
    metrics["worst_cell_auc"] = min(metrics[f"{cell}_auc"] for cell in CELLS)
    metrics["worst_cell_logloss"] = max(metrics[f"{cell}_logloss"] for cell in CELLS)
    metrics["pooled_logloss"] = metrics["sample_weighted_cell_logloss"]
    for t in range(2):
        n = sum(metrics[f"d{d}t{t}_n"] for d in range(3))
        metrics[f"task{t}_pooled_logloss"] = math.fsum(metrics[f"d{d}t{t}_logloss"] *
                                                          metrics[f"d{d}t{t}_n"] for d in range(3))/n


COST_FIELDS = (
    "wall_seconds_receipt", "wall_seconds", "train_seconds", "validation_seconds", "diagnostic_seconds",
    "optimizer_steps", "updates", "backward_calls", "ema_updates", "ema_fast_updates",
    "exposure_rows", "covered_rows", "forward_calls", "embedding_forwards", "natural_forwards",
    "perturbed_forwards", "probe_forwards", "autograd_grad_calls", "student_clean_forwards",
    "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "peak_host_ram_percent", "peak_rss_bytes",
    "peak_rss_peak_bytes",
    "attempt_count", "failed_attempts", "oom_attempts",
)


def load_historical_costs(keys):
    rows = []
    with (HISTORICAL / "trajectory_costs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["profile"], row["arm_variant"], int(row["seed"])
            if key in keys:
                result = dict(**base_identity(*key, evidence="historical_reuse", verified=True,
                                              evidence_scope="historical_reuse"),
                              **{f: float(row[f]) for f in COST_FIELDS if row.get(f) not in ("", None)})
                result["rss_bytes"] = result.get("peak_rss_bytes")
                result["rss_peak_bytes"] = result.get("peak_rss_peak_bytes")
                record_wall_time(result)
                rows.append(result)
    return rows


def earliest_peak(rows):
    """Selection uses the first epoch at strict maximum native Macro AUC."""
    return max((rows[e] for e in sorted(rows)), key=lambda row: row["macro_auc"])


IDENTITY_FIELDS = ("source_hash", "data_hash", "init_hash", "config_hash", "trajectory_id",
                   "length_source_trajectory_id", "length_source_receipt_sha256", "runtime_hash",
                   "expected_row_order_digest")


def check_identity(value, key):
    require(tuple(value["key"]) == key and (value["profile"], value["arm_variant"], value["seed"]) == key
            and value["dataset"] == DATASET[key[0]] and value["split"] == "validation"
            and value["test_access_count"] == value["saved_weights"] == 0,
            f"Incorrect trajectory identity: {key}")


def scalar_fields(values):
    return {key: value for key, value in values.items()
            if value is None or isinstance(value, (str, int, float, bool))}


def epoch_row(raw, epoch, identity, support):
    profile = identity["profile"]
    check_identity(raw, (profile, identity["arm_variant"], identity["seed"]))
    require(raw["epoch"] == epoch, f"Invalid epoch {epoch}")
    evaluation = raw["evaluations"][FAST]
    metrics = raw_metrics(evaluation)
    check_metrics(metrics, profile, support)
    train = scalar_fields(raw["train"])
    resources = {f"resource_{k}": v for k, v in scalar_fields(raw.get("resources", {})).items()}
    return dict(**identity, epoch=epoch, state_hash=evaluation["model_hash"],
                evaluation_kernel=raw["evaluation_kernel"], **metrics, **train, **resources,
                **{name: raw.get(name) for name in ("validation_seconds", "diagnostic_seconds", "wall_seconds",
                                                     "history_hash", "history_before_hash", "row_order_prefix_digest",
                                                     "tail_rows")})


def verify_promotion(path, receipt):
    marker = path / "promotion_formal.json"
    if not marker.exists():
        return False
    data = read_json(marker)
    expected = dict(trajectory_id=receipt["trajectory_id"], key=receipt["key"], original_phase="screen",
                    promoted_to="formal", validation_receipt_sha256=sha_file(path / "validation_frozen.json"),
                    test_access_count=0, saved_weights=0)
    require(receipt["phase"] == "screen" and receipt["seed"] == 2022 and data == expected,
            f"Invalid promotion marker: {marker}")
    return True


def inspect_attempt(path, key, expected_orders, support):
    """Return a roster entry and any raw Validation epoch records."""
    roster = dict(**base_identity(*key), attempt=str(path), status="incomplete",
                  verified=False, phase=None, completed_epochs=0, promotion=False,
                  evidence="unverified_attempt")
    result = dict(roster=roster, rows={}, selected=None, receipt=None)
    try:
        require(path.resolve() == path, f"Unexpected linked attempt: {path}")
        manifest_path = path / "run_manifest.json"
        failure_path = path / "FAILED.json"
        frozen_path = path / "validation_frozen.json"
        if failure_path.exists():
            failure = read_json(failure_path)
            roster.update(status="failed", failure_reason=failure.get("reason", failure.get("exception")),
                          exception=failure.get("exception"), phase=failure.get("phase"),
                          gpu_lease_id=failure.get("gpu_lease_id"))
        if not manifest_path.exists():
            return result
        manifest = read_json(manifest_path)
        check_identity(manifest, key)
        phase = manifest["phase"]
        require(phase in ("screen", "formal"), f"Unsupported run phase: {phase}")
        roster.update(phase=phase, **{f: manifest[f] for f in IDENTITY_FIELDS if f in manifest},
                      **{f: manifest[f] for f in ("gpu_lease_id", "gpu_uuid", "execution_round_id",
                                                  "lease_acquired_epoch", "lease_acquired_at",
                                                  "lease_est_mib", "worker_started_epoch") if f in manifest})
        identity = base_identity(*key, readout=FAST, attempt=str(path), phase=phase,
                                 evidence="new_training", verified=False,
                                 **{f: manifest[f] for f in IDENTITY_FIELDS if f in manifest})
        # Incomplete scalar records are retained with verified=False. They can
        # never substitute for a complete receipt in selection or pairing.
        for epoch in EPOCHS:
            filename = path / f"epoch_{epoch:03d}.json"
            if not filename.exists():
                continue
            raw = read_json(filename)
            row = epoch_row(raw, epoch, identity, support[key[0]])
            row["epoch_sha256"] = sha_file(filename)
            result["rows"][epoch] = row
        roster["completed_epochs"] = len(result["rows"])
        if not frozen_path.exists():
            return result
        require(roster["status"] != "failed", "Attempt contains both failure and completion records")
        receipt = read_json(frozen_path)
        check_identity(receipt, key)
        require(receipt["complete"] is True and receipt["epochs"] == 50 and receipt["phase"] == phase
                and receipt["manifest_sha256"] == sha_file(manifest_path)
                and all(receipt[f] == manifest[f] for f in IDENTITY_FIELDS if f in manifest),
                f"Receipt differs from trajectory manifest: {path}")
        require(set(result["rows"]) == set(EPOCHS) and set(receipt["epoch_sha256"]) == {str(e) for e in EPOCHS},
                f"Missing epoch records: {path}")
        for epoch, row in result["rows"].items():
            require(row["epoch_sha256"] == receipt["epoch_sha256"][str(epoch)],
                    f"Hash mismatch: {path}/epoch_{epoch:03d}.json")
        orders = [result["rows"][e]["row_order_hash"] for e in EPOCHS]
        expected = expected_orders[key[0]]["cpu_init_and_order"][str(key[2])]
        require(digest(orders) == receipt["row_order_digest"] == expected["row_order_digest"]
                and receipt["init_hash"] == expected["init_hash"], f"Incorrect init/order: {path}")
        winner = earliest_peak(result["rows"])
        endpoint = receipt["selected"][FAST]
        epoch = winner["epoch"]
        require(epoch == endpoint["selected_epoch"] and endpoint["readout"] == FAST
                and winner["state_hash"] == endpoint["selected_model_hash"]
                and endpoint["component_hashes"] == [winner["state_hash"]]
                and endpoint["component_roles"] == [FAST]
                and endpoint["evaluation_kernel"] == winner["evaluation_kernel"]
                and endpoint["row_order_prefix_digest"] == digest(orders[:epoch])
                and raw_metrics(endpoint["metrics"]) == raw_metrics(winner),
                f"Selected endpoint differs from earliest strict peak: {path}")

        # This additionally verifies current source/config identity, native
        # warmup/WD parity, training counters, and the recorded length-source
        # metadata. Bulk length payload validation belongs to completion/replay.
        from .train import verify_complete
        verify_complete(path, receipt, verify_lengths=False)

        promoted = False
        try:
            promoted = verify_promotion(path, receipt)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            roster["promotion_error"] = str(exc)
        roster.update(status="complete", verified=True, row_order_digest=receipt["row_order_digest"],
                      receipt_sha256=sha_file(frozen_path), promotion=promoted, evidence="new_training",
                      selected_epoch=epoch, selected_model_hash=winner["state_hash"])
        for row in result["rows"].values():
            row.update(verified=True, row_order_digest=receipt["row_order_digest"],
                       receipt_sha256=roster["receipt_sha256"])
        result.update(selected=dict(winner, selected_epoch=epoch,
                                    selected_model_hash=winner["state_hash"],
                                    history_hash=endpoint.get("history_hash"),
                                    row_order_prefix_digest=endpoint["row_order_prefix_digest"],
                                    promotion=promoted),
                      receipt=receipt)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, AssertionError) as exc:
        roster.update(status="invalid", verified=False, failure_reason=str(exc),
                      completed_epochs=len(result["rows"]))
    return result


def same_scientific_trajectory(first, second):
    """Deduplicate scientifically identical retries, retaining their attempts."""
    a, b = first["receipt"], second["receipt"]
    if a["trajectory_id"] != b["trajectory_id"] or a["selected"] != b["selected"]:
        return False
    from .train import read_epoch
    first_path, second_path = (Path(item["roster"]["attempt"]) for item in (first, second))
    # Match train.find_complete: compare scientific content authenticated by
    # each epoch hash, since wall time and resource measurements may differ.
    for epoch in EPOCHS:
        prior = read_epoch(first_path, a, epoch)
        current = read_epoch(second_path, b, epoch)
        if any(prior[field] != current[field] for field in
               ("evaluations", "history_hash", "row_order_prefix_digest", "lengths", "length_input")):
            return False
    return True


def scan_runs(output, expected_orders, support):
    attempts = defaultdict(list)
    for profile, arm, seed in product(PROFILES, ARMS, SEEDS):
        parent = output / "runs" / profile / arm / f"s{seed}"
        if not parent.is_dir():
            continue
        key = profile, arm, seed
        dirs = sorted((p for p in parent.iterdir() if p.is_dir() and re.fullmatch(r"attempt[0-9]+", p.name)),
                      key=lambda p: int(p.name.removeprefix("attempt")))
        for path in dirs:
            attempts[key].append(inspect_attempt(path, key, expected_orders, support))

    canonical = {}
    for key, runs in attempts.items():
        valid = [run for run in runs if run["roster"]["verified"]]
        if not valid:
            continue
        # Prefer a completed formal run, then an explicitly promoted screen,
        # then the oldest complete screen. Do not stitch differing endpoints.
        valid.sort(key=lambda run: (run["roster"]["phase"] != "formal", not run["roster"]["promotion"]))
        chosen = valid[0]
        if any(not same_scientific_trajectory(chosen, item) for item in valid[1:]):
            for item in valid:
                item["roster"].update(status="conflicting_complete", verified=False,
                                      failure_reason="Complete attempts disagree on scientific identity or trajectory")
            continue
        canonical[key] = chosen
        for item in valid[1:]:
            item["roster"].update(status="duplicate_complete", canonical_attempt=chosen["roster"]["attempt"])
    # A length control must reference the verified, same-seed source receipt,
    # including when the exact source is an equivalent duplicate attempt.
    for key, item in list(canonical.items()):
        if not key[1].startswith("L_"):
            continue
        source_key = key[0], key[1][2:], key[2]
        roster = item["roster"]
        sources = [source for source in attempts.get(source_key, []) if source["roster"]["verified"]
                   and source["roster"]["trajectory_id"] == roster.get("length_source_trajectory_id")
                   and source["roster"]["receipt_sha256"] == roster.get("length_source_receipt_sha256")]
        if source_key not in canonical or not sources:
            roster.update(status="invalid", verified=False, failure_reason="Verified length-source receipt missing")
            del canonical[key]

    for key, item in canonical.items():
        item["roster"]["canonical"] = True
    return attempts, canonical


def formal_ready(item):
    return item is not None and (item["roster"]["phase"] == "formal" or item["roster"]["promotion"])


def screen_summary(canonical, profile, arms):
    status = {}
    for arm in arms:
        key = profile, arm, 2022
        item = canonical.get(key)
        if item is None:
            status[arm] = dict(key=list(key), complete=False)
            continue
        selected = item["selected"]
        status[arm] = dict(key=list(key), complete=True, macro_auc=selected["macro_auc"],
                           macro_logloss=selected["macro_logloss"], selected_epoch=selected["selected_epoch"],
                           trajectory_id=selected["trajectory_id"], selected_model_hash=selected["state_hash"],
                           receipt_sha256=item["roster"]["receipt_sha256"], formal=formal_ready(item))
    return status


def screen_orientation(status, prefix):
    if not all(item["complete"] for item in status.values()):
        return None
    # The first item in this fixed order takes exact AUC/LL ties.
    return min(("PAR", "ORTH"), key=lambda orientation: (
        -status[f"{prefix}_{orientation}"]["macro_auc"], status[f"{prefix}_{orientation}"]["macro_logloss"]))


def arm_family(arm):
    return arm.rsplit("_", 1)[0]


def group_keys(profile, arm):
    return [(profile, arm, seed) for seed in SEEDS]


def key_lists(keys):
    return [list(key) for key in keys]


def ranking_key(endpoints, profile, arm):
    group = [endpoints[profile, arm, seed] for seed in SEEDS]
    return (-mean([row["macro_auc"] for row in group]), mean([row["macro_logloss"] for row in group]))


def gate(endpoints, profile, candidate_arms, random_arm):
    """Compute the fixed five-seed performance condition and separate attribution."""
    arms = (*candidate_arms, random_arm)
    missing = [key for arm in arms for key in group_keys(profile, arm) if key not in endpoints]
    if missing:
        return dict(status="pending", nominated_arm=None, performance_condition=None,
                    missing_keys=key_lists(missing))
    nominated = min(candidate_arms, key=lambda arm: ranking_key(endpoints, profile, arm))
    pairs = [(endpoints[profile, nominated, seed], endpoints[profile, A2[profile], seed]) for seed in SEEDS]
    deltas = [candidate["macro_auc"] - ref["macro_auc"] for candidate, ref in pairs]
    cell_deltas = {cell: mean([candidate[f"{cell}_auc"] - ref[f"{cell}_auc"] for candidate, ref in pairs])
                   for cell in CELLS}
    checks = dict(mean_delta_at_least_001=mean(deltas) >= .001,
                  at_least_4_strict_wins=sum(delta > 0 for delta in deltas) >= 4,
                  all_cells_at_least_minus_001=min(cell_deltas.values()) >= -.001)
    local, global_arm = candidate_arms
    attribution = {}
    for control in (global_arm, random_arm):
        attribution[control] = paired_stats([endpoints[profile, local, seed]["macro_auc"] for seed in SEEDS],
                                            [endpoints[profile, control, seed]["macro_auc"] for seed in SEEDS],
                                            "macro_auc")
    ranking = [dict(arm=arm, mean_macro_auc=-ranking_key(endpoints, profile, arm)[0],
                    mean_macro_logloss=ranking_key(endpoints, profile, arm)[1])
               for arm in sorted(candidate_arms, key=lambda arm: ranking_key(endpoints, profile, arm))]
    return dict(status="complete", nominated_arm=nominated, performance_condition=all(checks.values()),
                checks=checks, mean_delta_macro_auc=mean(deltas), strict_wins=sum(d > 0 for d in deltas),
                seed_deltas=dict(zip(SEEDS, deltas)), cell_mean_delta_auc=cell_deltas, ranking=ranking,
                local_attribution=attribution,
                local_direction_condition=all(row["delta_mean"] > 0 for row in attribution.values()))


def build_plan(canonical, historical, authorization):
    """Resolve the predeclared matrix without making partial-seed decisions."""
    screens, gates, backups = {}, {}, {}
    required, unresolved, blocks, untriggered = [], [], [], []
    formal = dict(historical)
    screen_keys = [(profile, arm, 2022) for profile in PROFILES for arm in PRIMARY_SCREEN]
    backup_keys = []

    def add_block(name, profile, arms, orientation):
        if orientation is None:
            unresolved.append(dict(block=name, profile=profile, families=list(arms), seeds=list(SEEDS)))
            blocks.append(dict(block=name, profile=profile, status="orientation_pending",
                               keys=[], trajectories=len(arms)*5))
            return
        keys = [key for arm in arms for key in group_keys(profile, f"{arm}_{orientation}")]
        required.extend(keys)
        for key in keys:
            if formal_ready(canonical.get(key)):
                formal[key] = canonical[key]["selected"]
        blocks.append(dict(block=name, profile=profile, status=(
            "complete" if all(key in formal for key in keys) else "pending"),
            keys=key_lists(keys), trajectories=len(keys)))

    for p in PROFILES:
        status = screen_summary(canonical, p, PRIMARY_SCREEN)
        orientation = screen_orientation(status, "P")
        screens[p] = dict(screen=status, orientation=orientation,
                          required_screen_keys=key_lists([(p, a, 2022) for a in PRIMARY_SCREEN]),
                          missing_screen_keys=[item["key"] for item in status.values() if not item["complete"]])
        add_block("primary", p, ("G", "P", "R"), orientation)
        if orientation is None:
            gates[p] = dict(status="screen_pending", nominated_arm=None, performance_condition=None)
        else:
            gates[p] = gate(formal, p, (f"P_{orientation}", f"G_{orientation}"), f"R_{orientation}")

    allocated = 30

    def add_length(name, profile, candidate):
        nonlocal allocated
        if authorization - allocated >= 5:
            family, orientation = candidate.rsplit("_", 1)
            add_block(name, profile, (f"L_{family}",), orientation)
            allocated += 5
        else:
            untriggered.append(dict(block=name, profile=profile, candidate=candidate, reason="budget_insufficient"))

    def add_backup(backup_profile, *, permit_length):
        nonlocal allocated, backup_keys
        backup_keys = [(backup_profile, arm, 2022) for arm in BACKUP_SCREEN]
        status = screen_summary(canonical, backup_profile, BACKUP_SCREEN)
        orientation = screen_orientation(status, "B")
        backups[backup_profile] = dict(screen=status, orientation=orientation,
                                       required_screen_keys=key_lists(backup_keys),
                                       missing_screen_keys=[item["key"] for item in status.values()
                                                            if not item["complete"]])
        add_block("backup", backup_profile, ("B", "BG", "BR"), orientation)
        allocated += 15
        if orientation is not None:
            backup_gate = gate(formal, backup_profile, (f"B_{orientation}", f"BG_{orientation}"),
                               f"BR_{orientation}")
        else:
            backup_gate = dict(status="screen_pending", nominated_arm=None, performance_condition=None)
        backups[backup_profile]["gate"] = backup_gate
        if permit_length and backup_gate["status"] == "complete":
            if backup_gate["performance_condition"]:
                add_length("backup_length", backup_profile, backup_gate["nominated_arm"])
            else:
                untriggered.append(dict(block="backup_length", profile=backup_profile,
                                        reason="performance_condition_not_met"))
        return backup_gate["status"] == "complete"

    conditional_status = "primary_pending"
    if all(item["status"] == "complete" for item in gates.values()):
        conditional_status = "resolved"
        reached = [p for p in PROFILES if gates[p]["performance_condition"]]
        for p in reached:
            add_length("primary_length", p, gates[p]["nominated_arm"])
        failed = [p for p in PROFILES if p not in reached]
        if failed:
            backup_profile = failed[0]  # ML_A00 is the fixed choice when both fail.
            if authorization - allocated >= 15:
                if not add_backup(backup_profile, permit_length=True):
                    conditional_status = "backup_pending"
            else:
                untriggered.append(dict(block="backup", profile=backup_profile, reason="budget_insufficient"))
        else:
            untriggered.append(dict(block="backup", reason="both_profiles_met_primary_condition"))
        for p in failed:
            untriggered.append(dict(block="primary_length", profile=p, reason="performance_condition_not_met"))
    elif gates["ML_A00"]["status"] == "complete":
        # Reviewed Stage 2A allows the ML conditional earlier. Reserve all
        # thirty core keys, including the pending KR core. The ML length
        # block is independent of KR's eventual result. An ML backup block
        # is guaranteed to fit either KR outcome only at the 50-key cap.
        ml = gates["ML_A00"]
        if ml["performance_condition"]:
            add_length("primary_length", "ML_A00", ml["nominated_arm"])
            conditional_status = "kr_primary_pending"
        elif authorization == 50:
            add_backup("ML_A00", permit_length=False)
            conditional_status = "kr_primary_pending"
    complete = [key for key in required if key in formal]
    missing = [key for key in required if key not in formal]
    promotable = [key for key in missing if key in canonical and canonical[key]["roster"]["phase"] == "screen"
                  and key[2] == 2022 and not canonical[key]["roster"].get("promotion_error")]
    formal_actual = {key for key, item in canonical.items() if formal_ready(item)}
    unexpected = sorted(formal_actual - set(required))
    for profile, screen in screens.items():
        screen["promotion_eligible_keys"] = key_lists([key for key in promotable if key[0] == profile
                                                        and key[1] in PRIMARY_SCREEN])
    for profile, screen in backups.items():
        screen["promotion_eligible_keys"] = key_lists([key for key in promotable if key[0] == profile
                                                        and key[1] in BACKUP_SCREEN])
    # Determine the next actionable block in prescribed order. Primary
    # confirmation can progress independently per profile once its screening
    # is complete. A conditional block depends on every preceding block.
    next_keys = []
    for profile in PROFILES:
        for screen_pair in (PRIMARY_SCREEN[:2], PRIMARY_SCREEN[2:]):
            pending = [(profile, arm, 2022) for arm in screen_pair
                       if (profile, arm, 2022) not in canonical]
            if pending:
                next_keys.extend(pending)
                break
        if screens[profile]["orientation"] is not None:
            pending = [key for key in missing if key[0] == profile and arm_family(key[1]) == "G"]
            next_keys.extend(pending or [key for key in missing if key[0] == profile
                                         and arm_family(key[1]) in ("P", "R")])
    early_ml = conditional_status == "kr_primary_pending"
    if early_ml or (not next_keys and conditional_status != "primary_pending"):
        for block in blocks:
            if block["block"] == "primary" or block["status"] == "complete":
                continue
            if early_ml and block["profile"] != "ML_A00":
                continue
            pending = [key for key in backup_keys if key not in canonical] if block["block"] == "backup" else []
            if not pending:
                pending = [tuple(key) for key in block["keys"] if tuple(key) not in formal]
            next_keys.extend(pending)
            break

    rankings, simplest, ranking_complete = {}, {}, {}
    for profile in PROFILES:
        ordered = [f"{family}_{orientation}" for family in ("P", "G", "B", "BG")
                   for orientation in ("PAR", "ORTH")]
        eligible = [arm for arm in ordered if all(key in formal for key in group_keys(profile, arm))]
        eligible.sort(key=lambda arm: ranking_key(formal, profile, arm))
        rankings[profile] = [dict(arm=arm, mean_macro_auc=-ranking_key(formal, profile, arm)[0],
                                  mean_macro_logloss=ranking_key(formal, profile, arm)[1])
                             for arm in eligible]
        ranking_complete[profile] = (gates[profile]["status"] == "complete" and
                                    (profile not in backups or backups[profile]["gate"]["status"] == "complete"))
        if eligible and ranking_complete[profile]:
            candidate = eligible[0]
            family, orientation = candidate.rsplit("_", 1)
            global_arm, random_arm = (("BG", "BR") if family in ("B", "BG") else ("G", "R"))
            controls = [A2[profile], f"{global_arm}_{orientation}", f"{random_arm}_{orientation}", f"L_{candidate}"]
            controls = [arm for arm in controls if arm != candidate and
                        all(key in formal for key in group_keys(profile, arm))]
            simplest[profile] = dict(candidate=candidate, reference=min(
                controls, key=lambda arm: ranking_key(formal, profile, arm)))

    formal_plan = dict(authorization=authorization, allocated_trajectories=allocated,
                       required_keys=key_lists(required), complete_keys=key_lists(complete),
                       remaining_keys=key_lists(missing), unresolved_groups=unresolved,
                       promotion_eligible_keys=key_lists(promotable),
                       promotions=key_lists([key for key in complete if canonical[key]["roster"]["promotion"]]),
                       unexpected_formal_keys=key_lists(unexpected),
                       primary_gates=gates, backup=backups, conditional_status=conditional_status,
                       block_sequence=blocks, untriggered=untriggered, next_keys=key_lists(next_keys),
                       ranking=rankings, ranking_complete=ranking_complete,
                       strongest_simple_alternative=simplest,
                       freeze_ready=(not missing and not unresolved and not unexpected and
                                     conditional_status == "resolved"))
    return screens, formal_plan, formal


def paired_stats(candidate, reference, metric):
    """Matched-seed descriptive statistics; a t interval requires all 5 seeds."""
    n = len(candidate)
    require(n == len(reference) <= 5, "Paired vectors have incompatible size")
    deltas = [c-r for c, r in zip(candidate, reference)]
    average = mean(deltas)
    sd = statistics.stdev(deltas) if n > 1 else None
    radius = T5 * sd / math.sqrt(5) if n == 5 else None
    wins = sum((delta < 0 if "logloss" in metric else delta > 0) for delta in deltas)
    ties = sum(delta == 0 for delta in deltas)
    return dict(n=n, complete=(n == 5), candidate_mean=mean(candidate), reference_mean=mean(reference),
                candidate_sd=statistics.stdev(candidate) if n > 1 else None,
                reference_sd=statistics.stdev(reference) if n > 1 else None,
                delta_mean=average, delta_sd=sd, wins=wins, ties=ties, losses=n-wins-ties,
                ci95_low=average-radius if radius is not None else None,
                ci95_high=average+radius if radius is not None else None)


def comparison_specs(plan):
    specs = defaultdict(set)

    def add(profile, candidate, reference, purpose):
        if candidate != reference:
            specs[profile, candidate, reference].add(purpose)

    by_profile = defaultdict(list)
    for profile, arm, seed in plan["required_keys"]:
        if seed == 2022:
            by_profile[profile].append(arm)
    for profile in PROFILES:
        arms = by_profile[profile]
        for candidate in arms:
            for ref, purpose in ((A2[profile], "primary_a2"), ("A0_BASE", "no_vat"),
                                 (A5[profile], "matched_a5"), ("A5_BASE", "historical_tuned_a5"),
                                 (EXTERNAL[profile], "published_online")):
                add(profile, candidate, ref, purpose)
            if candidate.startswith("L_"):
                add(profile, candidate[2:], candidate, "matched_length_direction")
        orientation = next((arm.rsplit("_", 1)[1] for arm in arms if arm_family(arm) == "P"), None)
        if orientation:
            p, g, r = (f"{family}_{orientation}" for family in ("P", "G", "R"))
            add(profile, p, g, "source")
            add(profile, p, r, "history_structure")
            add(profile, g, r, "global_history")
        b_orientation = next((arm.rsplit("_", 1)[1] for arm in arms if arm_family(arm) == "B"), None)
        if b_orientation:
            b, bg, br = (f"{family}_{b_orientation}" for family in ("B", "BG", "BR"))
            add(profile, b, bg, "backup_source")
            add(profile, b, br, "backup_structure")
            add(profile, bg, br, "backup_global_history")
        if profile in plan["strongest_simple_alternative"]:
            row = plan["strongest_simple_alternative"][profile]
            add(profile, row["candidate"], row["reference"], "strongest_simple_alternative")
    return {key: ",".join(sorted(purposes)) for key, purposes in sorted(specs.items())}


def missing_reason(key, index, attempts):
    if key in index:
        return None
    if key not in attempts:
        return "missing_attempt"
    statuses = {item["roster"]["status"] for item in attempts[key]}
    if "complete" in statuses and any(item["roster"]["verified"] and not formal_ready(item) for item in attempts[key]):
        statuses.discard("complete")
        statuses.add("complete_screen_not_promoted")
    return "|".join(sorted(statuses))


def paired_tables(specs, endpoints, attempts):
    seed_rows, summary_rows = [], []
    for (profile, candidate, reference), purpose in specs.items():
        for metric in METRICS:
            pairs = []
            for seed in SEEDS:
                ckey, rkey = (profile, candidate, seed), (profile, reference, seed)
                c, r = endpoints.get(ckey, {}), endpoints.get(rkey, {})
                cv, rv = c.get(metric), r.get(metric)
                delta = cv-rv if cv is not None and rv is not None else None
                row = dict(profile=profile, comparison=purpose, candidate=candidate, reference=reference,
                           seed=seed, metric=metric, candidate_value=cv, reference_value=rv, delta=delta,
                           candidate_readout=c.get("readout"), reference_readout=r.get("readout"),
                           candidate_epoch=c.get("selected_epoch"), reference_epoch=r.get("selected_epoch"),
                           candidate_model_hash=c.get("selected_model_hash"),
                           reference_model_hash=r.get("selected_model_hash"),
                           candidate_missing=missing_reason(ckey, endpoints, attempts)
                           or ("metric_unavailable" if cv is None else None),
                           reference_missing=missing_reason(rkey, endpoints, attempts)
                           or ("metric_unavailable" if rv is None else None))
                if delta is not None:
                    row["outcome"] = "tie" if delta == 0 else ("win" if
                        (delta < 0 if "logloss" in metric else delta > 0) else "loss")
                    pairs.append((seed, cv, rv))
                seed_rows.append(row)
            stats = paired_stats([c for _, c, _ in pairs], [r for _, _, r in pairs], metric)
            untuned = [(c, r) for seed, c, r in pairs if seed != 2022]
            untuned_stats = paired_stats([c for c, _ in untuned], [r for _, r in untuned], metric)
            summary_rows.append(dict(profile=profile, comparison=purpose, candidate=candidate, reference=reference,
                                     metric=metric, **stats,
                                     **{f"untuned_2023_2026_{name}": untuned_stats[name]
                                        for name in ("n", "delta_mean", "delta_sd", "wins", "ties", "losses")}))
    return seed_rows, summary_rows


def stage_windows(candidate_epoch, reference_epoch):
    windows = {
        "E1_3": range(1, 4), "E4_9": range(4, 10),
        "E10_25": range(10, 26), "E26_50": range(26, 51), "E50": (50,),
    }
    for role, epoch in (("candidate_peak", candidate_epoch), ("reference_peak", reference_epoch)):
        if epoch is None:
            for suffix in ("at", "before", "after", "minus1", "plus1"):
                windows[f"{role}_{suffix}"] = ()
            continue
        windows.update({f"{role}_at": (epoch,), f"{role}_before": range(1, epoch),
                        f"{role}_after": range(epoch+1, 51),
                        f"{role}_minus1": (epoch-1,), f"{role}_plus1": (epoch+1,)})
    return windows


def stages_table(specs, endpoints, epoch_index):
    """Compare common-epoch windows within seeds, then pair over seeds."""
    rows, grouped = [], defaultdict(list)
    for (profile, candidate, reference), purpose in specs.items():
        # Published baselines provide only independently selected endpoints.
        if reference == EXTERNAL[profile]:
            continue
        for seed in SEEDS:
            ckey, rkey = (profile, candidate, seed), (profile, reference, seed)
            c, r = endpoints.get(ckey, {}), endpoints.get(rkey, {})
            windows = stage_windows(c.get("selected_epoch"), r.get("selected_epoch"))
            ce, re = epoch_index.get(ckey, {}), epoch_index.get(rkey, {})
            for window, in_range in windows.items():
                common = [e for e in in_range if e in ce and e in re]
                for metric in METRICS:
                    observed = [e for e in common if metric in ce[e] and metric in re[e]]
                    cv, rv = mean([ce[e][metric] for e in observed]), mean([re[e][metric] for e in observed])
                    item = dict(profile=profile, candidate=candidate, reference=reference, comparison=purpose,
                                window=window, metric=metric, level="seed", seed=seed, candidate_value=cv,
                                reference_value=rv, delta=cv-rv if cv is not None else None,
                                n_common_epochs=len(observed),
                                candidate_peak=c.get("selected_epoch"), reference_peak=r.get("selected_epoch"))
                    rows.append(item)
                    group = grouped[profile, candidate, reference, purpose, window, metric]
                    if cv is not None:
                        group.append((cv, rv))
    for (profile, candidate, reference, purpose, window, metric), pairs in grouped.items():
        rows.append(dict(profile=profile, candidate=candidate, reference=reference, comparison=purpose,
                         window=window, metric=metric, level="paired_summary",
                         **paired_stats([c for c, _ in pairs], [r for _, r in pairs], metric)))
    return rows


def atomic_write(path, emit, compressed=False):
    """Write a complete table to a temporary sibling, then rename."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            temp_path = Path(file.name)
        if compressed:
            with temp_path.open("wb") as raw:
                with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as archive:
                    with io.TextIOWrapper(archive, encoding="utf-8", newline="") as stream:
                        count = emit(stream)
        else:
            with temp_path.open("w", encoding="utf-8", newline="") as stream:
                count = emit(stream)
        with temp_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return dict(rows=count, sha256=sha_file(path))


def write_table(output, name, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(field for row in rows for field in row))
    if not fields:
        fields = ["profile", "arm_variant", "seed", "split"]

    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        count = 0
        for row in rows:
            writer.writerow(row)
            count += 1
        return count

    return atomic_write(output / name, emit, name.endswith(".gz"))


def record_wall_time(row):
    """Choose one observation per attempt, distinguishing partial epoch time."""
    for field in ("wall_seconds_receipt", "failure_wall_seconds", "elapsed_seconds", "wall_seconds"):
        value = row.get(field)
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            full = field != "wall_seconds"
            row.update(wall_seconds_observed=value, wall_seconds_actual=value if full else None,
                       wall_seconds_source=field, wall_seconds_measurement="full" if full else "partial")
            return
    row.update(wall_seconds_observed=None, wall_seconds_actual=None, wall_seconds_source=None,
               wall_seconds_measurement="missing")


def cost_summary(item, output, diag_counters):
    roster = item["roster"]
    result = dict(roster, evidence="new_training")
    epochs = list(item["rows"].values())
    for field in ("train_seconds", "validation_seconds", "wall_seconds", "diagnostic_seconds", "updates",
                  "backward_calls", "ema_updates", "ema_fast_updates", "ema_teacher_updates",
                  "exposure_rows", "covered_rows", "forward_calls", "embedding_forwards",
                  "natural_forwards", "perturbed_forwards", "probe_forwards", "student_clean_forwards",
                  "autograd_grad_calls"):
        values = [row[field] for row in epochs if row.get(field) is not None]
        result[field] = math.fsum(values) if values else None
    result["optimizer_steps"] = max((row["optimizer_steps"] for row in epochs), default=0)
    for field in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "host_ram_percent",
                  "rss_bytes", "rss_peak_bytes", "process_peak_mib", "process_residency_samples"):
        values = [row[f"resource_{field}"] for row in epochs if row.get(f"resource_{field}") is not None]
        final = (item["receipt"] or {}).get("resources", {}).get(field)
        if final is not None:
            values.append(final)
        result[field] = max(values, default=None)
    result.update(diag_counters)
    attempt = Path(roster["attempt"])
    if item["receipt"] is not None:
        result["wall_seconds_receipt"] = item["receipt"].get("wall_seconds")
    failure_resource = attempt / "failure_resources.json"
    if failure_resource.is_file():
        try:
            failure = read_json(failure_resource)
            check_identity(failure, (roster["profile"], roster["arm_variant"], roster["seed"]))
            require(all(failure.get(f) == roster[f] for f in IDENTITY_FIELDS if f in roster),
                    "Failure resource identity differs")
            result["failure_wall_seconds"] = failure.get("wall_seconds")
            result["failure_process_peak_mib"] = failure.get("process_peak_mib")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            result["failure_resources_error"] = str(exc)
    lease_id = roster.get("gpu_lease_id")
    if lease_id is None:
        manifest = attempt / "run_manifest.json"
        failure = attempt / "FAILED.json"
        if manifest.is_file():
            lease_id = read_json(manifest).get("gpu_lease_id")
        elif failure.is_file():
            lease_id = read_json(failure).get("gpu_lease_id")
    result["gpu_lease_id"] = lease_id
    result["queue_seconds"] = None
    if isinstance(lease_id, str) and re.fullmatch(r"l_T4_[A-Za-z0-9_-]+", lease_id):
        dispatch = output / "dispatch" / f"{lease_id}.json"
        if dispatch.is_file():
            data = read_json(dispatch)
            require(data["lease_id"] == lease_id and
                    (data["profile"], data["arm"], data["seed"]) == (roster["profile"], roster["arm_variant"],
                                                                       roster["seed"]),
                    f"Dispatch receipt key differs: {dispatch}")
            for field in ("launch_utc", "exit_utc", "elapsed_seconds", "queue_seconds", "exit_code",
                          "peak_child_mib", "peak_study_gpu_mib", "hard_cap_breached"):
                result[field] = data.get(field)
            require(result["queue_seconds"] is None or
                    (math.isfinite(result["queue_seconds"]) and result["queue_seconds"] >= 0),
                    "Queue duration must be nonnegative and finite")
    record_wall_time(result)
    return result


def summarize_costs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["profile"], row["arm_variant"], row["evidence"]].append(row)
    result = []
    for (profile, arm, evidence), group in sorted(groups.items()):
        complete = [row for row in group if row.get("canonical", evidence == "historical_reuse") and row["verified"]]
        record = dict(profile=profile, arm_variant=arm, evidence=evidence, attempts=len(group),
                      evidence_scope="all_attempts",
                      completed_trajectories=len(complete),
                      failed_attempts=sum(row.get("status") in ("failed", "invalid", "conflicting_complete") for row in group))
        # Full attempt elapsed time includes failed work and retries. If only
        # committed epochs are observable, the sum is explicitly partial.
        for field in ("train_seconds", "queue_seconds"):
            values = [row[field] for row in group if isinstance(row.get(field), (int, float))]
            record[f"{field}_all_attempts"] = math.fsum(values) if values else None
        for field, name in (("wall_seconds_observed", "wall_seconds_all_attempts"),
                            ("wall_seconds_actual", "wall_seconds_full_attempts")):
            values = [row[field] for row in group if row.get(field) is not None]
            record[name] = math.fsum(values) if values else None
        for scope in ("full", "partial", "missing"):
            record[f"wall_seconds_{scope}_attempts_n"] = sum(
                row["wall_seconds_measurement"] == scope for row in group)
        record["wall_seconds_all_attempts_complete"] = record["wall_seconds_full_attempts_n"] == len(group)
        result.append(record)

        # Scientific trajectory means are scoped independently from actual
        # launches. In particular a non-promoted screen cannot fill seed 2022.
        scoped = defaultdict(list)
        for row in complete:
            scoped[row["evidence_scope"]].append(row)
        for scope, members in sorted(scoped.items()):
            result.append(scientific_cost_summary(profile, arm, evidence, scope, members))
    return result


def scientific_cost_summary(profile, arm, evidence, scope, complete):
    record = dict(profile=profile, arm_variant=arm, evidence=evidence, evidence_scope=scope,
                  completed_trajectories=len(complete), seeds=json_compact(sorted(row["seed"] for row in complete)),
                  formal_group_complete=scope in ("formal", "historical_reuse") and
                  {row["seed"] for row in complete} == set(SEEDS))
    for field in ("wall_seconds_receipt", "train_seconds", "validation_seconds", "diagnostic_seconds",
                  "queue_seconds", "process_peak_mib", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes",
                  "rss_peak_bytes", "optimizer_steps", "backward_calls", "forward_calls",
                  "autograd_grad_calls", "state_bytes"):
        values = [row[field] for row in complete if isinstance(row.get(field), (int, float))]
        record[f"{field}_mean"] = mean(values)
        record[f"{field}_max"] = max(values, default=None)
        record[f"{field}_n"] = len(values)
    for field in {f for row in complete for f in row if f.startswith(("timing_", "work_"))}:
        record[f"{field}_mean"] = mean([row[field] for row in complete if field in row])
    return record


DIAGNOSTIC_COLUMNS = ("profile", "arm_variant", "seed", "attempt", "epoch", "split", "phase", "trajectory_id",
                      "verified", "canonical", "formal_covered", "promotion", "evidence_scope",
                      "category", "d", "t", "field", "field_index", "rows",
                      "metrics_json", "histograms_json", "record_json")


def json_compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def diagnostic_tables(output, attempts):
    """Stream the raw domain/field records and support-weighted aggregates.

    Keep native per-record metric dictionaries and histograms losslessly in
    the compressed CSV. Aggregate diagnostic means using their own defined
    support, so unavailable cosine values cannot become zeros.
    """
    tables = {}
    accum = defaultdict(lambda: dict(n=0, sum=0., undefined=0, rows=0, records=0, seeds=set()))
    diag_costs = defaultdict(lambda: defaultdict(float))
    all_attempts = [run for runs in attempts.values() for run in runs]

    def aggregate(identity, category, record):
        roster = identity
        if not roster["verified"] or not roster["canonical"]:
            return
        dimensions = category, record["d"], record.get("t"), record.get("field"), record.get("field_index")
        # All epochs, same domain/task/field. The overall domain in the
        # underlying records is already the sum of the three domain buckets.
        prefix = roster["profile"], roster["arm_variant"], roster["evidence_scope"]
        for level, seed in (("trajectory", roster["seed"]), ("profile_arm", None)):
            for metric, value in record["metrics"].items():
                key = level, *prefix, seed, *dimensions, metric
                entry = accum[key]
                entry["n"] += value["n"]
                entry["sum"] += value["sum"]
                entry["undefined"] += value["undefined"]
                entry["rows"] += record["rows"]
                entry["records"] += 1
                entry["seeds"].add(roster["seed"])
                histogram = record.get("histograms", {}).get(metric)
                if histogram is not None:
                    if "histogram" not in entry:
                        entry["histogram"] = dict(edges=histogram["edges"], counts=[0]*len(histogram["counts"]))
                    combined = entry["histogram"]
                    require(combined["edges"] == histogram["edges"] and
                            len(combined["counts"]) == len(histogram["counts"]), "Changed diagnostic histogram bins")
                    combined["counts"] = [a+b for a, b in zip(combined["counts"], histogram["counts"])]

    # Read each scalar epoch JSON once for all diagnostic outputs. The three
    # compressed CSV streams are temporary and committed after all writes.
    names = ("dose.csv.gz", "geometry.csv.gz", "history_sources.csv.gz")
    temp_paths, streams, archives, raw_files, writers = {}, {}, {}, {}, {}
    counts = dict.fromkeys(names, 0)
    try:
        for name in names:
            with tempfile.NamedTemporaryFile(dir=output, prefix=f".{name}.", delete=False) as handle:
                temp_paths[name] = Path(handle.name)
            raw_files[name] = temp_paths[name].open("wb")
            archives[name] = gzip.GzipFile(filename="", fileobj=raw_files[name], mode="wb", compresslevel=6, mtime=0)
            streams[name] = io.TextIOWrapper(archives[name], encoding="utf-8", newline="")
            writers[name] = csv.DictWriter(streams[name], fieldnames=DIAGNOSTIC_COLUMNS)
            writers[name].writeheader()

        def emit(name, row):
            writers[name].writerow(row)
            counts[name] += 1

        for run in all_attempts:
            roster = run["roster"]
            for epoch, raw_row in sorted(run["rows"].items()):
                path = Path(roster["attempt"]) / f"epoch_{epoch:03d}.json"
                require(sha_file(path) == raw_row["epoch_sha256"], f"Epoch changed during aggregation: {path}")
                raw = read_json(path)
                diag = raw.get("diagnostics")
                if not diag:
                    continue
                identity = {f: roster.get(f) for f in ("profile", "arm_variant", "seed", "attempt", "split",
                                                       "phase", "trajectory_id", "verified", "canonical",
                                                       "formal_covered", "promotion", "evidence_scope")}
                identity["canonical"] = bool(identity["canonical"])
                identity["epoch"] = epoch
                for category in ("dose", "geometry", "cells"):
                    filename = "geometry.csv.gz" if category == "geometry" else "dose.csv.gz"
                    for row in diag.get(category, []):
                        emit(filename, dict(**identity, category=category,
                                           **{k: row[k] for k in ("d", "t", "field", "field_index", "rows") if k in row},
                                           metrics_json=json_compact(row["metrics"]),
                                           histograms_json=json_compact(row["histograms"]) if "histograms" in row else None))
                        aggregate(identity, category, row)
                for category, records in diag.get("sources", {}).items():
                    for row in records:
                        emit("history_sources.csv.gz", dict(**identity, category=category,
                                                            record_json=json_compact(row)))
                costs = diag_costs[roster["attempt"]]
                for stage, timing in diag.get("timing", {}).items():
                    for field, value in timing.items():
                        costs[f"timing_{stage}_{field}"] += value
                for field, count in diag.get("work", {}).items():
                    costs[f"work_{field}"] += count
                if diag.get("state_bytes") is not None:
                    costs["state_bytes"] = max(costs["state_bytes"], diag["state_bytes"])
        for name in names:
            streams[name].close()
            raw_files[name].flush()
            os.fsync(raw_files[name].fileno())
            raw_files[name].close()
            os.replace(temp_paths[name], output / name)
            tables[name] = dict(rows=counts[name], sha256=sha_file(output / name))
    finally:
        for name in names:
            if name in streams:
                streams[name].close()
            if name in raw_files:
                raw_files[name].close()
            if name in temp_paths:
                temp_paths[name].unlink(missing_ok=True)

    summary = []
    overall = defaultdict(lambda: dict(n=0, sum=0., undefined=0, seeds=set()))
    for (level, profile, arm, scope, seed, category, d, t, field, field_index, metric), item in accum.items():
        histogram = item.pop("histogram", None)
        seeds = item.pop("seeds")
        average = item["sum"]/item["n"] if item["n"] else None
        row = dict(level=level, profile=profile, arm_variant=arm, seed=seed, category=category, d=d, t=t,
                   evidence_scope=scope, n_trajectories=len(seeds),
                   formal_group_complete=scope == "formal" and seeds == set(SEEDS),
                   field=field, field_index=field_index, metric=metric, **item, mean=average,
                   histogram_json=json_compact(histogram) if histogram is not None else None)
        summary.append(row)
        if d == "all":
            # For geometry, the total support is row-field support; this is
            # not the number of unique exposure rows. The raw domain and
            # field dimensions remain available in diagnostics_summary.csv.
            key = level, profile, arm, scope, seed, category, metric
            total = overall[key]
            total["seeds"].update(seeds)
            for key_name in ("n", "sum", "undefined"):
                total[key_name] += item[key_name]
    tables["diagnostics_summary.csv"] = write_table(output, "diagnostics_summary.csv", summary)
    compact = []
    for (level, profile, arm, scope, seed, category, metric), item in overall.items():
        seeds = item.pop("seeds")
        compact.append(dict(level=level, profile=profile, arm_variant=arm, seed=seed, category=category,
                            evidence_scope=scope, n_trajectories=len(seeds),
                            formal_group_complete=scope == "formal" and seeds == set(SEEDS),
                            metric=metric, **item, mean=item["sum"]/item["n"] if item["n"] else None))
    costs = [cost_summary(item, output, dict(diag_costs[item["roster"]["attempt"]])) for item in all_attempts]
    return tables, compact, costs


def roster_table(attempts, canonical, formal_plan, historical, external):
    rows = []
    required = {tuple(key) for key in formal_plan["required_keys"]}
    formal_complete = {tuple(key) for key in formal_plan["complete_keys"]}
    for key, runs in sorted(attempts.items()):
        for run in runs:
            row = dict(run["roster"])
            row["formal_required"] = key in required
            row["formal_covered"] = key in formal_complete and run is canonical.get(key)
            rows.append(row)
    for key in sorted(required - set(attempts)):
        rows.append(dict(**base_identity(*key), status="missing", verified=False, phase="formal",
                         formal_required=True, formal_covered=False))
    for profile in PROFILES:
        scheduled_screens = PRIMARY_SCREEN + (BACKUP_SCREEN if profile in formal_plan["backup"] else ())
        for arm in scheduled_screens:
            key = profile, arm, 2022
            if key not in attempts and key not in required:
                rows.append(dict(**base_identity(*key), status="missing", verified=False, phase="screen",
                                 formal_required=False, formal_covered=False))
        # Explicitly represent registered orientations/controls that were not
        # triggered. These entries consume no scientific trajectory budget.
        for arm in ARMS:
            for seed in SEEDS:
                key = profile, arm, seed
                if key in attempts or key in required or (seed == 2022 and arm in scheduled_screens):
                    continue
                rows.append(dict(**base_identity(*key), status="not_scheduled", verified=False,
                                 phase=None, formal_required=False, formal_covered=False))
    for key, row in sorted({**historical, **external}.items()):
        rows.append(dict(**base_identity(*key), evidence=row["evidence"], status="historical_reuse",
                         verified=True, phase="reference", selected_epoch=row["selected_epoch"],
                         selected_model_hash=row["selected_model_hash"], readout=row["readout"],
                         formal_required=False, formal_covered=False))
    return rows


def decomposition_table(formal_plan, formal):
    rows = []
    for profile in PROFILES:
        orientation = next((arm.rsplit("_", 1)[1] for p, arm, seed in formal_plan["required_keys"]
                            if p == profile and arm_family(arm) == "P"), None)
        paths = []
        if orientation:
            paths.append((f"P_{orientation}", f"G_{orientation}", f"R_{orientation}", A2[profile]))
        for p, arm, seed in formal_plan["required_keys"]:
            if p == profile and arm.startswith("L_") and seed == 2022:
                paths.append((arm[2:], arm, A2[profile]))
        for path in paths:
            for seed in SEEDS:
                for metric in METRICS:
                    vals = [formal.get((profile, arm, seed), {}).get(metric) for arm in path]
                    if any(value is None for value in vals):
                        continue
                    terms = [left-right for left, right in zip(vals[:-1], vals[1:])]
                    direct = vals[0]-vals[-1]
                    rows.append(dict(profile=profile, seed=seed, metric=metric, path=" - ".join(path),
                                     direct_delta=direct, component_deltas=json_compact(terms),
                                     components_sum=math.fsum(terms), residual=direct-math.fsum(terms)))
    return rows


def paired_cost_table(costs, specs):
    """Retain seed-aligned compute increments alongside geometric comparisons."""
    index = {(row["profile"], row["arm_variant"], row["seed"]): row for row in costs
             if row["verified"] and (row["evidence"] == "historical_reuse" or
                                     (row.get("canonical") and row.get("formal_covered")))}
    rows = []
    fields = ("wall_seconds_receipt", "train_seconds", "validation_seconds", "diagnostic_seconds",
              "queue_seconds", "process_peak_mib", "peak_cuda_reserved_bytes", "rss_peak_bytes",
              "autograd_grad_calls", "forward_calls", "optimizer_steps", "state_bytes")
    relevant = {"source", "history_structure", "global_history", "matched_length_direction",
                "backup_source", "backup_structure", "backup_global_history", "primary_a2"}
    for (profile, candidate, reference), purpose in specs.items():
        if not relevant.intersection(purpose.split(",")):
            continue
        for seed in SEEDS:
            left, right = (index.get((profile, arm, seed), {}) for arm in (candidate, reference))
            work = sorted({key for record in (left, right) for key in record if key.startswith(("timing_", "work_"))})
            for field in (*fields, *work):
                a, b = left.get(field), right.get(field)
                rows.append(dict(profile=profile, candidate=candidate, reference=reference, seed=seed,
                                 comparison=purpose, metric=field, candidate_value=a, reference_value=b,
                                 candidate_evidence_scope=left.get("evidence_scope"),
                                 reference_evidence_scope=right.get("evidence_scope"),
                                 delta=a-b if a is not None and b is not None else None))
    return rows


def summarize(output, authorization=50):
    output = Path(output).resolve()
    require(output == TRACK / "output" or output.is_relative_to(TRACK / "tmp"),
            "Validation summaries must remain in T4 output or its private scratch directory")
    require(30 <= authorization <= 50 and authorization % 5 == 0,
            "Formal authorization must be a multiple of five in [30, 50]")
    output.mkdir(parents=True, exist_ok=True)
    _, expected_orders, support, historical, h_epochs, external, historical_costs, populations = load_references()
    attempts, canonical = scan_runs(output, expected_orders, support)
    screens, plan, formal = build_plan(canonical, historical, authorization)
    formal.update(external)
    formal_keys = {tuple(key) for key in plan["complete_keys"]}
    selected = list(historical.values()) + list(external.values())
    epochs = [row for trajectory in h_epochs.values() for row in trajectory.values()]
    epoch_index = dict(h_epochs)
    for key, runs in attempts.items():
        for run in runs:
            is_canonical = run is canonical.get(key)
            covered = is_canonical and key in formal_keys
            roster = run["roster"]
            scope = ("formal" if covered else "screen" if roster["phase"] == "screen"
                     and not roster["promotion"] else "other_attempt")
            roster.update(formal_covered=covered, evidence_scope=scope)
            for row in run["rows"].values():
                row.update(canonical=is_canonical, verified=roster["verified"],
                           formal_covered=covered, evidence_scope=scope)
                epochs.append(row)
            if is_canonical:
                selected.append(dict(run["selected"], canonical=True, formal_covered=covered, evidence_scope=scope))
                if key in formal_keys:
                    epoch_index[key] = run["rows"]
    specs = comparison_specs(plan)
    pair_rows, pair_stats = paired_tables(specs, formal, attempts)
    stage_rows = stages_table(specs, formal, epoch_index)

    tables = {}
    for name, rows in (
        ("roster.csv", roster_table(attempts, canonical, plan, historical, external)),
        ("validation_epochs.csv", epochs),
        ("validation_selected.csv", selected),
        ("paired_seed.csv", pair_rows),
        ("paired_summary.csv", pair_stats),
        ("cells.csv", [row for row in pair_rows if row["metric"].split("_", 1)[0] in CELLS]),
        ("stages.csv", stage_rows),
        ("decomposition.csv", decomposition_table(plan, formal)),
        ("domain_attributes.csv", populations),
    ):
        tables[name] = write_table(output, name, rows)
    diag_tables, diag_summary, costs = diagnostic_tables(output, attempts)
    tables.update(diag_tables)
    costs = historical_costs + costs
    grouped_costs = summarize_costs(costs)
    tables["costs.csv"] = write_table(output, "costs.csv", costs)
    tables["cost_summary.csv"] = write_table(output, "cost_summary.csv", grouped_costs)
    tables["paired_costs.csv"] = write_table(output, "paired_costs.csv", paired_cost_table(costs, specs))

    progress = dict(schema_version=1, study_id="mdmt_4track_20261221", track_id="T4",
                    protocol_version="v1.0-20261221", split="validation", readout=FAST, seeds=list(SEEDS),
                    test_access_count=0, saved_weights=0,
                    validation_verification_scope="50 epoch and manifest hashes, full row order, current source/config, "
                    "earliest strict Fast peak and same-state LL/cells, warmup/WD parity and length-source metadata",
                    historical_reference_manifest_sha256=REFERENCE_SHA,
                    historical_validation_source_sha256=HISTORICAL_SHA,
                    stage2a=screens, formal=plan,
                    counts=dict(screen_starts=sum(run["roster"]["phase"] == "screen"
                                                   for runs in attempts.values() for run in runs),
                                formal_starts=sum(run["roster"]["phase"] == "formal"
                                                  for runs in attempts.values() for run in runs),
                                actual_attempts=sum(len(runs) for runs in attempts.values()),
                                unique_verified_new_trajectories=len(canonical),
                                failed_or_invalid_attempts=sum(run["roster"]["status"] in (
                                    "failed", "invalid", "conflicting_complete")
                                    for runs in attempts.values() for run in runs),
                                unique_formal_coverage=len(formal_keys),
                                promoted_screens=len(plan["promotions"]),
                                historical_reused=len(historical),
                                published_references=len(external)),
                    profile_counts={profile: dict(
                        screen_starts=sum(run["roster"]["phase"] == "screen"
                                          for key, runs in attempts.items() if key[0] == profile for run in runs),
                        formal_starts=sum(run["roster"]["phase"] == "formal"
                                          for key, runs in attempts.items() if key[0] == profile for run in runs),
                        unique_screen_keys=sum(any(run["roster"]["phase"] == "screen" for run in runs)
                                               for key, runs in attempts.items() if key[0] == profile),
                        unique_formal_coverage=sum(key[0] == profile for key in formal_keys),
                        promoted_screens=sum(key[0] == profile for key in plan["promotions"]))
                        for profile in PROFILES},
                    screen_seed_used_for_configuration_selection=2022,
                    attempt_states=[run["roster"] for runs in attempts.values() for run in runs],
                    paired_summary=pair_stats, diagnostics=diag_summary, resource_summary=grouped_costs,
                    tables=tables)
    # A summary's table hashes bind the complete set of files. The JSON is
    # published last so readers can reject a partially regenerated bundle.
    def emit(stream):
        json.dump(progress, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        return 1

    atomic_write(output / "validation_progress.json", emit)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRACK / "output")
    parser.add_argument("--formal-budget", type=int, default=50,
                        help="Authorized complete-trajectory budget (30, 35, 40, 45, or 50).")
    args = parser.parse_args()
    result = summarize(args.output, args.formal_budget)
    # Stdout carries only status/counts. Validation metrics are stored in the
    # private output bundle and can be read by the orchestrator.
    print(json.dumps(dict(output=str(args.output / "validation_progress.json"),
                          counts=result["counts"]), sort_keys=True))


if __name__ == "__main__":
    main()
