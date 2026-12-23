"""Authenticated Validation-only trajectory accounting and preregistered comparisons.

Independent selections always use the full 50-epoch Fast trajectory. An incomplete
stage is a schedulable ledger, never a five-seed performance verdict.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
STUDY_ROOT = WORKTREE.parents[1]
PRIVATE = STUDY_ROOT / "tracks/track1"
CONTROL = STUDY_ROOT / "control"
DESIGN = PRIVATE / "DESIGN.md"
PRECHECK = PRIVATE / "output/preflight_stage1.json"
REFERENCE = CONTROL / "reference_manifest.json"
VA_REPORT = WORKTREE / "research_report/26-12-20"
STUDY = "mdmt_4track_20261221"
TRACK = "T1"
PROTOCOL = "v1.0-20261221"
MAIN = "804739550a309f84c825854ece26a265cfe4e613"
DESIGN_SHA = "20e32ef2531a52327a511930a6e3ec739b24fc609b8b5a3fd529f3cea61c0eda"
REFERENCE_SHA = "43adc957699506716b9102678efc1360d804cfd537c3868a0e5978d868455e64"
SEEDS = (2022, 2023, 2024, 2025, 2026)
PROFILES = ("ML_A00", "KR_R5")
DATASETS = dict(ML_A00="movielens", KR_R5="kuairand")
ANCHORS = dict(ML_A00="A2_LAM_UP", KR_R5="A2_BASE")
MATCHED_A5 = dict(ML_A00="A5_LAM_UP", KR_R5="A5_BASE")
REF_ARMS = dict(ML_A00=("A0_BASE", "A2_BASE", "A2_LAM_UP", "A5_BASE", "A5_LAM_UP"),
                KR_R5=("A0_BASE", "A2_BASE", "A2_LAM_UP", "A5_BASE", "A5_LAM_UP"))
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
METRICS = ("macro_auc", "macro_logloss", "worst_cell_auc", "pooled_task_mean_auc", "pooled_logloss",
           "sample_weighted_cell_auc", "sample_weighted_cell_logloss",
           *(f"{cell}_{kind}" for cell in CELLS for kind in ("auc", "logloss")),
           *(f"domain{d}_macro_{kind}" for d in range(3) for kind in ("auc", "logloss")),
           *(f"task{t}_{scope}_{kind}" for t in range(2) for scope in ("macro", "pooled")
             for kind in ("auc", "logloss")))
COUNTS = tuple(f"{cell}_{kind}" for cell in CELLS for kind in ("n", "negative", "positives"))
STAGES = {"E1-3": (1, 3), "E4-9": (4, 9), "E10-25": (10, 25), "E26-50": (26, 50), "E50": (50, 50)}
CORE = ("P", "G", "D")
CANDIDATE_ORDER = ("P", "B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON member {key}")
        result[key] = value
    return result


def read_json(path):
    def reject(value):
        raise ValueError(f"Invalid JSON constant {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=reject)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def legacy_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exclusive_write(path, payload):
    """Durable same-directory atomic create without overwriting an existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        dirfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        Path(temp).unlink(missing_ok=True)


def private_path(path):
    path = Path(path).resolve()
    require(path.is_relative_to(PRIVATE.resolve()), f"Outside T1 private directory: {path}")
    return path


def metrics(values):
    result = {name: float(values[name]) for name in METRICS}
    result.update({name: int(values[name]) for name in COUNTS})
    require(all(math.isfinite(value) for value in result.values()), "Undefined evaluation metric")
    for cell in CELLS:
        require(0 <= result[f"{cell}_auc"] <= 1 and result[f"{cell}_logloss"] >= 0,
                f"Illegal metric: {cell}")
        require(result[f"{cell}_n"] == result[f"{cell}_positives"] + result[f"{cell}_negative"]
                and min(result[f"{cell}_positives"], result[f"{cell}_negative"]) > 0,
                f"Undefined population: {cell}")
    for kind in ("auc", "logloss"):
        macro = math.fsum(result[f"{cell}_{kind}"] for cell in CELLS) / 6
        require(abs(macro - result[f"macro_{kind}"]) <= 4 * math.ulp(macro), "Macro is not the six-cell mean")
    return result


def _csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def _historical_key(row):
    return row["profile"], row["arm_variant"], int(row["seed"])


def _wanted(key):
    profile, arm, seed = key
    return arm in REF_ARMS.get(profile, ()) and seed in SEEDS


def _identity(row, item, old_freeze):
    require(row["split"] == "validation" and row["test_access_count"] == "0", "Historical split differs")
    require(all(row[field] == item[field] for field in ("data_hash", "init_hash", "config_hash"))
            and row["validation_receipt_sha256"] == item["receipt_sha256"]
            and row["freeze_hash"] == old_freeze["freeze_hash"]
            and row["source_hash"] == old_freeze["source_hash"], "Historical trajectory identity differs")


def load_references():
    """Use only the pinned Validation table and freeze, preserving exact source precision."""
    require(sha_file(DESIGN) == DESIGN_SHA and sha_file(REFERENCE) == REFERENCE_SHA,
            "Approved design or reference manifest changed")
    reference = read_json(REFERENCE)
    precheck = read_json(PRECHECK)
    pins = precheck["verified_sources"]
    require(reference["main_sha"] == MAIN and precheck["main_sha"] == MAIN
            and reference["study_id"] == STUDY and precheck["status"] == "PASS"
            and pins["reference_manifest_sha256"] == REFERENCE_SHA, "Reference/preflight identity differs")
    freeze_path = VA_REPORT / "VALIDATION_SELECTION_FROZEN.json"
    table_root = VA_REPORT / "tables"
    table_manifest = table_root / "TABLE_MANIFEST.json"
    require(sha_file(freeze_path) == reference["read_only_dependencies"]["exp094_freeze_sha256"]
            == pins["exp094_freeze_file_sha256"]
            and sha_file(table_manifest) == reference["read_only_dependencies"]["exp094_table_manifest_sha256"]
            == pins["exp094_table_manifest_sha256"], "VA-HAT origin differs")
    tables = {row["filename"]: row for row in read_json(table_manifest)["tables"]}
    for name in ("roster.csv", "validation_selected.csv", "validation_epochs.csv", "trajectory_costs.csv", "train_dose.csv.gz"):
        require(sha_file(table_root / name) == tables[name]["sha256"] == pins["exp094_table_sha256"][name],
                f"Historical source hash differs: {name}")
    frozen = read_json(freeze_path)
    require(frozen["freeze_hash"] == pins["exp094_embedded_freeze_hash"]
            == legacy_digest({k: v for k, v in frozen.items() if k != "freeze_hash"})
            and frozen["split"] == "validation" and frozen["test_access_count"] == 0,
            "Historical Validation freeze differs")
    entries = {tuple(row["key"]): row for row in frozen["trajectories"] if _wanted(tuple(row["key"]))}
    configs = {}
    for row in _csv_rows(table_root / "roster.csv"):
        key = _historical_key(row)
        if key not in entries:
            continue
        require(key not in configs and row["status"] == "complete", f"Historical roster key differs: {key}")
        config = json.loads(row["config_json"])
        entry = entries[key]
        require(row["config_hash"] == entry["config_hash"] and digest(config) == entry["config_hash"]
                and row["data_hash"] == entry["data_hash"] == reference["read_only_data"]["data_hash"][DATASETS[key[0]]]
                and row["init_hash"] == entry["init_hash"] and config["epochs"] == 50
                and config["seed"] == key[2], f"Historical configuration differs: {key}")
        configs[key] = config
    endpoints = {}
    for row in _csv_rows(table_root / "validation_selected.csv"):
        key = _historical_key(row)
        if key not in entries or row["readout"] != "ema_fast":
            continue
        _identity(row, entries[key], frozen)
        endpoint = entries[key]["selected"]["ema_fast"]
        values = metrics(row)
        require(key not in endpoints and endpoint["metrics"] == values and endpoint["selected_epoch"] == int(row["selected_epoch"])
                and endpoint["selected_model_hash"] == row["selected_model_hash"] == row["model_hash"],
                f"Historical selected state differs: {key}")
        display = reference["reusable_exp094_baselines"][key[0]][key[1]]
        seed = str(key[2])
        display_ll = display["validation_per_seed_logloss"][seed]
        require(values["macro_auc"] == display["validation_per_seed_auc"][seed]
                and abs(values["macro_logloss"] - display_ll) <= math.ulp(display_ll)
                and endpoint["selected_epoch"] == display["validation_per_seed_epoch"][seed]
                and endpoint["selected_model_hash"] == display["validation_per_seed_model_hash"][seed],
                f"Supervisor reference differs: {key}")
        endpoints[key] = {"selected_epoch": endpoint["selected_epoch"],
                          "selected_model_hash": endpoint["selected_model_hash"], "metrics": values,
                          "evaluation_kernel": row["evaluation_kernel"]}
    curves = {key: [] for key in entries}
    for row in _csv_rows(table_root / "validation_epochs.csv"):
        key = _historical_key(row)
        if key not in entries or row["readout"] != "ema_fast":
            continue
        _identity(row, entries[key], frozen)
        curves[key].append({"epoch": int(row["epoch"]), "metrics": metrics(row),
                            "model_hash": row["model_hash"], "row_order_hash": row["row_order_hash"],
                            "evaluation_kernel": row["evaluation_kernel"], "epoch_sha256": row["epoch_sha256"],
                            "train": {name: float(row[name]) for name in ("train_supervised_loss", "train_consistency_loss",
                                       "train_total_loss", "lambda", "updates", "ema_fast_updates", "ema_teacher_updates")
                                      if row[name] != ""},
                            "costs": {name: float(row[name]) for name in ("train_seconds", "validation_seconds", "diagnostic_seconds", "wall_seconds")
                                      if row[name] != ""}})
    costs = {}
    for row in _csv_rows(table_root / "trajectory_costs.csv"):
        key = _historical_key(row)
        if key not in entries:
            continue
        costs[key] = {field: float(value) for field, value in row.items() if value and (field.startswith("peak_")
                      or field in ("wall_seconds_receipt", "train_seconds", "wall_seconds", "diagnostic_seconds",
                                   "validation_seconds", "updates", "optimizer_steps", "backward_calls", "ema_updates", "ema_fast_updates",
                                   "ema_teacher_updates", "saved_weights", "epochs", "attempt_count", "failed_attempts", "oom_attempts"))}
        require(costs[key]["saved_weights"] == 0 and costs[key]["epochs"] == 50, "Historical budget differs")
    dose = {key: [] for key in entries}
    for row in _csv_rows(table_root / "train_dose.csv.gz"):
        key = _historical_key(row)
        if key not in entries:
            continue
        _identity(row, entries[key], frozen)
        dose[key].append({field: row[field] for field in ("epoch", "d", "n", "clamped_count", "zero_count", "radius_mean",
                     "raw_grad_norm_mean", "relative_radius_mean", "relative_radius_bins", "mean_abs_adv_difference")})
    expected = {(profile, arm, seed) for profile in PROFILES for arm in REF_ARMS[profile] for seed in SEEDS}
    require(set(entries) == set(configs) == set(endpoints) == set(costs) == expected, "Missing historical references")
    references = {}
    for key, entry in entries.items():
        curve = sorted(curves[key], key=lambda row: row["epoch"])
        require([row["epoch"] for row in curve] == list(range(1, 51)), f"Historical curve incomplete: {key}")
        best = max(curve, key=lambda row: row["metrics"]["macro_auc"])
        selected = endpoints[key]
        require(best["epoch"] == selected["selected_epoch"] and best["model_hash"] == selected["selected_model_hash"]
                and best["metrics"] == selected["metrics"] and digest([row["row_order_hash"] for row in curve]) == entry["row_order_digest"],
                f"Historical peak or order differs: {key}")
        references[key] = {"profile": key[0], "arm": key[1], "seed": key[2], "origin": "EXP094_REUSED_VALIDATION",
                           "config": configs[key], "config_hash": entry["config_hash"], "data_hash": entry["data_hash"],
                           "init_hash": entry["init_hash"], "row_order_digest": entry["row_order_digest"],
                           "validation_receipt_sha256": entry["receipt_sha256"], "source_hash": frozen["source_hash"],
                           "freeze_hash": frozen["freeze_hash"], "selected": selected, "curve": curve,
                           "costs": costs[key], "dose": dose[key]}
    attrs = {d: {k: value for k, value in precheck["inputs"][d].items() if k in (
        "train_domain_rows", "validation_domain_rows", "train_positives", "validation_positives", "data_hash",
        "split_row_fingerprints", "features_sha256", "data_manifest_sha256")} for d in DATASETS.values()}
    published = {}
    for profile, dataset in DATASETS.items():
        name, row = max((item for item in reference["published_baselines"][dataset].items() if "validation_macro_auc_mean" in item[1]), key=lambda item: item[1]["validation_macro_auc_mean"])
        published[profile] = dict(name=name, macro_auc=row["validation_macro_auc_mean"], source=row["source"],
                                  scope="external_validation_mean_only")
    return references, attrs, published


def effect(values, lower_better=False):
    require(len(values) == len(SEEDS) and all(math.isfinite(x) for x in values), "Five finite paired differences required")
    mean = math.fsum(values) / 5
    sd = statistics.stdev(values)
    width = 2.7764451052 * sd / math.sqrt(5)
    wins = sum((v < 0) if lower_better else (v > 0) for v in values)
    ties = sum(v == 0 for v in values)
    return dict(by_seed=dict(zip(map(str, SEEDS), values)), mean=mean, sample_sd=sd, ci95=[mean-width, mean+width],
                wins=wins, ties=ties, losses=5-wins-ties, excluding_screen_seed_mean=math.fsum(values[1:])/4,
                excluding_screen_seed_wins=sum((v < 0) if lower_better else (v > 0) for v in values[1:]))


def compare(candidate, reference):
    require(set(candidate) == set(reference) == set(SEEDS), "Formal comparisons require the exact five paired seeds")
    values = {}
    for field in METRICS:
        values[field] = effect([candidate[seed]["selected"]["metrics"][field] - reference[seed]["selected"]["metrics"][field]
                                for seed in SEEDS], field.endswith("logloss"))
    return values


def same_epoch_comparison(candidate, reference):
    """Seed-level means within each chronological or candidate-peak-relative window."""
    stage_names = (*STAGES, "pre_peak", "peak_minus_1", "peak", "peak_plus_1", "post_peak")
    result = {}
    for name in stage_names:
        rows = {}
        for seed in SEEDS:
            peak = candidate[seed]["selected"]["selected_epoch"]
            if name in STAGES:
                lo, hi = STAGES[name]
            else:
                lo, hi = {"pre_peak": (1, peak-1), "peak_minus_1": (peak-1, peak-1), "peak": (peak, peak),
                          "peak_plus_1": (peak+1, peak+1), "post_peak": (peak+1, 50)}[name]
            epochs = list(range(max(1, lo), min(50, hi)+1))
            a, b = candidate[seed]["curve"], reference[seed]["curve"]
            rows[str(seed)] = ({field: math.fsum(a[e-1]["metrics"][field] - b[e-1]["metrics"][field] for e in epochs)/len(epochs)
                                for field in METRICS} if epochs else None)
        available = [row for row in rows.values() if row is not None]
        result[name] = {"by_seed": rows, "n_seeds": len(available), "mean": {field: math.fsum(row[field] for row in available)/len(available)
                       for field in METRICS} if available else None}
    return result


def choose_screen(arms):
    """Both complete screening runs are mandatory; exact tie-breaks follow the registration."""
    if set(arms) != {.25, 1.0}:
        return None
    return min(arms, key=lambda h: (-arms[h]["selected"]["metrics"]["macro_auc"],
                                   arms[h]["selected"]["metrics"]["macro_logloss"], h))


def complete(group):
    return set(group) == set(SEEDS)


def rank_arms(groups, order):
    result = []
    for arm in order:
        group = groups.get(arm, {})
        if complete(group):
            means = {field: math.fsum(group[seed]["selected"]["metrics"][field] for seed in SEEDS)/5
                     for field in METRICS}
            result.append(dict(arm=arm, means=means))
    return sorted(result, key=lambda row: (-row["means"]["macro_auc"], row["means"]["macro_logloss"], order.index(row["arm"])))


def gate(groups, profile, candidate):
    controls = ("G", "D") if candidate == "P" else ("GB",)
    names = (candidate, ANCHORS[profile], MATCHED_A5[profile], *controls)
    if not all(complete(groups.get(name, {})) for name in names):
        return {"status": "PENDING_COMPLETE_FIVE_SEED_MATRIX"}
    deltas = {ref: compare(groups[candidate], groups[ref]) for ref in names[1:]}
    base = deltas[ANCHORS[profile]]
    cell_guards = {cell: base[f"{cell}_auc"]["mean"] >= -.001 for cell in CELLS}
    sorting = base["macro_auc"]["mean"] >= .001 and base["macro_auc"]["wins"] >= 4 and all(cell_guards.values())
    action_evidence = {}
    for name in controls:
        action_evidence[name] = {
            str(seed): {"flippable": groups[name][seed]["action_diagnostics"]["flippable"],
                        "flipped": groups[name][seed]["action_diagnostics"]["flipped"]} for seed in SEEDS}
    identifiable = {name: any(row["flippable"] > 0 and row["flipped"] > 0 for row in evidence.values())
                    for name, evidence in action_evidence.items()}
    control_passes = {name: deltas[name]["macro_auc"]["mean"] > 0 and deltas[name]["macro_auc"]["wins"] >= 3
                      and identifiable[name] for name in controls}
    beats_a5 = deltas[MATCHED_A5[profile]]["macro_auc"]["mean"] > 0
    selection = all(control_passes.values()) and beats_a5
    return dict(status="PASS" if sorting and selection else "FAIL", sorting=sorting, selection=selection,
                cell_guards=cell_guards, beats_a5=beats_a5, control_passes=control_passes, identifiable=identifiable,
                action_evidence=action_evidence, comparisons=deltas)


def _logical(entry):
    return entry["phase"], entry["profile"], entry["arm"], float(entry["h"]), entry["signal"], int(entry["seed"])


def _attempt_key(logical, attempt):
    phase, profile, arm, h, signal, seed = logical
    return f"{phase}/{profile}/{arm}/h{h:g}/{signal}/s{seed}/attempt_{attempt}"


def _diagnostics(curve):
    names = ("action_slots", "eligible_slots", "changed_slots", "shuffle_eligible_slots", "total_slots",
             "changed_rows", "shuffle_eligible_rows", "single_eligible_rows")
    totals = {field: 0 for field in names}
    for row in curve[3:]:
        diag = row["train"]["diagnostics"]
        for field in names:
            value = diag[field]
            require(isinstance(value, (int, float)) and math.isfinite(value) and value == int(value) and value >= 0, f"Bad action count {field}")
            totals[field] += int(value)
    require(totals["total_slots"] > 0 and totals["action_slots"] <= totals["total_slots"], "Invalid active-period exposure")
    totals["activation_rate"] = totals["action_slots"] / totals["total_slots"]
    totals["flippable"] = totals["shuffle_eligible_slots"]
    totals["flipped"] = totals["changed_slots"]
    return totals


def stage_gate_diagnostics(curve):
    """Combine clean-evidence counts within each seed and phase, preserving support."""
    def divide(total, count):
        return total / count if count else None

    result = {}
    for stage, (start, end) in STAGES.items():
        records = [row["train"]["diagnostics"] for row in curve if start <= row["epoch"] <= end]
        gate_rows = [cell for record in records for cell in record["gate"]["cells"]]
        cell_groups = []
        for d in range(3):
            for t in range(2):
                by_action = []
                for action in (0, 1):
                    cells = [cell for cell in gate_rows if (cell["d"], cell["t"], cell["a"]) == (d,t,action)]
                    fields = ("samples", "positives", "negatives", "supported_samples", "supported_bce_diff_sum",
                              "supported_teacher_better", "supported_rank_pairs", "supported_rank_total",
                              "supported_rank_batch_sum", "supported_rank_batches", "rank_skipped_batches")
                    sums = {name: math.fsum(cell[name] for cell in cells) for name in fields}
                    by_action.append(dict(action=action, **sums,
                        supported_mean_bce_diff=divide(sums["supported_bce_diff_sum"], sums["supported_samples"]),
                        supported_teacher_better_frac=divide(sums["supported_teacher_better"], sums["supported_samples"]),
                        supported_rank_pair_weighted=divide(sums["supported_rank_total"], sums["supported_rank_pairs"]),
                        supported_rank_batch_mean=divide(sums["supported_rank_batch_sum"], sums["supported_rank_batches"])))
                comparable = all(row["supported_samples"] > 0 for row in by_action)
                difference = {}
                for name in ("supported_mean_bce_diff", "supported_teacher_better_frac", "supported_rank_pair_weighted", "supported_rank_batch_mean"):
                    left, right = (row[name] for row in by_action)
                    difference[name] = right-left if comparable and left is not None and right is not None else None
                cell_groups.append(dict(d=d, t=t, actions=by_action, supported_action_contrast=difference))
        slots = math.fsum(record["action_slots"] for record in records)
        total_slots = math.fsum(record["total_slots"] for record in records)
        result[stage] = dict(cells=cell_groups, action_slots=slots, total_slots=total_slots,
                             activation_rate=divide(slots, total_slots))
    return result


def load_attempts(roster):
    """Inspect registered T1 attempts only. Invalid completed receipts are fatal."""
    from . import selection

    completed = {}
    status_rows = []
    attempts = {}
    for key, entry in roster["entries"].items():
        logical = _logical(entry)
        require(key == entry["key"] == _attempt_key(logical, entry["attempt"]), f"Mismatched registered key {key}")
        require(logical[0] in ("screen", "formal") and logical[1] in PROFILES and logical[2] in (*CORE, "L", "T", "B", "GB")
                and logical[3] in (.25, 1.) and logical[4] in ("bce", "rank") and logical[5] in SEEDS,
                f"Unregistered configuration {key}")
        if logical[0] == "screen":
            require(logical[2] == "P" and logical[4] == "bce" and logical[5] == 2022, "Screening budget differs")
        path = private_path(entry["output"])
        require(path.is_relative_to(PRIVATE / "output"), f"Invalid attempt path {path}")
        attempts.setdefault(logical, []).append(entry)
        status = {"key": key, "entry": entry, "path": str(path)}
        if (path / "FAILED.json").exists():
            require(not (path / "COMPLETE.json").exists(), f"Both FAILED and COMPLETE markers: {key}")
            status.update(status="FAILED", detail=read_json(path / "FAILED.json"))
        elif not (path / "COMPLETE.json").exists():
            status.update(status="INCOMPLETE" if path.exists() else "REGISTERED")
        else:
            receipt = selection.validate_completed(entry, roster)
            curve = selection.load_epochs(entry)
            require(len(curve) == 50 and [row["epoch"] for row in curve] == list(range(1, 51)), "Complete curve must have 50 epochs")
            selected_metrics = metrics(receipt["metrics"])
            compact_curve = []
            for row in curve:
                fast = row["evaluations"]["ema_fast"]
                compact_curve.append({"epoch": row["epoch"], "metrics": metrics(fast), "model_hash": fast["model_hash"],
                                      "evaluation_kernel": row["evaluation_kernel"], "train": row["train"],
                                      "resources": row.get("resources", {}), "evaluations": row["evaluations"],
                                      "validation_seconds": row.get("validation_seconds"), "wall_seconds": row.get("wall_seconds")})
            best = max(compact_curve, key=lambda row: row["metrics"]["macro_auc"])
            require(receipt["selected_epoch"] == best["epoch"] and receipt["selected_model_hash"] == best["model_hash"]
                    and selected_metrics == best["metrics"] and best["evaluation_kernel"] == receipt["evaluation_kernel"]
                    and receipt["test_access_count"] == 0 and receipt["saved_weights"] == 0,
                    f"Selected peak or access identity differs: {key}")
            require(not entry.get("superseded_by"), f"Successful attempt superseded: {key}")
            require(logical not in completed, f"Multiple successful attempts for one logical configuration: {key}")
            attempt = {"entry": entry, "profile": entry["profile"], "arm": entry["arm"], "seed": entry["seed"],
                       "origin": "PROMOTED_SCREEN" if entry.get("promoted_from") else "NEW_VALIDATION",
                       "receipt": receipt, "receipt_sha256": sha_file(path / "validation_selected.json"),
                       "selected": {"selected_epoch": receipt["selected_epoch"], "selected_model_hash": receipt["selected_model_hash"],
                                    "evaluation_kernel": receipt["evaluation_kernel"], "metrics": selected_metrics},
                       "curve": compact_curve, "action_diagnostics": _diagnostics(compact_curve),
                       "stage_gate_diagnostics": stage_gate_diagnostics(compact_curve),
                       "costs": read_json(path / "costs.json")}
            completed[logical] = attempt
            status.update(status="COMPLETE", receipt_sha256=attempt["receipt_sha256"])
        status_rows.append(status)
    return completed, attempts, status_rows


def prior_failure_ledger(roster):
    """Preserve authenticated pre-result repair attempts without counting obsolete keys as results."""
    from . import selection

    ledger = []
    for path, prior, recovery in selection.prior_rosters(roster):
        for key, entry in prior["entries"].items():
            output = private_path(entry["output"])
            status = "FAILED" if (output / "FAILED.json").exists() else "PREDECESSOR_INCOMPLETE" if output.exists() else "PREDECESSOR_UNSTARTED"
            ledger.append(dict(key=key, entry=entry, path=str(output), status=status, prior_roster=str(path),
                prior_roster_sha256=recovery["prior_roster_sha256"], prior_source_hash=prior["source_hash"],
                detail=read_json(output / "FAILED.json") if status == "FAILED" else recovery["reason"]))
    return ledger


def remaining_item(logical, attempts, completed, *, source=None, promotion=None):
    if logical in completed:
        return None
    registered = sorted(attempts.get(logical, []), key=lambda item: item["attempt"])
    previous = registered[-1] if registered else None
    attempt = 1 if previous is None else previous["attempt"]
    action = "REGISTER"
    if previous:
        path = Path(previous["output"])
        if (path / "FAILED.json").exists():
            attempt = max(row["attempt"] for entries in attempts.values() for row in entries
                          if (row["phase"], row["profile"], row["arm"], row["seed"]) == (logical[0], logical[1], logical[2], logical[5])) + 1
            action = "RETRY_ORIGINAL_CONFIG"
        elif path.exists():
            action = "CHECK_INCOMPLETE_ATTEMPT"
        else:
            action = "RUN_REGISTERED"
    elif promotion:
        attempt = int(promotion.rsplit("attempt_", 1)[1])
        action = "PROMOTE_IF_IDENTICAL"
    phase, profile, arm, h, signal, seed = logical
    return dict(key=_attempt_key(logical, attempt), phase=phase, profile=profile, arm=arm, h=h, signal=signal,
                seed=seed, attempt=attempt, status=action, source_key=source, promoted_from=promotion)


def _branch(groups, gates, half_lives, budget, roster_sha):
    core_count = sum(len(groups[p].get(arm, {})) for p in PROFILES for arm in CORE)
    base = dict(status="PENDING", choice=None, signal=None, arms=[], formal_budget=budget, half_lives=half_lives,
                gates=gates, core_completed=core_count, roster_sha256=roster_sha)
    if core_count != 30 or any(gates[p]["status"] not in ("PASS", "FAIL") for p in PROFILES):
        return base
    if all(gates[p]["status"] == "PASS" for p in PROFILES):
        base.update(status="READY", choice="PASS", signal="bce", arms=["L", "T"][:(budget-30)//10])
    else:
        rates = {p: [groups[p]["P"][seed]["action_diagnostics"]["activation_rate"] for seed in SEEDS] for p in PROFILES}
        near_constant = {p: sum(rate < .01 for rate in rates[p]) >= 4 or sum(rate > .99 for rate in rates[p]) >= 4 for p in PROFILES}
        base.update(status="READY", choice="PIVOT", signal="rank" if any(near_constant.values()) else "bce",
                    activation_rates=rates, near_constant=near_constant, arms=["B", "GB"][:(budget-30)//10])
    return base


def build_summary(roster_path, budget):
    require(budget in (30, 40, 50), "Budget must be an authorized complete-arm count")
    roster_path = private_path(roster_path)
    roster_hash = sha_file(roster_path)
    from . import selection
    roster = selection.load_roster(roster_path)
    require(roster["formal_budget"] == budget, "Requested budget differs from roster authorization")
    require(roster["study_id"] == STUDY and roster["track_id"] == TRACK and roster["protocol_version"] == PROTOCOL
            and roster["design_sha256"] == DESIGN_SHA, "Roster identity differs")
    references, attributes, published = load_references()
    completed, attempts, ledger = load_attempts(roster)
    ledger.extend(prior_failure_ledger(roster))
    screens = {p: {} for p in PROFILES}
    groups = {p: {} for p in PROFILES}
    remaining = []
    for profile, arm, seed in references:
        groups[profile].setdefault(arm, {})[seed] = references[profile, arm, seed]
    screen_report = {}
    half_lives = {}
    for profile in PROFILES:
        for h in (.25, 1.):
            logical = ("screen", profile, "P", h, "bce", 2022)
            if logical in completed:
                screens[profile][h] = completed[logical]
            else:
                remaining.append(remaining_item(logical, attempts, completed))
        selected_h = choose_screen(screens[profile])
        half_lives[profile] = selected_h
        screen_report[profile] = dict(completed=[screens[profile][h] for h in sorted(screens[profile])],
                                      selected_h=selected_h, screen_runs=len(screens[profile]), planned_screen_runs=2, screening_cap=12,
                                      registered_screen_points=sum(key[:2] == ("screen", profile) for key in attempts),
                                      disposition="SCREEN_COMPLETE" if selected_h else "SCREEN_INCOMPLETE")
    for logical, attempt in completed.items():
        phase, profile, arm, h, signal, seed = logical
        if phase != "formal":
            continue
        require(h == half_lives[profile], f"Formal arm has unselected half-life: {logical}")
        require(arm in ("B", "GB") or signal == "bce", f"Invalid signal for {logical}")
        group = groups[profile].setdefault(arm, {})
        require(seed not in group, f"Duplicate formal seed {logical}")
        group[seed] = attempt
    conditional_after_screen = {}
    for profile in PROFILES:
        h = half_lives[profile]
        if h is None:
            require(not any(key[0] == "formal" and key[1] == profile for key in attempts), "Registered formal arm before screening")
            conditional_after_screen[profile] = []
            for possible_h in (.25, 1.):
                screen_logical = ("screen", profile, "P", possible_h, "bce", 2022)
                promotion = (completed[screen_logical]["entry"]["key"] if screen_logical in completed else
                             remaining_item(screen_logical, attempts, completed)["key"])
                pending = []
                for seed in SEEDS:
                    parent = ("formal", profile, "P", possible_h, "bce", seed)
                    p_item = remaining_item(parent, attempts, completed, promotion=promotion if seed == 2022 else None)
                    pending.append(p_item)
                    for arm in ("G", "D"):
                        item = remaining_item(("formal", profile, arm, possible_h, "bce", seed), attempts, completed,
                                              source=p_item["key"])
                        item["depends_on_source_completion"] = True
                        pending.append(item)
                conditional_after_screen[profile].append(dict(if_selected_h=possible_h, status="CONDITIONAL_NOT_REGISTERED",
                                                               core_targets=pending))
            continue
        for arm in CORE:
            for seed in SEEDS:
                logical = ("formal", profile, arm, h, "bce", seed)
                parent = ("formal", profile, "P", h, "bce", seed)
                source = None
                if arm != "P":
                    source = (completed[parent]["entry"]["key"] if parent in completed else
                              remaining_item(parent, attempts, completed,
                                             promotion=screens[profile][h]["entry"]["key"] if seed == 2022 else None)["key"])
                promotion = screens[profile][h]["entry"]["key"] if arm == "P" and seed == 2022 else None
                item = remaining_item(logical, attempts, completed, source=source, promotion=promotion)
                if item:
                    item["depends_on_source_completion"] = bool(source and parent not in completed)
                    remaining.append(item)
    gates = {profile: gate(groups[profile], profile, "P") for profile in PROFILES}
    branch = _branch(groups, gates, half_lives, budget, roster_hash)
    for logical in attempts:
        phase, profile, arm, h, signal, seed = logical
        if phase == "formal" and arm not in CORE:
            require(branch["status"] == "READY" and arm in branch["arms"] and h == half_lives[profile]
                    and signal == branch["signal"], f"Unpermitted formal branch registration: {logical}")
    for arm in branch["arms"]:
        for profile in PROFILES:
            h, signal = half_lives[profile], branch["signal"]
            for seed in SEEDS:
                logical = ("formal", profile, arm, h, signal, seed)
                parent = ("formal", profile, "B", h, signal, seed) if arm == "GB" else ("formal", profile, "P", h, "bce", seed)
                source = None if arm == "B" else completed[parent]["entry"]["key"] if parent in completed else remaining_item(parent, attempts, completed)["key"]
                item = remaining_item(logical, attempts, completed, source=source)
                if item:
                    item["depends_on_source_completion"] = bool(source and parent not in completed)
                    remaining.append(item)
    profile_report = {}
    for profile in PROFILES:
        group = groups[profile]
        comparisons, aligned = {}, {}
        for arm in (*CORE, "L", "T", "B", "GB"):
            if not complete(group.get(arm, {})):
                continue
            refs = (ANCHORS[profile], MATCHED_A5[profile], "A0_BASE", *CORE, "L", "T", "B", "GB")
            comparisons[arm] = {ref: compare(group[arm], group[ref]) for ref in refs if ref != arm and complete(group.get(ref, {}))}
            aligned[arm] = {ref: same_epoch_comparison(group[arm], group[ref]) for ref in comparisons[arm]}
        ranking = rank_arms(group, CANDIDATE_ORDER)
        best_alternatives = {}
        for row in ranking:
            arm = row["arm"]
            alternatives = rank_arms(group, (ANCHORS[profile], MATCHED_A5[profile], *(("G", "D") if arm == "P" else ("GB",))))
            strongest = alternatives[0]["arm"]
            best_alternatives[arm] = dict(arm=strongest, comparisons=compare(group[arm], group[strongest]),
                                          external_published_mean_delta=row["means"]["macro_auc"] - published[profile]["macro_auc"])
        group_output = {arm: [seed_map[seed] for seed in sorted(seed_map)] for arm, seed_map in group.items()}
        historical_comparisons = {f"A5_{variant}-A2_{variant}": compare(group[f"A5_{variant}"], group[f"A2_{variant}"])
                                  for variant in ("BASE", "LAM_UP")}
        paired_available = {}
        for arm in (*CORE, "L", "T", "B", "GB"):
            if not group.get(arm) or complete(group[arm]):
                continue
            paired_available[arm] = {ref: [dict(seed=seed, **{field: item["selected"]["metrics"][field]
                - group[ref][seed]["selected"]["metrics"][field] for field in METRICS})
                for seed, item in sorted(group[arm].items()) if seed in group[ref]]
                for ref in (ANCHORS[profile], MATCHED_A5[profile], "A0_BASE")}
        population = attributes[DATASETS[profile]]
        population_cells = []
        for split in ("train", "validation"):
            if f"{split}_domain_rows" not in population:
                continue
            counts = population[f"{split}_domain_rows"]
            positives = population[f"{split}_positives"]
            for d in range(3):
                for t in range(2):
                    cell = f"d{d}t{t}"
                    row = dict(split=split, d=d, t=t, n=counts[d], positives=positives[d][t],
                               negatives=counts[d]-positives[d][t], prevalence=positives[d][t]/counts[d],
                               traffic_weight=counts[d]/(2*sum(counts)))
                    if split == "validation":
                        row["A0_by_seed"] = {str(seed): {kind: group["A0_BASE"][seed]["selected"]["metrics"][f"{cell}_{kind}"]
                            for kind in ("auc", "logloss")} for seed in SEEDS}
                    population_cells.append(row)
        profile_report[profile] = dict(arms=group_output, candidate_ranking=ranking, population_cells=population_cells,
            historical_comparisons=historical_comparisons, incomplete_seed_deltas_descriptive_only=paired_available,
            control_ranking=rank_arms(group, (ANCHORS[profile], MATCHED_A5[profile], "G", "D", "L", "T", "GB")),
            comparisons=comparisons, same_epoch_comparisons=aligned, main_gate=gates[profile], fallback_gate=gate(group, profile, "B"),
            strongest_simple=best_alternatives, published_reference=published[profile], population=attributes[DATASETS[profile]])
    formal_count = sum(logical[0] == "formal" for logical in completed)
    require(formal_count <= budget, "Formal budget exceeded")
    require(sha_file(roster_path) == roster_hash, "Roster changed during aggregation")
    screen_count = sum(logical[0] == "screen" for logical in completed)
    promotion_count = sum(logical[0] == "formal" and bool(row["entry"].get("promoted_from")) for logical, row in completed.items())
    return dict(study_id=STUDY, track_id=TRACK, protocol_version=PROTOCOL, design_sha256=DESIGN_SHA,
                main_sha=MAIN, split="validation", saved_weights=0, test_access_count=0, roster=str(roster_path),
                roster_sha256=roster_hash, status="COMPLETE" if not remaining and formal_count == budget and branch["status"] == "READY"
                else "INCOMPLETE_STAGE2", counts=dict(formal_complete=formal_count, formal_budget=budget, screen_complete=screen_count,
                    screen_promotions=promotion_count, unique_new_complete=screen_count+formal_count-promotion_count,
                    failed_attempts=sum(row["status"] == "FAILED" for row in ledger)),
                screens=screen_report, profiles=profile_report, branch=branch, remaining_roster=remaining,
                conditional_after_screen=conditional_after_screen, attempt_ledger=ledger, source_pins={"reference_sha256": REFERENCE_SHA, "preflight_sha256": sha_file(PRECHECK),
                                                  "exp094_validation_freeze_sha256": sha_file(VA_REPORT / "VALIDATION_SELECTION_FROZEN.json")})


def branch_decision(roster_path, budget):
    return build_summary(roster_path, budget)["branch"]


def write_csv(path, rows):
    import io

    if not rows:
        return None
    columns = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: canonical(value).decode() if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
    exclusive_write(path, buffer.getvalue().encode("utf-8"))
    return dict(filename=path.name, columns=columns, rows=len(rows), sha256=sha_file(path))


def write_tables(summary, directory):
    tables = {"validation_selected": [], "validation_epochs": [], "diagnostics": [], "stage_gate_diagnostics": [], "costs": [], "historical_dose": [], "population_cells": [],
              "paired_seed": [], "paired_summary": [], "stages": [], "roster": summary["attempt_ledger"],
              "remaining_roster": summary["remaining_roster"],
              "failures": [row for row in summary["attempt_ledger"] if row["status"] in ("FAILED", "PREDECESSOR_INCOMPLETE")]}
    for profile, view in summary["profiles"].items():
        tables["population_cells"].extend(dict(profile=profile, **row) for row in view["population_cells"])
        for arm, attempts in {**view["arms"], **{f"screen_{row['entry']['h']:g}": [row]
                       for row in summary["screens"][profile]["completed"]}}.items():
            for attempt in attempts:
                identity = dict(profile=profile, arm=arm, seed=attempt["seed"], origin=attempt["origin"])
                endpoint = attempt["selected"]
                tables["validation_selected"].append({**identity, **endpoint["metrics"], **{k:v for k,v in endpoint.items() if k != "metrics"}})
                tables["costs"].append({**identity, **attempt["costs"]})
                tables["historical_dose"].extend({**identity, **row} for row in attempt.get("dose", []))
                tables["stage_gate_diagnostics"].extend({**identity, "stage": stage, **value}
                                                       for stage, value in attempt.get("stage_gate_diagnostics", {}).items())
                for epoch in attempt["curve"]:
                    tables["validation_epochs"].append({**identity, **epoch["metrics"], "epoch":epoch["epoch"],
                                  "model_hash":epoch["model_hash"], "evaluation_kernel":epoch["evaluation_kernel"]})
                    if "diagnostics" in epoch["train"]:
                        tables["diagnostics"].append({**identity, "epoch": epoch["epoch"], **epoch["train"]["diagnostics"]})
        
        for label, effects in view["historical_comparisons"].items():
            arm, ref = label.split("-")
            for name, value in effects.items():
                identity = dict(profile=profile, candidate=arm, reference=ref, metric=name, origin="EXP094_REUSED_VALIDATION")
                tables["paired_summary"].append({**identity, **{k:v for k,v in value.items() if k != "by_seed"}})
                tables["paired_seed"].extend({**identity, "seed": seed, "delta": delta} for seed, delta in value["by_seed"].items())
        for arm, controls in view["comparisons"].items():
            for ref, effects in controls.items():
                for name, value in effects.items():
                    identity = dict(profile=profile, candidate=arm, reference=ref, metric=name)
                    tables["paired_summary"].append({**identity, **{k:v for k,v in value.items() if k != "by_seed"}})
                    tables["paired_seed"].extend({**identity, "seed": seed, "delta": delta} for seed, delta in value["by_seed"].items())
        for arm, refs in view["same_epoch_comparisons"].items():
            for ref, stages in refs.items():
                for stage, row in stages.items():
                    tables["stages"].append(dict(profile=profile, arm=arm, reference=ref, stage=stage, **row))
    manifest = [item for name, rows in tables.items() if (item := write_csv(directory / f"{name}.csv", rows))]
    exclusive_write(directory / "TABLE_MANIFEST.json", canonical({"tables": manifest}))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=PRIVATE / "output/roster.json")
    parser.add_argument("--output", type=Path, default=PRIVATE / "output/stage2a_summary.json")
    parser.add_argument("--budget", type=int, choices=(30, 40, 50), required=True)
    args = parser.parse_args(argv)
    out = private_path(args.output)
    require(not out.exists(), f"Summary already exists: {out}")
    summary = build_summary(args.roster, args.budget)
    directory = PRIVATE / "output/tables" / out.stem
    require(not directory.exists(), f"Summary table directory already exists: {directory}")
    summary["tables"] = write_tables(summary, directory)
    summary["table_directory"] = str(directory)
    exclusive_write(out, canonical(summary))
    print(out)


if __name__ == "__main__":
    main()
