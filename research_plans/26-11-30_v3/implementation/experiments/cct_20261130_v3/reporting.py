"""Validation table exports, registered numerical gates and authorized Test entry."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import time

from experiments.conditional_history_shared_update_20261122.protocol import append, read, sha, write

from .protocol import (COMPETITIVE_CANDIDATES, DEV_SEEDS, EXCLUDED_DEFENSIVE_ARMS, FORMAL_SEEDS, M3OE, STUDY,
                       RunSpec, digest, execution_id, execution_source, load_plan)
from .runner import complete_run, journal_for
from .selection import _freeze, _open_freeze, _optional, physical_job, read_roster
from .state import lock

CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
MAIN = frozenset(("B00", "B01", "B02", *(f"C{i:02d}" for i in range(8))))
TABLE_KEYS = ("study_id", "experiment_id", "method_id", "role", "dataset", "seed", "backbone", "readout", "split",
              "source_status", "run_id", "alias_of", "config_hash", "source_hash", "data_hash", "model_hash",
              "selected_epoch", "selected_global_step", "selection_metric", "selection_value", "macro_auc",
              "macro_logloss", "traffic_auc", "traffic_logloss", "pooled_task_mean_auc", "pooled_logloss",
              "test_authorization_id", "alpha_pair", "lambda_cct", "beta_h", "rho_ridge", "gamma",
              "search_shape_hash", "baseline_name", "baseline_config_hash", "baseline_config_json",
              "baseline_official_repository", "baseline_official_commit", "baseline_runtime_repository",
              "baseline_runtime_commit", "baseline_source_lock_hash")


def _table(path, rows, columns=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys((*columns, *(name for row in rows for name in row)))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(keys), restval="NA")
        writer.writeheader()
        writer.writerows(rows)


def _identity(job, readout, selected, *, experiment_id=None, split="validation", authorization=None):
    spec = job["spec"]
    donor = job["physical_spec"]
    alias = donor["slot_id"] if spec["slot_id"] != donor["slot_id"] else None
    config = spec["config"]
    shape = {key: config.get(key) for key in ("alpha_pair", "K", "M", "beta_h", "rho_ridge", "gamma",
                                               "projection_salt", "aggregation", "gaussian", "augmented_margin")}
    row = dict(study_id=STUDY, experiment_id=experiment_id, method_id=spec["method_id"], role=spec["role"],
                dataset=spec["dataset"], seed=spec["seed"], backbone=spec["config"]["backbone"],
                readout=readout, split=split, source_status="REUSED_EXACT" if alias else "COMPLETE_VALIDATION",
                run_id=spec["run_id"], alias_of=alias, config_hash=spec["config_hash"],
                source_hash=spec["source_hash"], data_hash=spec["data_hash"], model_hash=selected["model_hash"],
                selected_epoch=selected["selected_epoch"], selected_global_step=selected["selected_global_step"],
                selection_metric="six_cell_macro_auc", selection_value=selected["macro_auc"],
                test_authorization_id=authorization, alpha_pair=config.get("alpha_pair"),
                lambda_cct=config.get("lambda_cct"), beta_h=config.get("beta_h"),
                rho_ridge=config.get("rho_ridge"), gamma=config.get("gamma"),
                search_shape_hash=digest(shape))
    if spec["method_id"] in ("B01", "B02") and config.get("baseline_config"):
        from .baselines.sources import source_lock

        lock = source_lock()
        baseline = config["baseline_config"]
        name = baseline["name"]
        official_repository = "XuHwang/HyperGate" if name == "HyperGate" else "ChaohuaYang/AutoIFS"
        official = lock["official_refs"][official_repository]
        runtime = lock["upstream"]["recstudio" if name == "HyperGate" else "autoifs"]
        row.update(baseline_name=name, baseline_config_hash=digest(baseline),
                   baseline_config_json=json.dumps(baseline, sort_keys=True, separators=(",", ":")),
                   baseline_official_repository=official_repository,
                   baseline_official_commit=official["commit"],
                   baseline_runtime_repository=runtime["repository"], baseline_runtime_commit=runtime["commit"],
                   baseline_source_lock_hash=digest(lock))
    return row


def _cell_tables(selected, identity):
    for d in range(3):
        for t in range(2):
            key = f"d{d}t{t}"
            count, positives = selected[f"{key}_count"], selected[f"{key}_positive"]
            yield dict(identity, domain_id=d, task_id=t, count=count, positive_count=positives,
                       positive_rate=positives / count, auc=selected[f"{key}_auc"], logloss=selected[f"{key}_logloss"])


def _summary(values):
    n = len(values)
    if n != len(FORMAL_SEEDS):
        return dict(n=n, status="INCOMPLETE")
    avg, sd = mean(values), stdev(values)
    margin = 2.776445 * sd / n ** .5
    return dict(n=n, mean=avg, sd_ddof1=sd, ci95_lower=avg - margin, ci95_upper=avg + margin,
                n_positive=sum(v > 0 for v in values), n_negative=sum(v < 0 for v in values),
                n_tie=sum(v == 0 for v in values), status="COMPLETE")


def _classify(auc, cell, threshold):
    if auc["status"] == "INCOMPLETE":
        return "INCOMPLETE"
    if min(stat["mean"] for stat in cell.values()) < -.001:
        return "SIX_CELL_PROTECTION_FAILED"
    if auc["n_positive"] >= 4:
        if auc["mean"] >= threshold:
            return "THRESHOLD_MET"
        if auc["mean"] > 0:
            return "STABLE_SMALL_GAIN"
    return "UNSTABLE_OR_SMALL"


def _comparisons(matrix):
    primary = (*matrix["core"], *matrix["conditional"])
    role_index = {arm["id"]: arm["role"] for arm in primary}
    for arm in primary:
        if arm["id"] in EXCLUDED_DEFENSIVE_ARMS or arm["id"] in ("B01", "B02"):
            continue
        for ref in arm.get("matched_references", ()):
            if ref in EXCLUDED_DEFENSIVE_ARMS:
                continue
            ref_role = "published" if ref in ("B00", "B01", "B02") else role_index.get(ref, "matched")
            yield arm["id"], arm["role"], ref, ref_role
    for arm in matrix.get("competitive", ()):
        method = arm["method_id"]
        if method not in COMPETITIVE_CANDIDATES:
            continue
        yield method, "competitive", "C05", "matched"
        if method != "C05" and method in role_index:
            yield method, "competitive", method, role_index[method]
    for method, reference in (("C05", "M03"), ("C05", "M04"), ("M03", "M04")):
        yield method, "competitive", reference, "competitive"


def _subset_summary(rows, seed_set):
    group = [row for row in rows if row["seed"] in seed_set]
    values = [row["delta_macro_auc"] for row in group]
    complete = {row["seed"] for row in group} == set(seed_set)
    avg = mean(values) if complete else None
    return dict(n=len(values), mean_delta=avg,
                direction="INCOMPLETE" if not complete else "POSITIVE" if avg > 0 else "NEGATIVE" if avg < 0
                else "TIE", n_positive=sum(v > 0 for v in values), n_negative=sum(v < 0 for v in values),
                n_tie=sum(v == 0 for v in values), status="COMPLETE" if complete else "INCOMPLETE")


def _paired_comparison(comparison, method, reference, scores, datasets, *, split, family_id=None):
    rows, summaries = [], []
    left_key = (method["method_id"], method["role"], method["readout"])
    right_key = (reference["method_id"], reference["role"], reference["readout"])
    if left_key == right_key:
        raise ValueError("A paired comparison cannot compare an endpoint with itself")
    for dataset in datasets:
        group = []
        for seed in FORMAL_SEEDS:
            a = scores.get((dataset, method["method_id"], method["role"], seed, method["readout"]))
            b = scores.get((dataset, reference["method_id"], reference["role"], seed, reference["readout"]))
            if a is None or b is None:
                continue
            values = {metric: a[metric] - b[metric] for metric in
                      ("macro_auc", "macro_logloss", *(f"{cell}_auc" for cell in CELLS))}
            row = dict(comparison_id=comparison, method_id=method["method_id"],
                       reference_id=reference["method_id"], role=method["role"],
                       reference_role=reference["role"], dataset=dataset, seed=seed,
                       seed_use="DEVELOPMENT_REUSED" if seed in DEV_SEEDS else "FORMAL_HOLDOUT",
                       auc_delta_direction="POSITIVE" if values["macro_auc"] > 0 else
                       "NEGATIVE" if values["macro_auc"] < 0 else "TIE",
                       logloss_delta_direction="POSITIVE" if values["macro_logloss"] > 0 else
                       "NEGATIVE" if values["macro_logloss"] < 0 else "TIE",
                       readout_method=method["readout"], readout_reference=reference["readout"],
                       method_run_id=a["run_id"], reference_run_id=b["run_id"], split=split,
                       selected_epoch_method=a["selected_epoch"], selected_epoch_reference=b["selected_epoch"],
                       lambda_method=a.get("lambda_cct"), lambda_reference=b.get("lambda_cct"),
                       strength_delta=(a["lambda_cct"] - b["lambda_cct"]
                                       if a.get("lambda_cct") is not None
                                       and b.get("lambda_cct") is not None else None),
                       shape_hash_method=a.get("search_shape_hash"),
                       shape_hash_reference=b.get("search_shape_hash"),
                       fixed_shape_match=(a.get("search_shape_hash") == b.get("search_shape_hash")
                                          if method["role"] == "competitive"
                                          and reference["role"] == "competitive" else None),
                       **{f"delta_{metric}": value for metric, value in values.items()},
                       all_cells_protected=all(values[f"{cell}_auc"] >= -.001 for cell in CELLS))
            if family_id is not None:
                row["family_id"] = family_id
            rows.append(row)
            group.append(row)
        auc = _summary([row["delta_macro_auc"] for row in group])
        ll = _summary([row["delta_macro_logloss"] for row in group])
        cell = {name: _summary([row[f"delta_{name}_auc"] for row in group]) for name in CELLS}
        development = _subset_summary(group, DEV_SEEDS)
        holdout_seeds = tuple(seed for seed in FORMAL_SEEDS if seed not in DEV_SEEDS)
        holdout = _subset_summary(group, holdout_seeds)
        threshold = .003 if reference["method_id"] in ("B00", "B01", "B02") else (
            .002 if method["method_id"] == "C05" else .001)
        summary = dict(comparison_id=comparison, method_id=method["method_id"],
                       reference_id=reference["method_id"], role=method["role"],
                       reference_role=reference["role"], dataset=dataset,
                       readout_method=method["readout"], readout_reference=reference["readout"],
                       **auc, **{f"logloss_{key}": value for key, value in ll.items()},
                       **{f"{name}_{key}": value for name, stat in cell.items() for key, value in stat.items()},
                       development_seeds=",".join(map(str, DEV_SEEDS)),
                       development_reused_mean_delta=development["mean_delta"],
                       development_reused_direction=development["direction"],
                       development_reused_n=development["n"],
                       development_reused_n_positive=development["n_positive"],
                       development_reused_n_negative=development["n_negative"],
                       development_reused_n_tie=development["n_tie"],
                       formal_holdout_seeds=",".join(map(str, holdout_seeds)),
                       formal_holdout_mean_delta=holdout["mean_delta"],
                       formal_holdout_direction=holdout["direction"], formal_holdout_n=holdout["n"],
                       formal_holdout_n_positive=holdout["n_positive"],
                       formal_holdout_n_negative=holdout["n_negative"],
                       formal_holdout_n_tie=holdout["n_tie"],
                       formal_holdout_status=holdout["status"],
                       fixed_shape_match=(all(row["fixed_shape_match"] is True for row in group)
                                          if method["role"] == "competitive"
                                          and reference["role"] == "competitive"
                                          and len(group) == len(FORMAL_SEEDS) else None),
                       lambda_method=group[0]["lambda_method"] if group else None,
                       lambda_reference=group[0]["lambda_reference"] if group else None,
                       strength_delta=group[0]["strength_delta"] if group else None,
                       shape_hash_method=group[0]["shape_hash_method"] if group else None,
                       shape_hash_reference=group[0]["shape_hash_reference"] if group else None,
                       missing_seeds=",".join(str(seed) for seed in FORMAL_SEEDS
                                               if seed not in {row["seed"] for row in group}),
                       minimum_cell_mean_delta=min((value["mean"] for value in cell.values()), default=None)
                       if len(group) == len(FORMAL_SEEDS) else None,
                       threshold_used=threshold, decision_status=_classify(auc, cell, threshold))
        if family_id is not None:
            summary["family_id"] = family_id
        summaries.append(summary)
    return rows, summaries


def _paired(matrix, scores, datasets):
    rows, summaries = [], []
    for method_id, role, reference_id, reference_role in _comparisons(matrix):
        readouts = (("online", "online"),) if method_id in ("B01", "B02") else (
            ("online", "online"),
            ("fixed_ema", "online" if reference_id in ("B00", "B01", "B02") else "fixed_ema"))
        for left_readout, right_readout in readouts:
            method = dict(method_id=method_id, role=role, readout=left_readout)
            reference = dict(method_id=reference_id, role=reference_role, readout=right_readout)
            comparison = (f"{method_id}:{role}:{left_readout}-vs-"
                          f"{reference_id}:{reference_role}:{right_readout}")
            paired, summary = _paired_comparison(comparison, method, reference, scores, datasets,
                                                 split="validation")
            rows.extend(paired)
            summaries.extend(summary)
    return rows, summaries


def _paired_families(families, scores, datasets):
    rows, summaries = [], []
    for family in families:
        for reference in family["references"]:
            method = family["method"]
            comparison = (f"{family['family_id']}:{method['method_id']}:{method['role']}:{method['readout']}-vs-"
                          f"{reference['method_id']}:{reference['role']}:{reference['readout']}")
            paired, summary = _paired_comparison(comparison, method, reference, scores, datasets,
                                                 split="test", family_id=family["family_id"])
            rows.extend(paired)
            summaries.extend(summary)
    return rows, summaries


def _factorials(matrix, scores, datasets):
    rows, summaries = [], []
    for factor in matrix["factorials"]:
        family = factor["id"]
        arms = dict(zip(((0, 0), (1, 0), (0, 1), (1, 1)), factor["training_arms"], strict=True))
        for dataset in datasets:
            group = {}
            for seed in FORMAL_SEEDS:
                all_values = {(g, c, e): scores.get((dataset, arms[g, c], "matched", seed, readout))
                              for g, c in arms for e, readout in enumerate(factor["readouts"])}
                if any(value is None for value in all_values.values()):
                    continue
                for metric in ("macro_auc", "macro_logloss"):
                    values = {key: row[metric] for key, row in all_values.items()}
                    gc = [values[1, 1, e] - values[1, 0, e] - values[0, 1, e] + values[0, 0, e]
                          for e in (0, 1)]
                    ce = [values[g, 1, 1] - values[g, 1, 0] - values[g, 0, 1] + values[g, 0, 0]
                          for g in (0, 1)]
                    ge = [values[1, c, 1] - values[1, c, 0] - values[0, c, 1] + values[0, c, 0]
                          for c in (0, 1)]
                    terms = dict(GC_online=gc[0], GC_fixed_ema=gc[1], CE_clean=ce[0], CE_gaussian=ce[1],
                                 GE_no_history=ge[0], GE_with_history=ge[1], GCE=gc[1] - gc[0])
                    for interaction, value in terms.items():
                        rows.append(dict(factorial_id=family, dataset=dataset, seed=seed, metric=metric,
                                         interaction=interaction, value=value))
                        group.setdefault((metric, interaction), []).append(value)
            summaries.extend(dict(factorial_id=family, dataset=dataset, metric=metric,
                                  interaction=interaction, **_summary(values))
                             for (metric, interaction), values in group.items())
    return rows, summaries


def _numerical_gates(artifacts, scores, datasets, factor_rows):
    receipt = _optional(artifacts / "CONDITIONAL_GATES.json", dict(study_id=STUDY, gates={}))
    gates = receipt["gates"]
    for dataset in datasets:
        interaction = [row["value"] for row in factor_rows if row["dataset"] == dataset
                       and row["factorial_id"] == "HISTORY_COMPONENT" and row["metric"] == "macro_auc"
                       and row["interaction"] == "GC_fixed_ema"]
        if len(interaction) == len(FORMAL_SEEDS):
            stat = _summary(interaction)
            triggered = abs(stat["mean"]) >= .001 and max(stat["n_positive"], stat["n_negative"]) >= 4
            stat["status"] = "TRIGGERED" if triggered else "NOT_TRIGGERED"
            gates.setdefault("AUG_PAIR_VIEW", {})[dataset] = dict(stat, paired=interaction)
    _cross_gate(artifacts, gates, scores, datasets)
    write(artifacts / "CONDITIONAL_GATES.json", receipt)
    return receipt


def _cross_gate(artifacts, gates, scores, datasets):
    pending = gates.setdefault("CROSS_BACKBONE", {}).get("both", {})
    method = pending.get("final_method")
    roles = {"F00": "refinement", "F01": "refinement"}
    if method is None:
        return
    role = pending.get("final_role", pending.get("role"))
    if role is None:
        role = roles.get(method, "matched")
    evidence = {}
    for dataset in datasets:
        references = {}
        for ref in ("C00", "C01", "C02", "C07"):
            rows = [scores.get((dataset, ref, "matched", seed, "fixed_ema")) for seed in FORMAL_SEEDS]
            if not all(rows):
                return
            references[ref] = rows
        source = [scores.get((dataset, method, role, seed, "fixed_ema")) for seed in FORMAL_SEEDS]
        if not all(source):
            return
        strongest = max(references, key=lambda ref: (mean(row["macro_auc"] for row in references[ref]), ref))
        comparisons = list(zip(source, references[strongest], strict=True))
        auc = _summary([a["macro_auc"] - b["macro_auc"] for a, b in comparisons])
        cells = {cell: _summary([a[f"{cell}_auc"] - b[f"{cell}_auc"] for a, b in comparisons])
                 for cell in CELLS}
        evidence[dataset] = dict(reference=strongest, macro_auc=auc, cells=cells,
                                 qualifies=_classify(auc, cells, .002) == "THRESHOLD_MET")
    both_positive = all(data["macro_auc"]["mean"] > 0 and data["macro_auc"]["n_positive"] >= 4
                        for data in evidence.values())
    harm = pending.get("systematic_harm", {})
    one_qualified = any(value["qualifies"] and all(harm.get(other) is False
                                                  for other in datasets if other != dataset)
                        for dataset, value in evidence.items())
    if not (both_positive or one_qualified) and set(harm) != set(datasets):
        return
    active = both_positive or one_qualified
    gates["CROSS_BACKBONE"]["both"] = dict(pending, final_role=role, status="TRIGGERED" if active else "NOT_TRIGGERED",
                                            complete_five_seed=evidence)
    refinement = (_open_freeze(artifacts / "FINAL_TRANSFER_FREEZE.json")
                  or _open_freeze(artifacts / "REFINEMENT_FREEZE.json"))
    if refinement:
        views = {refinement["datasets"][dataset]["final_method"]["gaussian"] for dataset in datasets}
        if len(views) != 1:
            raise ValueError("Cross-backbone freeze needs one registered Gaussian choice")
        state = "TRIGGERED" if active and views == {True} else "NOT_TRIGGERED"
        gates.setdefault("CROSS_GAUSSIAN_ANCHOR", {})["both"] = dict(status=state, review="frozen_final_method")
    elif not active:
        gates.setdefault("CROSS_GAUSSIAN_ANCHOR", {})["both"] = dict(status="NOT_TRIGGERED",
                                                                    review="cross_backbone_not_triggered")


def _resources(artifacts, completed):
    resources = []
    for rid, result in completed.items():
        if result is None:
            continue
        for row in result["resources"]:
            resources.append(dict(run_id=result["spec"]["run_id"], dataset=result["spec"]["dataset"],
                                  method_id=result["spec"]["method_id"], role=result["spec"]["role"],
                                  seed=result["spec"]["seed"], **row))
    attempts = list((artifacts / "supervision").glob("*/OUTCOME.json"))
    outcomes = [read(path) for path in attempts]
    hours = sum(row["elapsed_seconds"] for row in outcomes) / 3600
    return resources, dict(new_started=len(attempts), new_completed=sum(
        row["status"] in ("COMPLETE_VALIDATION", "RECONSTRUCTED") for row in outcomes),
        failed_attempts=sum(row["status"] in ("FAILED_TECHNICAL", "CUDA_OOM") for row in outcomes),
        gpu_hours=hours, cpu_hours=sum(row["cpu_seconds"] for row in outcomes) / 3600,
        train_eval_seconds=sum(r["training_seconds"] + r["validation_seconds"] for r in resources),
        peak_gpu_bytes=max((r["peak_gpu_bytes"] for r in resources), default=0),
        peak_host_bytes=max((r["peak_host_bytes"] for r in resources), default=0))


def _history_gradient_probes(artifacts, jobs):
    rows = []
    for job in jobs:
        spec = job["spec"]
        if spec["method_id"] not in ("C05", "M02"):
            continue
        directory = journal_for(artifacts, physical_job(job)).directory
        for epoch in range(1, spec["config"]["epochs"] + 1):
            epoch_path = directory / f"epoch_{epoch:02d}.json"
            if not epoch_path.exists():
                continue
            epoch_record = read(epoch_path)
            path = directory / epoch_record["step_log"]
            if not path.exists():
                continue
            with path.open() as handle:
                for line in handle:
                    step = json.loads(line)
                    diagnostics = step.get("diagnostics", {})
                    probe = diagnostics.get("history_gradient_probe")
                    if not probe:
                        continue
                    context = step.get("context", {})
                    rows.append(dict(
                        study_id=STUDY, method_id=spec["method_id"], role=spec["role"],
                        dataset=spec["dataset"], seed=spec["seed"], run_id=spec["run_id"],
                        config_hash=spec["config_hash"], epoch=context.get("epoch"),
                        global_step=context.get("global_step"), batch=context.get("batch"),
                        status=probe.get("status"), anchor_kind=probe.get("anchor_kind"),
                        actual_loss=probe.get("actual_loss"), reference_loss=probe.get("reference_loss"),
                        actual_l2=probe.get("actual_l2"), reference_l2=probe.get("reference_l2"),
                        actual_over_reference_l2=probe.get("actual_over_reference_l2"),
                        cosine=probe.get("cosine"),
                        active_cells=json.dumps(probe.get("active_cells", []), separators=(",", ":")),
                        pair_hashes=json.dumps(probe.get("pair_hashes", {}), sort_keys=True,
                                               separators=(",", ":"))))
    return rows


def analyze(artifacts, output, plan, *, freeze=False):
    artifacts, output = Path(artifacts), Path(output)
    protocol, matrix, _, _ = load_plan(plan)
    datasets = tuple(protocol["datasets"])
    formal = read_roster(artifacts / "FORMAL_ROSTER.json")
    dev = _optional(artifacts / "DEV_ROSTER.json", {"jobs": []})
    completed, scores, selected, cells, epochs, ledger, aliases = {}, {}, [], [], [], [], []
    experiment = _optional(artifacts / "CONTEXT_UPDATE_MANIFEST.json", {}).get("experiment_id")

    def result_for(job):
        rid = execution_id(job)
        if rid not in completed:
            completed[rid] = complete_run(artifacts, physical_job(job), verify_ram=False)
        return completed[rid]

    for job in formal["jobs"]:
        spec = job["spec"]
        result = result_for(job)
        physical = job["physical_spec"]
        alias = spec["slot_id"] != physical["slot_id"]
        status = "PLANNED" if result is None else ("REUSED_EXACT" if alias else "COMPLETE_VALIDATION")
        ledger.append(dict(slot_id=spec["slot_id"], status=status, method_id=spec["method_id"],
                           role=spec["role"], dataset=spec["dataset"], seed=spec["seed"], run_id=spec["run_id"]))
        if result is None:
            continue
        logical = [job]
        if spec["method_id"] == "C00":
            b00 = dict(spec, method_id="B00", role="published", readouts=["online"],
                       slot_id=digest(["B00", spec["slot_id"]]))
            logical.append(dict(job, spec=b00))
        for logical_job in logical:
            logical_spec = logical_job["spec"]
            for readout in logical_spec["readouts"]:
                score = result["selected"][readout]
                identity = _identity(logical_job, readout, score, experiment_id=experiment)
                row = dict(identity, **{key: score[key] for key in score if key not in identity})
                scores[logical_spec["dataset"], logical_spec["method_id"], logical_spec["role"],
                       logical_spec["seed"], readout] = row
                selected.append(row)
                cells.extend(_cell_tables(score, identity))
                for epoch in result["curve"]:
                    values = epoch["validation"][readout]
                    epoch_identity = _identity(logical_job, readout, dict(values, selected_epoch=epoch["epoch"],
                                                                          selected_global_step=epoch["global_step"]),
                                               experiment_id=experiment)
                    epochs.append(dict(epoch_identity, epoch=epoch["epoch"], global_step=epoch["global_step"],
                                       **{key: val for key, val in values.items() if key not in epoch_identity}))
                if identity["alias_of"]:
                    aliases.append(dict(method_id=identity["method_id"], role=identity["role"],
                                        dataset=identity["dataset"], seed=identity["seed"], readout=readout,
                                        run_id=spec["run_id"], alias_of=identity["alias_of"]))
    for job in dev["jobs"]:
        result_for(job)
    gradient_probes = _history_gradient_probes(artifacts, formal["jobs"])
    for pending in formal["pending"]:
        for seed in pending["seeds"]:
            ledger.append({**{k: v for k, v in pending.items() if k != "seeds"}, "seed": seed})
    paired, summary = _paired(matrix, scores, datasets)
    factor_seeds, factors = _factorials(matrix, scores, datasets)
    resource_rows, budget = _resources(artifacts, completed)
    budget.update(planned_slots=len(formal["jobs"]) + sum(len(row["seeds"]) for row in formal["pending"]),
                  unique_config_count=len({job["spec"]["config_hash"] for job in (*formal["jobs"], *dev["jobs"])}),
                  reused_completed=len({row["alias_of"] for row in aliases}))
    write(artifacts / "ALIAS_MAP.json", dict(study_id=STUDY, aliases=aliases))
    write(artifacts / "BUDGET_LEDGER.json", dict(study_id=STUDY, **budget))
    write(artifacts / "DECISIONS.json", dict(
        study_id=STUDY, status="NUMERICAL_TABLES_READY",
        paired_decisions=[dict(question_id=row["comparison_id"], dataset=row["dataset"],
                               decision=row["decision_status"], source_tables=["PAIRED_SUMMARY.csv"])
                          for row in summary]))
    _table(artifacts / "RUN_LEDGER.csv", ledger)
    tables = dict(SELECTED=selected, SIX_CELL=cells, EPOCH_METRICS=epochs, PAIRED_SEED=paired, PAIRED_SUMMARY=summary,
                  MAIN_SELECTED=[row for row in selected if row["method_id"] in MAIN],
                  MAIN_PAIRED=[row for row in summary if row["method_id"] in MAIN],
                  MECHANISM_SELECTED=[row for row in selected if row["method_id"].startswith("M")],
                  ORGANIZATION=[row for row in selected if row["method_id"].startswith("H")],
                  SENSITIVITY=[row for row in selected if row["method_id"].startswith("S")],
                  CROSS_BACKBONE=[row for row in selected if row["method_id"].startswith("X")],
                  FACTORIAL_SEED=factor_seeds, FACTORIAL_SUMMARY=factors, RESOURCE=resource_rows,
                  HISTORY_GRADIENT_PROBE=gradient_probes,
                  BASELINE_PROVENANCE=[row for row in selected if row.get("baseline_name")])
    for name, rows in tables.items():
        _table(output / f"{name}.csv", rows, TABLE_KEYS if name == "SELECTED" else ())
    _numerical_gates(artifacts, scores, datasets, factor_seeds)
    if freeze:
        _freeze_validation(artifacts, output, formal, plan)
    return dict(status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION" if freeze else "VALIDATION_TABLES_WRITTEN",
                rows=len(selected), ledger=len(ledger))


def _selected_identity(readout, score):
    return dict(epoch=score["selected_epoch"], global_step=score["selected_global_step"],
                model_hash=score["model_hash"], readout=readout)


def _endpoint(method_id, role, readout):
    if not all(isinstance(value, str) and value for value in (method_id, role, readout)):
        raise ValueError("A Test comparison endpoint needs method_id, role and readout")
    if readout not in ("online", "fixed_ema"):
        raise ValueError(f"Unregistered Test readout {readout!r}")
    return dict(method_id=method_id, role=role, readout=readout)


def _final_endpoint(decision, slot_index):
    candidate = decision.get("final_method")
    if isinstance(candidate, dict):
        return _endpoint(candidate.get("method_id", candidate.get("id")), candidate.get("role"),
                         candidate.get("readout"))
    if isinstance(candidate, str):
        return _endpoint(candidate, decision.get("final_role", decision.get("role")),
                         decision.get("final_readout", decision.get("readout")))
    # Earlier FINAL_CANDIDATE requests named only slot_id/readout. Recover a sole
    # non-reference candidate when that old request made it unambiguous.
    legacy = []
    for item in decision.get("test_readouts") or ():
        job = slot_index.get(item.get("slot_id"))
        if job is None:
            continue
        spec = job["spec"]
        if spec["method_id"] in {"C00", "C01", "C02", "C03", "C04", "C07", "B00", "B01", "B02"}:
            continue
        legacy.append(_endpoint(spec["method_id"], spec["role"], item.get("readout")))
    unique = {tuple(value.values()): value for value in legacy}
    if len(unique) == 1:
        return next(iter(unique.values()))
    raise ValueError("FINAL_CANDIDATE must identify one final_method endpoint explicitly")


def _default_test_families(decision, slot_index):
    cct_refs_fixed = [_endpoint(method, "matched", "fixed_ema")
                      for method in ("C00", "C01", "C02", "C03", "C07")]
    published = [_endpoint(method, "published", "online") for method in ("B00", "B01", "B02")]
    c05_fixed = _endpoint("C05", "matched", "fixed_ema")
    c05_online = _endpoint("C05", "matched", "online")
    families = [dict(family_id="C05_MAIN", method=c05_fixed,
                     references=[*cct_refs_fixed, *published])]
    cct_refs_online = [_endpoint(method, "matched", "online")
                       for method in ("C00", "C01", "C02", "C03", "C07")]
    families.append(dict(family_id="C05_ONLINE", method=c05_online,
                         references=[*cct_refs_online, *published]))
    final = _final_endpoint(decision, slot_index)
    final_readout = final["readout"]
    final_refs = [_endpoint("C05", "matched", final_readout)]
    final_refs.extend(_endpoint(method, "matched", final_readout) for method in ("C00", "C01", "C02", "C07"))
    final_refs.extend(published)
    final_refs = [reference for reference in final_refs if reference != final]
    families.append(dict(family_id="FINAL_METHOD", method=final, references=final_refs))
    return families


def _normalize_test_families(decision, slot_index):
    required = _default_test_families(decision, slot_index)
    supplied = decision.get("comparison_families", [])
    if supplied is None:
        supplied = []
    if not isinstance(supplied, list):
        raise ValueError("comparison_families must be a list when provided")
    supplied_by_id = {}
    for family in supplied:
        family_id = family.get("family_id")
        if not family_id or family_id in supplied_by_id:
            raise ValueError("Test comparison family IDs must be nonempty and unique")
        method_value = family["method"]
        method = _endpoint(method_value.get("method_id"), method_value.get("role"), method_value.get("readout"))
        references = [_endpoint(reference.get("method_id"), reference.get("role"), reference.get("readout"))
                      for reference in family.get("references", ())]
        if not references or len({tuple(reference.values()) for reference in references}) != len(references):
            raise ValueError(f"Test family {family_id} needs unique, nonempty references")
        if method in references:
            raise ValueError(f"Test family {family_id} contains a self-comparison")
        supplied_by_id[family_id] = dict(family_id=family_id, method=method, references=references)

    normalized = []
    required_ids = {family["family_id"] for family in required}
    for family in required:
        provided = supplied_by_id.pop(family["family_id"], None)
        if provided is not None:
            if provided["method"] != family["method"]:
                raise ValueError(f"Required Test family {family['family_id']} changed its method endpoint")
            required_refs = {tuple(reference.values()) for reference in family["references"]}
            given_refs = {tuple(reference.values()) for reference in provided["references"]}
            if not required_refs.issubset(given_refs):
                raise ValueError(f"Required Test family {family['family_id']} omits a registered reference")
            family["references"] = provided["references"]
        normalized.append(family)
    for family_id, family in supplied_by_id.items():
        if family_id in required_ids:
            raise ValueError(f"Required Test family {family_id} is invalid")
        normalized.append(family)
    return normalized


def _formal_slot_index(formal):
    by_slot, by_endpoint = {}, {}
    for job in formal["jobs"]:
        spec = job["spec"]
        by_slot[spec["slot_id"]] = job
        key = (spec["method_id"], spec["role"], spec["dataset"], spec["seed"])
        current = by_endpoint.get(key)
        if current is not None and current["spec"]["run_id"] != spec["run_id"]:
            raise ValueError(f"Formal roster has ambiguous endpoint {key}")
        by_endpoint[key] = job
    for (method, role, dataset, seed), job in tuple(by_endpoint.items()):
        if method != "C00" or role != "matched":
            continue
        spec = dict(job["spec"], method_id="B00", role="published", readouts=["online"],
                    slot_id=digest(["B00", job["spec"]["slot_id"]]))
        by_endpoint["B00", "published", dataset, seed] = dict(job, spec=spec)
        by_slot[spec["slot_id"]] = by_endpoint["B00", "published", dataset, seed]
    return by_slot, by_endpoint


def _family_endpoints(families, datasets):
    endpoints = set()
    for family in families:
        for endpoint in (family["method"], *family["references"]):
            for dataset, seed in product(datasets, FORMAL_SEEDS):
                endpoints.add((endpoint["method_id"], endpoint["role"], dataset, seed, endpoint["readout"]))
    return endpoints


def _physical_endpoint(endpoint):
    method, role, dataset, seed, readout = endpoint
    if method == "B00" and role == "published":
        return "C00", "matched", dataset, seed, "online"
    return endpoint


def _test_readout_endpoints(decision, by_slot):
    requested = decision.get("test_readouts")
    if requested is None:
        return set()
    if not isinstance(requested, list):
        raise ValueError("test_readouts must be a list when provided")
    endpoints = set()
    seen = set()
    for item in requested:
        if not {"slot_id", "readout"}.issubset(item):
            raise ValueError("Each legacy test_readouts item needs slot_id and readout")
        logical_key = (item["slot_id"], item["readout"])
        if logical_key in seen:
            raise ValueError("Final Test roster contains duplicate readouts")
        seen.add(logical_key)
        job = by_slot.get(item["slot_id"])
        if job is None:
            raise ValueError("Final Test readout refers to an unresolved formal slot")
        spec = job["spec"]
        if item["readout"] not in spec["readouts"]:
            raise ValueError("Requested Test readout is outside its frozen Validation trajectory")
        endpoints.add((spec["method_id"], spec["role"], spec["dataset"], spec["seed"], item["readout"]))
    return endpoints


def _freeze_validation(artifacts, output, formal, plan):
    decision = read(artifacts / "FINAL_CANDIDATE.json")
    by_slot, by_endpoint = _formal_slot_index(formal)
    families = _normalize_test_families(decision, by_slot)
    datasets = tuple(load_plan(plan)[0]["datasets"])
    required = _family_endpoints(families, datasets)
    requested = _test_readout_endpoints(decision, by_slot)
    if "test_readouts" in decision and decision["test_readouts"] is not None:
        required_physical = {_physical_endpoint(endpoint) for endpoint in required}
        requested_physical = {_physical_endpoint(endpoint) for endpoint in requested}
        if not required_physical.issubset(requested_physical):
            raise ValueError("test_readouts omits one or more registered physical comparison endpoints")
        if requested_physical - required_physical:
            raise ValueError("Additional Test endpoints require a declared comparison_families entry")
    endpoints = required
    jobs = []
    results = {}
    for method_id, role, dataset, seed, readout in sorted(endpoints):
        job = by_endpoint.get((method_id, role, dataset, seed))
        if job is None:
            raise ValueError(f"Required Test family endpoint is absent from the formal roster: "
                             f"{method_id}/{role}/{dataset}/{seed}")
        if readout not in job["spec"]["readouts"]:
            raise ValueError(f"Required Test readout is absent from Validation: {method_id}/{role}/{readout}")
        run_id = execution_id(physical_job(job))
        if run_id not in results:
            results[run_id] = complete_run(artifacts, physical_job(job), verify_ram=False)
        result = results[run_id]
        if result is None:
            raise ValueError(f"All registered Test family trajectories need verified Validation completion: "
                             f"{method_id}/{role}/{dataset}/{seed}")
        score, compact = result["selected"][readout], result["compact"][readout]
        if any(compact["identity"].get(key) != val for key, val in _selected_identity(readout, score).items()):
            raise ValueError("Frozen compact receipt differs from the independently selected Validation state")
        jobs.append(dict(job=job, readout=readout, validation=score, compact=compact))
    roster = dict(study_id=STUDY, schema="cct-test-roster-v1", plan=str(Path(plan).resolve()), jobs=jobs,
                  comparison_families=families,
                  test_status="FROZEN_PENDING_AUTHORIZATION")
    _freeze(artifacts / "VALIDATION_FREEZE.json", dict(
        status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION", candidate=decision,
        exact_test_roster_hash=digest(roster), formal_roster_hash=formal["roster_hash"],
        data_audit_hash=sha(artifacts / "DATA_AUDIT.json"),
        evaluation=load_plan(plan)[0]["evaluation"], test_accesses=0))
    write(artifacts / "FINAL_TEST_ROSTER.json", roster)
    (artifacts / "TEST_ACCESS_LOG.jsonl").touch(exist_ok=True)


def _authorized(artifacts, roster, freeze, authorization):
    binding = _open_freeze(Path(freeze))
    if binding is None:
        raise FileNotFoundError("Validation freeze is required before authorization")
    exact = read(roster)
    receipt = read(authorization)
    if (binding["status"] != "VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION"
            or exact["study_id"] != STUDY or exact["test_status"] != "FROZEN_PENDING_AUTHORIZATION"
            or binding["exact_test_roster_hash"] != digest(exact) or not exact["jobs"]):
        raise ValueError("Test roster differs from the exact scientific freeze")
    if (receipt.get("study_id") != STUDY or receipt.get("freeze_hash") != binding["freeze_hash"]
            or receipt.get("test_authorized") is not True
            or not receipt.get("authorization_id")):
        raise ValueError("Explicit user authorization bound to the frozen Test roster is required")
    if binding.get("data_audit_hash") != sha(artifacts / "DATA_AUDIT.json"):
        raise ValueError("Test requires the frozen Train/Validation data audit")
    return exact, binding, receipt


def _fresh_selected(artifacts, roster):
    verified, missing = [], []
    for row in roster["jobs"]:
        job = row["job"]
        spec = RunSpec(**job["spec"])
        external = spec.config["backbone"] != M3OE
        source = execution_source(artifacts, roster["plan"], scope="external" if external else "cct")
        if source["source_hash"] != spec.source_hash:
            raise ValueError("Test source differs from the frozen Validation artifact")
        selected = row["validation"]
        journal = journal_for(artifacts, physical_job(job))
        identity = _selected_identity(row["readout"], selected)
        try:
            model, receipt = journal.read_model(f"{row['readout']}-selected", expected=identity)
        except (OSError, KeyError, RuntimeError, ValueError, EOFError):
            missing.append(row)
            continue
        if receipt != row["compact"]:
            raise ValueError("Test compact RAM readback differs from the frozen Validation receipt")
        verified.append((row, model, receipt))
    return verified, missing


def _reconstruct_selected(artifacts, roster, missing, test_gate):
    from .supervisor import supervise

    unique = {}
    expected = {}
    for row in missing:
        job = physical_job(row["job"])
        identity = execution_id(job)
        original = complete_run(artifacts, job, verify_ram=False)
        if original is None:
            raise ValueError("Frozen Validation curve is missing for exact reconstruction")
        directory = Path(job["directory"]) / "reconstruction"
        unique[identity] = dict(job, directory=str(directory))
        expected[identity] = original["selected"]
    outcome = supervise(artifacts, list(unique.values()), roster["plan"], reconstruction=expected, test_gate=test_gate)
    if outcome["status"] != "COMPLETE_VALIDATION":
        raise RuntimeError(f"Exact Validation reconstruction remains {outcome['status']}")
    verified = []
    for row in missing:
        job = unique[execution_id(row["job"])]
        result = complete_run(artifacts, job)
        readout, score = row["readout"], row["validation"]
        if result is None or result["selected"][readout] != score:
            raise ValueError("Reconstructed Validation AUC, LogLoss, epoch or prediction hash differs")
        model, receipt = journal_for(artifacts, job).read_model(
            f"{readout}-selected", expected=_selected_identity(readout, score))
        verified.append((row, model, receipt))
    return verified


def evaluate_test(artifacts, roster_path, freeze, authorization, output):
    artifacts, output = Path(artifacts), Path(output)
    gate = dict(roster=str(Path(roster_path).resolve()), freeze=str(Path(freeze).resolve()),
                authorization=str(Path(authorization).resolve()))
    roster, binding, receipt = _authorized(artifacts, **gate)

    import torch
    from types import SimpleNamespace

    from .data import _read_test
    from .evaluation import evaluate
    from .runner import make_model

    selected, cells, all_scores = [], [], {}
    audit = read(artifacts / "DATA_AUDIT.json")["datasets"]
    if any(audit[row["job"]["spec"]["dataset"]]["data_hash"] != row["job"]["spec"]["data_hash"]
           for row in roster["jobs"]):
        raise ValueError("Test data audit differs from a frozen Train/Validation trajectory")
    with lock(artifacts / "TEST_EVALUATION.lock", nonblocking=True):
        if completion := _optional(artifacts / "TEST_COMPLETION.json"):
            if (completion["freeze_hash"], completion["authorization_id"]) != (
                binding["freeze_hash"], receipt["authorization_id"]
            ):
                raise ValueError("Test already completed under a different frozen authorization")
            if (completion.get("status") != "COMPLETE" or
                    completion.get("comparison_families_hash") != digest(roster["comparison_families"])):
                raise ValueError("Existing Test completion does not certify the frozen comparison families")
            return completion
        verified, missing = _fresh_selected(artifacts, roster)
        if missing:
            verified.extend(_reconstruct_selected(artifacts, roster, missing, gate))
        if len(verified) != len(roster["jobs"]) or any(
            state["identity"].get(key) != value for row, _, state in verified
            for key, value in _selected_identity(row["readout"], row["validation"]).items()
        ):
            raise ValueError("Test requires current verified compact state for each listed readout")
        device = torch.device("cuda:0")
        physical_scores = {}
        for dataset in sorted({row["job"]["spec"]["dataset"] for row, _, _ in verified}):
            append(artifacts / "TEST_ACCESS_LOG.jsonl", dict(
                event="TEST_LOADER_OPEN", dataset=dataset, authorization_id=receipt["authorization_id"],
                freeze_hash=binding["freeze_hash"], time=time()))
            features, x, y, _ = _read_test(dataset, roster["plan"])
            for row, state, compact in verified:
                job, readout, validation = row["job"], row["readout"], row["validation"]
                spec = job["spec"]
                if spec["dataset"] != dataset:
                    continue
                physical_key = (spec["run_id"], readout)
                if physical_key not in physical_scores:
                    config = spec["config"]
                    model = make_model(SimpleNamespace(features=features, domain_num=3, task_num=2), config, device)
                    model.load_state_dict(state)
                    eval_batch = config.get("baseline_config", {}).get("eval_batch_size", config["batch_size"])
                    scores, _ = evaluate(model, x, y, device, eval_batch,
                                         external=config["backbone"] != M3OE,
                                         train_counts=audit[dataset]["train_domain_counts"])
                    if scores["model_hash"] != compact["identity"]["model_hash"]:
                        raise ValueError("Test model differs from the authorized selected state")
                    physical_scores[physical_key] = scores
                    del model
                scores = physical_scores[physical_key]
                identity = _identity(job, readout, validation, split="test", authorization=receipt["authorization_id"])
                item = dict(identity, **{key: val for key, val in scores.items() if key not in identity})
                selected.append(item)
                cells.extend(_cell_tables(scores, identity))
                all_scores[dataset, spec["method_id"], spec["role"], spec["seed"], readout] = item
        paired, summary = _paired_families(roster["comparison_families"], all_scores, sorted(audit))
        for filename, rows in (("SELECTED", selected), ("SIX_CELL", cells), ("PAIRED_SEED", paired),
                               ("PAIRED_SUMMARY", summary),
                               ("BASELINE_PROVENANCE", [row for row in selected if row.get("baseline_name")])):
            _table(output / f"TEST_{filename}.csv", rows)
        if len(selected) != len(roster["jobs"]) or any(row["status"] != "COMPLETE" for row in summary):
            raise ValueError("Test comparison families lack complete five-seed paired endpoints")
        write(artifacts / "TEST_COMPLETION.json", dict(study_id=STUDY, status="COMPLETE",
                                                       freeze_hash=binding["freeze_hash"],
                                                       authorization_id=receipt["authorization_id"],
                                                       readouts=len(selected),
                                                       physical_evaluations=len(physical_scores),
                                                       comparison_families_hash=digest(roster["comparison_families"]),
                                                       paired_comparisons=len(summary)))
    return read(artifacts / "TEST_COMPLETION.json")
