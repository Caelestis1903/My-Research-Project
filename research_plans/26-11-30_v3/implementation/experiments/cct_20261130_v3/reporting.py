"""Validation table exports, registered numerical gates and authorized Test entry."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import time

from experiments.conditional_history_shared_update_20261122.protocol import append, read, sha, write

from .protocol import (ARTIFACTS, FORMAL_SEEDS, M3OE, ORIGIN, STUDY, RunSpec, digest, execution_id,
                       execution_source, load_plan)
from .runner import complete_run, journal_for
from .selection import _freeze, _open_freeze, _optional, physical_job, read_roster
from .state import lock

CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
MAIN = frozenset(("B00", "B01", "B02", *(f"C{i:02d}" for i in range(8))))
TABLE_KEYS = ("study_id", "experiment_id", "method_id", "role", "dataset", "seed", "backbone", "readout", "split",
              "source_status", "run_id", "alias_of", "config_hash", "source_hash", "data_hash", "model_hash",
              "selected_epoch", "selected_global_step", "selection_metric", "selection_value", "macro_auc",
              "macro_logloss", "traffic_auc", "traffic_logloss", "pooled_task_mean_auc", "pooled_logloss",
              "test_authorization_id")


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
    return dict(study_id=STUDY, experiment_id=experiment_id, method_id=spec["method_id"], role=spec["role"],
                dataset=spec["dataset"], seed=spec["seed"], backbone=spec["config"]["backbone"],
                readout=readout, split=split, source_status="REUSED_EXACT" if alias else "COMPLETE_VALIDATION",
                run_id=spec["run_id"], alias_of=alias, config_hash=spec["config_hash"],
                source_hash=spec["source_hash"], data_hash=spec["data_hash"], model_hash=selected["model_hash"],
                selected_epoch=selected["selected_epoch"], selected_global_step=selected["selected_global_step"],
                selection_metric="six_cell_macro_auc", selection_value=selected["macro_auc"],
                test_authorization_id=authorization)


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
    for arm in (*matrix["core"], *matrix["conditional"]):
        for ref in arm.get("matched_references", ()):
            if arm["id"] in ("B01", "B02"):
                continue
            yield arm["id"], arm["role"], ref
    for arm in matrix["competitive"]:
        yield arm["method_id"], "competitive", "C05"
        yield arm["method_id"], "competitive", arm["method_id"]


def _paired(matrix, scores, datasets):
    rows, summaries = [], []
    roles = {arm["id"]: arm["role"] for arm in (*matrix["core"], *matrix["conditional"])}
    roles["B00"] = "published"
    for method, role, ref in _comparisons(matrix):
        ref_role = roles[ref]
        readouts = (("online", "online"),) if method in ("B01", "B02") else (
            ("online", "online"), ("fixed_ema", "online" if ref in ("B00", "B01", "B02") else "fixed_ema"))
        for dataset, (left_readout, right_readout) in product(datasets, readouts):
            comparison = f"{method}:{role}:{left_readout}-vs-{ref}:{ref_role}:{right_readout}"
            group = []
            for seed in FORMAL_SEEDS:
                a = scores.get((dataset, method, role, seed, left_readout))
                b = scores.get((dataset, ref, ref_role, seed, right_readout))
                if a is None or b is None:
                    continue
                identity = dict(comparison_id=comparison, method_run_id=a["run_id"], reference_run_id=b["run_id"],
                                dataset=dataset, seed=seed, role=role, readout_method=left_readout,
                                readout_reference=right_readout, split=a["split"],
                                selected_epoch_method=a["selected_epoch"], selected_epoch_reference=b["selected_epoch"])
                values = {metric: a[metric] - b[metric] for metric in
                          ("macro_auc", "macro_logloss", *(f"{cell}_auc" for cell in CELLS))}
                row = dict(identity, **{f"delta_{metric}": delta for metric, delta in values.items()},
                           all_cells_protected=all(values[f"{cell}_auc"] >= -.001 for cell in CELLS))
                rows.append(row)
                group.append(row)
            auc = _summary([row["delta_macro_auc"] for row in group])
            ll = _summary([row["delta_macro_logloss"] for row in group])
            cell = {name: _summary([row[f"delta_{name}_auc"] for row in group]) for name in CELLS}
            threshold = .003 if ref in ("B00", "B01", "B02") else .002 if method == "C05" else .001
            summaries.append(dict(comparison_id=comparison, method_id=method, reference_id=ref, role=role,
                                  dataset=dataset, readout_method=left_readout, readout_reference=right_readout,
                                  **auc, **{f"logloss_{k}": v for k, v in ll.items()},
                                  **{f"{name}_{k}": v for name, stat in cell.items() for k, v in stat.items()},
                                  missing_seeds=",".join(str(s) for s in FORMAL_SEEDS
                                                         if s not in {r["seed"] for r in group}),
                                  minimum_cell_mean_delta=min((v["mean"] for v in cell.values()), default=None)
                                  if len(group) == 5 else None,
                                  threshold_used=threshold, decision_status=_classify(auc, cell, threshold)))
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


def _factorial_windows(matrix, scores, epochs, datasets):
    by_epoch = {(row["dataset"], row["method_id"], row["role"], row["seed"], row["readout"], row["epoch"]): row
                for row in epochs}
    seed_rows, summaries = [], []
    for factor in matrix["factorials"]:
        for window in ("common_selected_prefix", "fixed_epoch"):
            ends = (None,) if window == "common_selected_prefix" else (1, 5, 10, 20, 35, 50)
            for fixed_end in ends:
                observations, endpoints = {}, {}
                for dataset, seed in product(datasets, FORMAL_SEEDS):
                    keys = [(dataset, method, "matched", seed, readout) for method in factor["training_arms"]
                            for readout in factor["readouts"]]
                    if any(key not in scores for key in keys):
                        continue
                    last = fixed_end or min(scores[key]["selected_epoch"] for key in keys)
                    first = last if fixed_end else 1
                    endpoints[dataset, seed] = last
                    for key in keys:
                        history = [by_epoch[*key, epoch] for epoch in range(first, last + 1)]
                        observations[key] = {metric: mean(row[metric] for row in history)
                                             for metric in ("macro_auc", "macro_logloss")}
                rows, group = _factorials(dict(factorials=[factor]), observations, datasets)
                seed_rows.extend(dict(row, window=window, first_epoch=fixed_end or 1,
                                      last_epoch=endpoints[row["dataset"], row["seed"]]) for row in rows)
                summaries.extend(dict(row, window=window, fixed_epoch=fixed_end) for row in group)
    return seed_rows, summaries


def _numerical_gates(artifacts, scores, datasets, factor_rows):
    receipt = _optional(artifacts / "CONDITIONAL_GATES.json", dict(study_id=STUDY, gates={}))
    gates = receipt["gates"]
    for dataset in datasets:
        native = ((method, [scores.get((dataset, method, "matched", seed, "fixed_ema")) for seed in FORMAL_SEEDS])
                  for method in ("C05", "H01", "H02", "H03"))
        native = {method: [row["macro_auc"] for row in vals] for method, vals in native if all(vals)}
        existing = gates.setdefault("H20", {}).get(dataset, {})
        if len(native) == 4:
            best = max(("H01", "H02", "H03"), key=lambda m: (mean(native[m]), m))
            values = [left - right for left, right in zip(native[best], native["C05"], strict=True)]
            stat = _summary(values)
            claim = bool(existing.get("planned_independent_mdmt_claim"))
            triggered = claim or abs(stat["mean"]) >= .001 and max(stat["n_positive"], stat["n_negative"]) >= 4
            gates["H20"][dataset] = dict(existing, reference="C05", native_noncell=best, paired=values, **stat)
            gates["H20"][dataset]["status"] = "TRIGGERED" if triggered else "NOT_TRIGGERED"
        interaction = [row["value"] for row in factor_rows if row["dataset"] == dataset
                       and row["factorial_id"] == "HISTORY_COMPONENT" and row["metric"] == "macro_auc"
                       and row["interaction"] == "GC_fixed_ema"]
        if len(interaction) == len(FORMAL_SEEDS):
            stat = _summary(interaction)
            triggered = abs(stat["mean"]) >= .001 and max(stat["n_positive"], stat["n_negative"]) >= 4
            stat["status"] = "TRIGGERED" if triggered else "NOT_TRIGGERED"
            gates.setdefault("AUG_PAIR_VIEW", {})[dataset] = dict(stat, paired=interaction)
    _cross_gate(artifacts, gates, scores, datasets)
    source_audit = _optional(artifacts / "BASELINE_SOURCE_AUDIT.json", {})
    if "baseline_status" in source_audit:
        for method, decision in source_audit["baseline_status"].items():
            if decision.get("technical_hpo_triggered") is False:
                gates.setdefault("BASELINE_TECHNICAL_HPO", {})[method] = dict(
                    status="NOT_TRIGGERED", evidence="BASELINE_SOURCE_AUDIT.json")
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
            resources.append(dict(run_id=result["spec"]["run_id"], evidence_id=rid, dataset=result["spec"]["dataset"],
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
        diag_seconds=sum(r["diagnostic_seconds"] for r in resources),
        peak_gpu_bytes=max((r["peak_gpu_bytes"] for r in resources), default=0),
        peak_host_bytes=max((r["peak_host_bytes"] for r in resources), default=0))


def analyze(artifacts, output, plan, *, freeze=False):
    artifacts, output = Path(artifacts), Path(output)
    protocol, matrix, _, _ = load_plan(plan)
    datasets = tuple(protocol["datasets"])
    formal = read_roster(artifacts / "FORMAL_ROSTER.json")
    dev = _optional(artifacts / "DEV_ROSTER.json", {"jobs": []})
    completed, scores, selected, cells, epochs, ledger, aliases = {}, {}, [], [], [], [], []
    mechanisms = {}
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
        mechanism = dict(job=job, result=result, identities={})
        mechanisms[spec["dataset"], spec["method_id"], spec["role"], spec["seed"]] = mechanism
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
                if logical_job is job:
                    mechanism["identities"][readout] = dict(
                        identity, slot_id=spec["slot_id"], scope_hash=spec["scope_hash"],
                        physical_slot_id=physical["slot_id"], evidence_id=execution_id(job))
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
    for pending in formal["pending"]:
        for seed in pending["seeds"]:
            ledger.append({**{k: v for k, v in pending.items() if k != "seeds"}, "seed": seed})
    paired, summary = _paired(matrix, scores, datasets)
    factor_seeds, factors = _factorials(matrix, scores, datasets)
    factor_windows = _factorial_windows(matrix, scores, epochs, datasets)
    resource_rows, budget = _resources(artifacts, completed)
    budget.update(planned_slots=len(formal["jobs"]) + sum(len(row["seeds"]) for row in formal["pending"]),
                  unique_config_count=len({job["spec"]["config_hash"] for job in (*formal["jobs"], *dev["jobs"])}),
                  reused_completed=len({row["alias_of"] for row in aliases}))
    write(artifacts / "ALIAS_MAP.json", dict(study_id=STUDY, aliases=aliases))
    write(artifacts / "BUDGET_LEDGER.json", dict(study_id=STUDY, **budget))
    write(artifacts / "DECISIONS.json", dict(
        study_id=STUDY, status="NUMERICAL_TABLES_READY_FOR_SCIENTIFIC_REVIEW",
        paired_decisions=[dict(question_id=row["comparison_id"], dataset=row["dataset"],
                               decision=row["decision_status"], source_tables=["PAIRED_SUMMARY.csv"])
                          for row in summary]))
    _table(artifacts / "RUN_LEDGER.csv", ledger)
    tables = dict(SELECTED=selected, SIX_CELL=cells, EPOCH_METRICS=epochs, PAIRED_SEED=paired, PAIRED_SUMMARY=summary,
                  MAIN_SELECTED=[row for row in selected if row["method_id"] in MAIN],
                  MAIN_PAIRED=[row for row in summary if row["method_id"] in MAIN],
                  MECHANISM_SELECTED=[row for row in selected if row["method_id"].startswith("M")],
                  ORGANIZATION=[row for row in selected if row["method_id"].startswith(("H", "P"))],
                  SENSITIVITY=[row for row in selected if row["method_id"].startswith("S")],
                  CROSS_BACKBONE=[row for row in selected if row["method_id"].startswith("X")],
                  FACTORIAL_SEED=factor_seeds, FACTORIAL_SUMMARY=factors, RESOURCE=resource_rows)
    for name, rows in tables.items():
        _table(output / f"{name}.csv", rows, TABLE_KEYS if name == "SELECTED" else ())
    from .mechanism_tables import export_mechanisms

    evidence = export_mechanisms(artifacts, output, plan, mechanisms, paired, factor_windows=factor_windows)
    _numerical_gates(artifacts, scores, datasets, factor_seeds)
    if freeze:
        _freeze_validation(artifacts, output, formal, plan, evidence)
    return dict(status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION" if freeze else "VALIDATION_TABLES_WRITTEN",
                rows=len(selected), ledger=len(ledger))


def _freeze_validation(artifacts, output, formal, plan, evidence):
    decision = read(artifacts / "FINAL_CANDIDATE.json")
    review = read(artifacts / "FINAL_REVIEW.json")
    if (review["verdict"] not in ("PASS", "PASS WITH FIXES") or review["blocking_issues"]
            or review["candidate_hash"] != digest(decision) or review["formal_roster_hash"] != formal["roster_hash"]
            or review["selected_table_hash"] != sha(output / "SELECTED.csv")
            or review.get("mechanism_evidence_hash") != evidence["evidence_hash"]):
        raise ValueError("The reviewed final candidate, formal roster and selected table must agree")
    if any(row["status"] != "NOT_TRIGGERED" for row in formal["pending"]):
        raise ValueError("The Test roster requires all applicable formal slots to be resolved")
    roster_slots = {row["spec"]["slot_id"] for row in formal["jobs"]}
    selected_slots = {item["slot_id"] for item in decision["test_readouts"]}
    if len({(item["slot_id"], item["readout"]) for item in decision["test_readouts"]}) != len(decision["test_readouts"]):
        raise ValueError("Final Test roster contains duplicate readouts")
    if not selected_slots or not selected_slots.issubset(roster_slots):
        raise ValueError("Final Test roster contains unresolved or empty selection")
    if sorted(roster_slots) != evidence["checked_slots"]:
        raise ValueError("Final Validation requires verified mechanism exports for every formal slot")
    jobs = []
    for job in formal["jobs"]:
        result = complete_run(artifacts, physical_job(job), verify_ram=False)
        if result is None:
            raise ValueError("All included formal trajectories require verified Validation completion")
        for item in decision["test_readouts"]:
            if item["slot_id"] != job["spec"]["slot_id"]:
                continue
            readout = item["readout"]
            if readout not in job["spec"]["readouts"]:
                raise ValueError("Requested Test readout is outside the frozen Validation trajectory")
            score = result["selected"][readout]
            compact = result["compact"][readout]
            if any(compact["identity"].get(key) != val for key, val in _selected_identity(readout, score).items()):
                raise ValueError("Frozen compact receipt differs from the independently selected Validation state")
            jobs.append(dict(job=job, readout=readout, validation=score, compact=compact))
    required = {(row["spec"]["slot_id"], readout) for row in formal["jobs"]
                if row["spec"]["method_id"] in MAIN or row["spec"]["role"] == "cross_backbone"
                for readout in row["spec"]["readouts"]}
    included = {(row["job"]["spec"]["slot_id"], row["readout"]) for row in jobs}
    if not required.issubset(included):
        raise ValueError("The Test roster is missing required main or cross-backbone anchors")
    roster = dict(study_id=STUDY, schema="cct-test-roster-v1", plan=str(Path(plan).resolve()), jobs=jobs,
                  test_status="FROZEN_PENDING_AUTHORIZATION")
    _freeze(artifacts / "VALIDATION_FREEZE.json", dict(
        status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION", candidate=decision, validation_review=review,
        exact_test_roster_hash=digest(roster), formal_roster_hash=formal["roster_hash"],
        mechanism_evidence_hash=evidence["evidence_hash"], data_audit_hash=sha(artifacts / "DATA_AUDIT.json"),
        evaluation=load_plan(plan)[0]["evaluation"], test_accesses=0))
    write(artifacts / "FINAL_TEST_ROSTER.json", roster)
    (artifacts / "TEST_ACCESS_LOG.jsonl").touch(exist_ok=True)


def _control_roots(artifacts):
    return tuple(dict.fromkeys(Path(root).resolve() for root in (artifacts, ARTIFACTS, ORIGIN / "artifacts" / STUDY)))


def _user_stopped(artifacts):
    paths = _control_roots(artifacts)
    if any((root / "PAUSE_TRAINING").exists() for root in paths):
        raise ValueError("A CCT pause keeps Test sealed")
    for root in paths:
        marker = root / "USER_STOPPED"
        if not marker.exists():
            continue
        stop = read(marker)
        if (stop.get("study_id") == STUDY and stop.get("status") == "USER_STOPPED"
                and stop.get("message_role") == "user" and stop.get("message_reference") and stop.get("stopped_at")):
            return dict(stop_hash=digest(stop), stop_message_reference=stop["message_reference"])
    raise ValueError("Explicit CCT USER_STOPPED evidence is required before Test")


def _selected_identity(readout, score):
    return dict(epoch=score["selected_epoch"], global_step=score["selected_global_step"],
                model_hash=score["model_hash"], readout=readout)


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
            or receipt.get("message_role") != "user" or receipt.get("test_authorized") is not True
            or not all(receipt.get(key) for key in ("authorization_id", "message_reference", "authorized_at"))):
        raise ValueError("Explicit user authorization bound to the frozen Test roster is required")
    stop = _user_stopped(artifacts)
    review, candidate = binding.get("validation_review", {}), binding.get("candidate")
    if (exact.get("schema") != "cct-test-roster-v1" or not binding.get("evaluation") or not candidate
            or review.get("verdict") not in ("PASS", "PASS WITH FIXES") or review.get("blocking_issues") != []
            or review.get("candidate_hash") != digest(candidate) or not binding.get("formal_roster_hash")
            or review.get("formal_roster_hash") != binding["formal_roster_hash"]
            or not binding.get("mechanism_evidence_hash")
            or review.get("mechanism_evidence_hash") != binding["mechanism_evidence_hash"]):
        raise ValueError("Test requires a reviewed final Validation freeze")
    if binding.get("data_audit_hash") != sha(artifacts / "DATA_AUDIT.json"):
        raise ValueError("Test requires the frozen Train/Validation data audit")
    expected = [(item["slot_id"], item["readout"]) for item in candidate["test_readouts"]]
    actual = [(item["job"]["spec"]["slot_id"], item["readout"]) for item in exact["jobs"]]
    if sorted(expected) != sorted(actual) or len(actual) != len(set(actual)):
        raise ValueError("Test readouts differ from the reviewed final candidate")
    for row in exact["jobs"]:
        readout = row["readout"]
        if readout not in row["job"]["spec"]["readouts"] or any(
            row["compact"]["identity"].get(key) != value
            for key, value in _selected_identity(readout, row["validation"]).items()
        ):
            raise ValueError("Test readout differs from the freeze-bound compact state")
    return exact, binding, dict(receipt, **stop)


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
            if (completion["freeze_hash"], completion["authorization_id"], completion.get("stop_hash")) != (
                binding["freeze_hash"], receipt["authorization_id"], receipt["stop_hash"]
            ):
                raise ValueError("Test already completed under a different frozen authorization")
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
        for dataset in sorted({row["job"]["spec"]["dataset"] for row, _, _ in verified}):
            if _authorized(artifacts, **gate) != (roster, binding, receipt):
                raise ValueError("Frozen Test authorization or user stop changed before loader creation")
            append(artifacts / "TEST_ACCESS_LOG.jsonl", dict(
                event="TEST_LOADER_OPEN", dataset=dataset, authorization_id=receipt["authorization_id"],
                freeze_hash=binding["freeze_hash"], stop_hash=receipt["stop_hash"], time=time()))
            features, x, y, _ = _read_test(dataset, roster["plan"])
            for row, state, compact in verified:
                job, readout, validation = row["job"], row["readout"], row["validation"]
                spec = job["spec"]
                if spec["dataset"] != dataset:
                    continue
                config = spec["config"]
                model = make_model(SimpleNamespace(features=features, domain_num=3, task_num=2), config, device)
                model.load_state_dict(state)
                eval_batch = config.get("baseline_config", {}).get("eval_batch_size", config["batch_size"])
                scores, _ = evaluate(model, x, y, device, eval_batch,
                                     external=config["backbone"] != M3OE,
                                     train_counts=audit[dataset]["train_domain_counts"])
                if scores["model_hash"] != compact["identity"]["model_hash"]:
                    raise ValueError("Test model differs from the authorized selected state")
                identity = _identity(job, readout, validation, split="test", authorization=receipt["authorization_id"])
                item = dict(identity, **{key: val for key, val in scores.items() if key not in identity})
                selected.append(item)
                cells.extend(_cell_tables(scores, identity))
                all_scores[dataset, spec["method_id"], spec["role"], spec["seed"], readout] = item
                del model
        _, matrix, _, _ = load_plan(roster["plan"])
        paired, summary = _paired(matrix, all_scores, sorted(audit))
        for filename, rows in (("SELECTED", selected), ("SIX_CELL", cells), ("PAIRED_SEED", paired),
                               ("PAIRED_SUMMARY", summary)):
            _table(output / f"TEST_{filename}.csv", rows)
        write(artifacts / "TEST_COMPLETION.json", dict(study_id=STUDY, status="COMPLETE",
                                                       freeze_hash=binding["freeze_hash"],
                                                       authorization_id=receipt["authorization_id"],
                                                       stop_hash=receipt["stop_hash"], readouts=len(selected)))
    return read(artifacts / "TEST_COMPLETION.json")
