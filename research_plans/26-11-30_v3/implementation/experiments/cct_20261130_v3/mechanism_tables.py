"""Registered §06 numerical exports from committed Train/Validation evidence."""

from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.conditional_history_shared_update_20261122.protocol import read, sha, write

from .protocol import L2_ARMS, L2_EPOCHS, M3OE, STUDY, digest

RELATION_EPOCHS = (5, 10, 50)
RELATION_SIZE = 2048
SIX = tuple(str(i) for i in range(6))
HASH_KEYS = ("run_id", "slot_id", "config_hash", "source_hash", "data_hash", "scope_hash")
WINDOW_KEYS = ("study_id", "experiment_id", "method_id", "role", "dataset", "seed", "readout", "split",
               *HASH_KEYS, "physical_slot_id", "evidence_id", "selected_epoch", "selected_global_step",
               "model_hash", "macro_auc", "macro_logloss", "window", "first_epoch", "last_epoch",
               "window_status", "reference_method_id", "reference_role", "reference_run_id",
               "reference_selected_epoch", "delta_macro_auc", "delta_macro_logloss", "minimum_cell_delta_auc")
PARQUET_SCHEMAS = {
    "gradient_components": ("component", "comparison", "norm", "cosine", "component_absent", "update_norm"),
    "adam_shadow": ("branch", "source_cell", "receiver_cell", "update_norm", "margin_change",
                    "on_matches_actual", "ema_identity_error"),
    "pair_effects": ("branch", "receiver_cell", "position", "pair_hash", "margin", "a", "p", "derivative",
                     "count", "a_rms", "derivative_mean", "positive_logit_change", "negative_logit_change",
                     "actual_margin_change", "jvp_training_graph", "jvp_residual"),
    "history_organization": ("history_group", "source_cell", "receiver_cell", "old_clock", "new_clock",
                             "state_count", "pair_count", "event_ess", "effective_df", "age_global",
                             "age_epoch", "age_event", "within_trace", "between_trace", "within_cross_norm",
                             "between_cross_norm", "bank_hash", "position_hash"),
}
INTEGER = {"seed", "epoch", "global_step", "n_cell", "source_cell", "receiver_cell", "position", "count",
           "history_group", "old_clock", "new_clock", "state_count", "pair_count"}
FLOAT = {"alpha_pair", "lambda_cct", "reference_lambda", "omega", "pi", "Z", "norm", "cosine", "update_norm",
         "margin_change", "ema_identity_error", "margin", "a", "p", "derivative", "a_rms", "derivative_mean",
         "positive_logit_change", "negative_logit_change", "actual_margin_change", "jvp_training_graph", "jvp_residual",
         "event_ess", "effective_df", "age_global", "age_epoch", "age_event", "within_trace", "between_trace",
         "within_cross_norm", "between_cross_norm"}
BOOL = {"component_absent", "on_matches_actual"}
COMMON = ("study_id", "dataset", "seed", "method_id", "role", *HASH_KEYS, "physical_slot_id", "evidence_id",
          "split", "epoch", "global_step", "batch_row_hash", "pre_state_hash", "anchor", "readout", "record_type",
          "status", "group", "alpha_pair", "lambda_cct", "reference_lambda", "omega", "pi", "Z", "payload_json")


def _arrow_schema(fields):
    return pa.schema((key, pa.int64() if key in INTEGER else pa.float64() if key in FLOAT else
                      pa.bool_() if key in BOOL else pa.string()) for key in (*COMMON, *fields))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _put(tables, table, row, payload, **values):
    tables[table].append(dict(row, **values, payload_json=_json(payload)))


def _exact_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _cohort(score, expected):
    cohort = [(score[f"d{c // 2}t{c % 2}_count"], score[f"d{c // 2}t{c % 2}_positive"])
              for c in range(6)]
    if any((type(n) is not int or type(p) is not int or not 0 < p < n) for n, p in cohort):
        raise ValueError("Mechanism evidence lacks six valid Validation cohorts")
    if cohort != expected:
        raise ValueError("Mechanism evidence differs from the audited six Validation cohorts")


def _data_evidence(artifacts, plan, dataset, relationship):
    from .data import load_train_validation
    from .diagnostics import _relation_draws
    from .pairs import keyed_rng, ordered_ids_hash

    bundle = load_train_validation(dataset, artifacts / "DATA_AUDIT.json", plan=plan)
    validation, train = [], []
    for cell in range(6):
        d, t = divmod(cell, 2)
        for split, x, y in ((validation, bundle.val_x, bundle.val_y), (train, bundle.train_x, bundle.train_y)):
            labels = y[x[:, -1] == d, t]
            split.append((len(labels), int(labels.sum())))
    probes = {}
    if relationship:
        draws = _relation_draws(bundle)
        if set(draws) != set(range(6)):
            raise ValueError("The audited Train population lacks a six-cell relationship probe")
        for cell, sampled in draws.items():
            ids = bundle.train_row_ids[sampled]
            probes[str(cell)] = dict(pair_hash=ordered_ids_hash(ids), unique_pairs=len(np.unique(ids, axis=0)),
                                     unique_endpoints=len(np.unique(ids)))
    panels = {}
    if relationship:
        ctx = dict(dataset=dataset, seed=91031, epoch=0, global_step=0)
        for split, x, y, rows in (
            ("train", bundle.train_x, bundle.train_y, bundle.train_row_ids),
            ("validation", bundle.val_x, bundle.val_y, bundle.val_row_ids)
        ):
            domains = panels[split] = {}
            for d in range(3):
                eligible = np.flatnonzero(x[:, -1] == d)
                rng = keyed_rng("CCT-PANEL-v1", ctx, d, split)
                idx = eligible[rng.choice(len(eligible), min(4096, len(eligible)), replace=False)]
                cells = {}
                for t in range(2):
                    labels = y[idx, t]
                    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
                    cells[str(t)] = dict(n_pos=len(pos), n_neg=len(neg))
                    if len(pos) and len(neg):
                        pair_rng = keyed_rng("CCT-PANEL-PAIR-v1", ctx, 2*d+t, split)
                        pi, ni = pair_rng.choice(pos, 2048), pair_rng.choice(neg, 2048)
                        cells[str(t)]["pair_hash"] = ordered_ids_hash(np.column_stack((rows[idx[pi]], rows[idx[ni]])))
                domains[str(d)] = dict(row_hash=ordered_ids_hash(rows[idx]), cells=cells)
    return dict(data_hash=bundle.identity["data_hash"], train=train, validation=validation, probes=probes,
                panels=panels, train_rows=bundle.identity["split_rows"]["train"])


def _relationship_probes(result, spec, expected):
    probes = {}
    if not expected:
        return probes
    required = {(epoch, r) for r in spec["readouts"]
                for epoch in (*RELATION_EPOCHS, result["selected"][r]["selected_epoch"])}
    for record in result["curve"]:
        epoch = record["epoch"]
        for readout, cells in record["relationships"].items():
            if readout not in spec["readouts"] or set(cells) != set(SIX):
                raise ValueError("Relationship probe lacks a registered readout or one of six cells")
            score = record["validation"][readout]
            if not _exact_hash(score["model_hash"]):
                raise ValueError("Relationship probe lacks its Validation model identity")
            for cell, probe in cells.items():
                values = np.asarray(probe["margins"], dtype=np.float64)
                if values.shape != (RELATION_SIZE,) or not np.isfinite(values).all():
                    raise ValueError("Relationship probe lacks 2,048 finite margins")
                if any(probe[key] != value for key, value in expected[cell].items()):
                    raise ValueError("Relationship probe differs from the ordered audited Train pairs")
            if (epoch, readout) in required:
                probes[epoch, readout] = dict(epoch=epoch, global_step=record["global_step"],
                                               model_hash=score["model_hash"], cells=cells)
    if set(probes) != required:
        raise ValueError("Relationship evidence lacks the fixed or actual selected epoch for a readout")
    return probes


def _record_steps(root, epoch, source, previous_step):
    path = (root / epoch["step_log"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Committed step log points outside its trajectory")
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    steps = list(range(previous_step + 1, epoch["global_step"] + 1))
    if len(rows) != len(steps) or len(rows) != epoch["resources"]["steps"] or not rows:
        raise ValueError("Committed epoch has a missing or duplicate update record")
    for batch, (row, step) in enumerate(zip(rows, steps, strict=True), 1):
        ctx = row["context"]
        wanted = dict(epoch=epoch["epoch"], phase=epoch["phase"], dataset=source["dataset"],
                      seed=source["seed"], global_step=step, batch=batch, last_batch=batch == len(rows))
        if any(ctx[key] != value for key, value in wanted.items()) or not _exact_hash(row["row_id_hash"]):
            raise ValueError("Committed step provenance differs from the registered trajectory")
    size = source["config"]["batch_size"]
    natural_batches = [min(size, epoch["rows"] - offset) for offset in range(0, epoch["rows"], size)]
    if [row["rows"] for row in rows] != natural_batches:
        raise ValueError("Committed update support differs from the natural epoch batches")
    return rows


def _balanced(context, cells, events, mode):
    from types import SimpleNamespace

    from .controls import pooled_positions
    from .pairs import ordered_ids_hash

    route = pooled_positions(mode, {int(c): SimpleNamespace(M=data["pair_count"]) for c, data in cells.items()},
                             context)
    if set(events) != {str(r) for r in route}:
        raise ValueError("Balanced history differs from the all-six-valid clock")
    banks = {}
    for source in sorted(cells) if route else ():
        bank = np.concatenate([sources[int(source)] for sources in route.values() if int(source) in sources])
        if len(bank) != 252 or len(set(bank)) != 252:
            raise ValueError("Balanced history source does not supply 252 distinct positions")
        banks[source] = ordered_ids_hash(bank)
    for receiver, sources in route.items():
        event = events[str(receiver)]["support"]
        counts = {str(s): len(indices) for s, indices in sources.items()}
        hashes = {str(s): ordered_ids_hash(indices) for s, indices in sources.items()}
        if (event["source_positions"] != counts or event["position_hashes"] != hashes
                or event["pair_count"] != 252 or sum(counts.values()) != 252):
            raise ValueError("Balanced producer and registered receiver route differ")
    return banks


def _state_step(cfg, context, diagnostics, clocks, last_seen, *, rows):
    from .history import group_map

    cells = diagnostics.get("cells", {})
    events = diagnostics.get("history_events", {})
    weights = diagnostics.get("cell_weights", {})
    if not isinstance(cells, dict) or not isinstance(events, dict):
        raise ValueError("Malformed cell or history-event diagnostic evidence")
    # Legacy A21 has its own sampling and optimizer-history receipts.
    if "cell_weights" in diagnostics:
        if (set(cells) != set(weights) or set(cells) - set(SIX)
                or set(cells) != {str(c) for c in diagnostics["effective_cells"]}):
            raise ValueError("Recorded PAIR cohort and loss weights differ")
        for cell, current in cells.items():
            n, n_pos, n_neg = (current[k] for k in ("n_cell", "n_pos", "n_neg"))
            if (n != n_pos + n_neg or not 0 < n_pos < n or n > rows
                    or current["pair_count"] != cfg["M"] or not _exact_hash(current["pair_hash"])):
                raise ValueError("Recorded PAIR support differs from the registered current batch")
        mass = sum(c["n_cell"] for c in cells.values())
        if (not isclose(diagnostics["valid_natural_mass"], mass / (2 * rows), abs_tol=1e-14)
                or any(not isclose(weights[cell], c["n_cell"] / mass if cfg["aggregation"] == "natural"
                                   else 1 / len(cells), abs_tol=1e-14) for cell, c in cells.items())):
            raise ValueError("Recorded natural cohort mass or auxiliary weights differ")
    step = context["global_step"]
    readers = defaultdict(list)
    for cell, current in cells.items():
        if "old_clock" not in current:
            continue
        group = str(current["history_group"])
        if (current["old_clock"] != clocks[group] or current["last_global_step"] != last_seen[group]
                or current["old_clock"] > 0 and current["last_global_step"] >= step
                or current.get("prequential") and (not current["old_clock"] or current["prequential"]["count"]
                                                   != current["pair_count"])):
            raise ValueError("History read differs from the previous committed event clock")
        readers[group].append(cell)
    mode = cfg["history_group"]
    banks = _balanced(context, cells, events, cfg["source_pool"]) if mode == "BALANCED" else {}
    if mode == "BALANCED":
        if any(group != cell for group, group_cells in readers.items() for cell in group_cells):
            raise ValueError("Balanced history must read one predictor per receiving cell")
    else:
        mapping = group_map(mode)
        if any(int(group) != mapping[int(c)] for group, group_cells in readers.items() for c in group_cells):
            raise ValueError("Native history reader groups differ from the registered organization")
        if set(events) != set(readers):
            raise ValueError("Each native history group with a valid reader must write exactly once")
    for group, event in events.items():
        if (event["old_clock"] != clocks[group] or event["new_clock"] != clocks[group] + 1
                or (event["pre_model_step"], event["read_step"], event["write_step"]) != (step - 1, step, step)
                or not _exact_hash(event["pre_update_moment_hash"])):
            raise ValueError("History event must read old state and advance exactly once after the update")
        if mode != "BALANCED":
            support = event["support"]
            if (set(support["cells"]) != {int(cell) for cell in readers[group]}
                    or support["pair_count"] != sum(cells[cell]["pair_count"] for cell in readers[group])):
                raise ValueError("Native group contribution differs from its valid source cells")
        clocks[group], last_seen[group] = event["new_clock"], step
    return banks


def _diagnostic_rows(tables, summary, spec, row, step, banks):
    diag = step["diagnostics"]
    cells, weights = diag.get("cells", {}), diag.get("cell_weights", {})
    update = diag.get("L1", {})
    if update:
        row = dict(row, anchor="EPOCH_FINAL")
    for group, record in (("ALL", update), *update.get("parameter_groups", {}).items()):
        for component, norm in record.get("norms", {}).items():
            _put(tables, "gradient_components", row, {},
                 record_type="COMPONENT_NORM", group=group, component=component, norm=norm,
                 component_absent=component in update.get("component_absent", ()),
                 update_norm=(update.get("actual_update_norm") if group == "ALL" else
                              update.get("actual_update_by_group", {}).get(group)))
        for comparison, cosine in record.get("cosine", {}).items():
            _put(tables, "gradient_components", row, {}, record_type="COMPONENT_COSINE",
                 group=group, comparison=comparison, cosine=cosine)
    for field in ("projection_fidelity", "organization"):
        if detail := update.get(field):
            _put(tables, "history_organization", row, detail, record_type=field.upper())
    state_count = {"CELL": 6, "BALANCED": 6, "GLOBAL": 1, "DOMAIN": 3, "TASK": 2}[spec["config"]["history_group"]]
    for cell, record in (cells or {None: {}}).items():
        natural = record.get("n_cell", 0) / (2 * step["rows"]) if cell is not None else None
        weighted = dict(row, omega=weights.get(cell), pi=natural, Z=diag.get("valid_natural_mass"))
        summary.write(_json(dict(weighted, cell=None if cell is None else int(cell),
                                 phase=step["context"]["phase"], rows=step["rows"], loss=step["loss"],
                                 real_loss=step["real_loss"], counts=step["counts"], cell_diagnostics=record,
                                 step_diagnostics={k: v for k, v in diag.items() if k not in ("cells", "L1", "L2")})) + "\n")
        if cell is None:
            continue
        aux = dict(weighted, record_type="CELL_AUXILIARY")
        _put(tables, "gradient_components", aux, {"cell": int(cell), "n_cell": record["n_cell"]})
        for values in record.get("confidence_bins", []):
            _put(tables, "pair_effects", weighted, values, record_type="CONFIDENCE_BIN", receiver_cell=int(cell),
                 count=values["count"], a_rms=values["a_rms"], derivative_mean=values["derivative_mean"],
                 pair_hash=record["pair_hash"])
        if sample := record.get("sample"):
            positions = sample["positions"]
            if len(positions) != min(64, record["pair_count"]) or sorted(set(positions)) != positions or (
                    positions[0] < 0 or positions[-1] >= record["pair_count"] or not _exact_hash(sample["hash"])):
                raise ValueError("Anchor sample differs from the registered 64-position rule")
            derivatives = sample.get("derivative", [None] * len(positions))
            for index, m, a, p, d in zip(positions, sample["margin"], sample["a"], sample["p"],
                                         derivatives, strict=True):
                _put(tables, "pair_effects", weighted, {"sample_hash": sample["hash"]},
                     record_type="SAMPLED_PAIR", receiver_cell=int(cell), position=index,
                     pair_hash=record["pair_hash"], margin=m, a=a, p=p, derivative=d)
        if "old_clock" in record:
            event = diag["history_events"].get(str(record["history_group"]))
            _put(tables, "history_organization", weighted, dict(cell=record, event=event),
                 record_type="PREDICTOR", receiver_cell=int(cell), history_group=record["history_group"],
                 state_count=state_count, old_clock=record["old_clock"],
                 new_clock=event["new_clock"] if event else record["old_clock"],
                 pair_count=record["pair_count"], event_ess=record["event_ess"],
                 effective_df=(record.get("spectrum") or {}).get("effective_degrees_of_freedom"),
                 age_global=record["history_mean_global_age"], age_epoch=record["history_mean_epoch_age"],
                 age_event=record["history_mean_cell_event_age"],
                 **{key: record.get(key) for key in ("within_trace", "between_trace",
                                                      "within_cross_norm", "between_cross_norm")})
    for receiver, event in diag.get("history_events", {}).items():
        route = event["support"]
        for source, count in route.get("source_positions", {}).items():
            _put(tables, "history_organization", row, event, record_type="BALANCED_ROUTE",
                 history_group=int(receiver), source_cell=int(source), receiver_cell=int(receiver),
                 state_count=6, old_clock=event["old_clock"], new_clock=event["new_clock"],
                 pair_count=count, bank_hash=banks[source], position_hash=route["position_hashes"][source])


def _shadow(tables, base, diagnostic, cells, expected_panel, *, post_on=None):
    status = diagnostic["status"]
    if not _exact_hash(base["pre_state_hash"]):
        raise ValueError("Adam anchor lacks a verified prestate hash")
    base = dict(base, status=status)
    if status == "NO_VALID_PAIRS":
        _put(tables, "adam_shadow", base, {}, record_type="ANCHOR_STATUS")
        return
    hashes = diagnostic.get("on_state_hashes", {})
    if status != "COMPLETE" or diagnostic.get("on_matches_actual") is not True or not all(
            _exact_hash(hashes.get(key)) for key in ("model", "optimizer", "ema")):
        raise ValueError("Adam ON branch lacks verified actual-state parity")
    if post_on is not None and any(hashes[key] != post_on.get(key) for key in hashes):
        raise ValueError("Selected Adam ON diagnostics differ from the executed replay signature")
    panel = diagnostic["panel"]
    if set(panel) != {"online_on", "online_off", "ema_on", "ema_off"}:
        raise ValueError("Adam shadow lacks the registered Online and EMA panel branches")
    for branch in panel.values():
        if set(branch) != set(expected_panel):
            raise ValueError("Adam shadow panel lacks a registered Train or Validation split")
        for split, domains in expected_panel.items():
            if set(branch[split]) != set(domains):
                raise ValueError("Adam shadow panel lacks a registered cohort")
            for d, expected in domains.items():
                actual = branch[split][d]
                if actual["row_hash"] != expected["row_hash"] or set(actual["cells"]) != set(expected["cells"]):
                    raise ValueError("Adam shadow panel differs from the audited cohort rows")
                for task, cell in expected["cells"].items():
                    if any(actual["cells"][task].get(key) != value for key, value in cell.items()):
                        raise ValueError("Adam shadow panel differs from the audited evaluation pairs")
    _put(tables, "adam_shadow", base,
         {k: v for k, v in diagnostic.items() if k not in ("on", "off", "alternatives", "source_to_receiver", "receiver")},
         record_type="ON_MINUS_OFF", on_matches_actual=True, update_norm=diagnostic["marginal_update_norm"],
         ema_identity_error=diagnostic.get("ema_identity_error"))
    for branch in ("on", "off"):
        state = diagnostic[branch]
        mask = diagnostic[f"{branch}_none_mask"]
        if len(set(mask)) != len(mask) or not set(mask).issubset(state["steps"]):
            raise ValueError("Adam none-mask lacks its private parameter steps")
        _put(tables, "adam_shadow", base, dict(state, none_mask=mask), record_type="ADAM_BRANCH",
             branch=branch, update_norm=state["update_norm"])
    for branch, detail in diagnostic["alternatives"].items():
        _put(tables, "adam_shadow", base, detail, record_type="DOSE_CONTROL", branch=branch,
             update_norm=detail.get("raw_update_norm"))
    for group, sources in diagnostic["source_to_receiver"].items():
        for source, receivers in sources.items():
            for receiver, value in receivers.items():
                _put(tables, "adam_shadow", base, {}, record_type="SOURCE_REMOVAL", group=group, branch=source,
                     source_cell=None if source == "ALL" else int(source), receiver_cell=int(receiver),
                     margin_change=value)
    outcomes = ("positive_logit_change", "negative_logit_change", "actual_margin_change",
                "jvp_training_graph", "jvp_residual")
    for cell, detail in diagnostic["receiver"].items():
        sampled = cells[cell]["sample"]
        effect = detail["sample"]
        positions = sampled["positions"]
        if effect["positions"] != positions or effect["hash"] != sampled["hash"]:
            raise ValueError("Adam receiver effects differ from the registered sampled positions")
        _put(tables, "pair_effects", base, {k: v for k, v in detail.items() if k != "sample"},
             record_type="ON_MINUS_OFF", receiver_cell=int(cell),
             **{key: detail.get(key, {}).get("mean") for key in outcomes})
        for i, position in enumerate(positions):
            _put(tables, "pair_effects", base, {"sample_hash": sampled["hash"]}, record_type="SAMPLED_ADAM_EFFECT",
                 receiver_cell=int(cell), position=position, pair_hash=cells[cell]["pair_hash"],
                 a=sampled["a"][i], p=sampled["p"][i], derivative=sampled["derivative"][i],
                 **{key: effect[key][i] for key in outcomes if key in effect})


def _accumulate(total, key, value, weight=1):
    if value is not None:
        n, s = total[key]
        total[key] = n + weight, s + value * weight


def _step_mechanism(totals, step):
    diag = step["diagnostics"]
    for cell, record in diag.get("cells", {}).items():
        cohort = f"d{int(cell) // 2}t{int(cell) % 2}"
        for prefix, key in (("preq", "prequential"), ("lagged_preq", "lagged_prequential")):
            if pred := record.get(key):
                for source, name in (("squared_error_raw", "sse_raw"), ("squared_error_clip", "sse_clip"),
                                     ("squared_error_history_mean", "sse_mean"), ("count", "count")):
                    _accumulate(totals, f"{prefix}_{name}", pred[source])
                    _accumulate(totals, f"{prefix}_{cohort}_{name}", pred[source])
        _accumulate(totals, "a_mean_square", record["rms_a"] ** 2, record["pair_count"])
        _accumulate(totals, f"{cohort}_a_mean_square", record["rms_a"] ** 2, record["pair_count"])
        for source, name in (("history_mean_global_age", "step_age"), ("history_mean_epoch_age", "epoch_age"),
                             ("history_mean_cell_event_age", "event_age"),
                             ("aux_direction_reversal_fraction", "reversal_fraction")):
            _accumulate(totals, f"{cohort}_{name}", record.get(source))
    _accumulate(totals, "reversal_mass", diag.get("aux_direction_reversal_mass"))
    norms = diag.get("L1", {}).get("norms", {})
    if norms.get("BCE") and "HISTORY" in norms:
        _accumulate(totals, "history_bce_gradient_ratio", norms["HISTORY"] / norms["BCE"])
    _accumulate(totals, "adam_marginal_update_norm", diag.get("L2", {}).get("marginal_update_norm"))


def _window_values(ep_totals, end, start=1, selected=None):
    total = defaultdict(lambda: (0, 0.))
    for epoch in range(start, end + 1):
        for key, (n, val) in ep_totals[epoch].items():
            n0, val0 = total[key]
            total[key] = n0 + n, val0 + val
    if selected and start <= selected["epoch"] <= end and selected["epoch"] not in L2_EPOCHS:
        _accumulate(total, "adam_marginal_update_norm", selected["diagnostics"].get("marginal_update_norm"))
    row = {}
    cohorts = tuple(f"_d{d}t{t}" for d in range(3) for t in range(2))
    for prefix in (f"{name}{c}" for name in ("preq", "lagged_preq") for c in ("", *cohorts)):
        n = total[f"{prefix}_count"][1]
        raw, clipped, baseline = (total[f"{prefix}_{name}"][1] for name in ("sse_raw", "sse_clip", "sse_mean"))
        row.update({f"{prefix}_pairs": int(n), f"{prefix}_mse_raw": raw / n if n else None,
                    f"{prefix}_mse_clip": clipped / n if n else None,
                    f"{prefix}_r2_vs_history_mean": 1 - raw / baseline if baseline else None})
    for key, (n, val) in total.items():
        if not key.startswith(("preq_", "lagged_preq_")):
            row[key] = val / n if n else None
            if key in ("history_bce_gradient_ratio", "adam_marginal_update_norm"):
                row[f"{key}_anchors"] = n
    for key in tuple(row):
        if key.endswith("a_mean_square"):
            row[key.removesuffix("a_mean_square") + "a_rms"] = sqrt(row.pop(key))
    return row


def _relation_counts(early, late):
    def counts(threshold):
        a = np.where(early > threshold, 1, np.where(early < -threshold, -1, 0))
        b = np.where(late > threshold, 1, np.where(late < -threshold, -1, 0))
        names = {-1: "error", 0: "tie", 1: "correct"}
        transitions = {f"{names[i]}_to_{names[j]}": int(np.count_nonzero((a == i) & (b == j)))
                       for i in names for j in names}
        return dict(transitions, historical_correct=int(np.count_nonzero(a == 1)),
                    historical_error=int(np.count_nonzero(a == -1)), historical_tie=int(np.count_nonzero(a == 0)),
                    historical_correct_set_hash=digest(np.flatnonzero(a == 1).tolist()))
    robust = {f"robust_{key}": value for key, value in counts(.001).items()}
    strict = counts(0.)
    correct, errors = strict["historical_correct"], strict["historical_error"]
    return dict(strict, **robust, denominator=len(early),
                retention_rate=strict["correct_to_correct"] / correct if correct else None,
                correction_rate=strict["error_to_correct"] / errors if errors else None,
                net_correction_fraction=(strict["error_to_correct"] - strict["correct_to_error"]) / len(early))


def _relationships(entry, reference, readout, endpoint):
    identity, own = entry["identities"][readout], entry["probes"]
    if not own:
        return
    for mode, history in (("each_arm_origin", entry), ("shared_reference_origin", reference)):
        if history is None or not history["probes"] or readout not in history["identities"]:
            continue
        for first in (5, 10):
            for kind, last in endpoint:
                a, b = history["probes"][first, readout], own[last, readout]
                for cell in SIX:
                    origin, end = a["cells"][cell], b["cells"][cell]
                    if origin["pair_hash"] != end["pair_hash"]:
                        raise ValueError("Relationship windows require the same ordered Train probe")
                    row = dict(identity, window=kind, origin_mode=mode, first_epoch=first, last_epoch=last,
                               origin_step=a["global_step"], end_step=b["global_step"], window_length=last-first,
                               origin_model_hash=a["model_hash"], end_model_hash=b["model_hash"],
                               origin_run_id=history["identities"][readout]["run_id"],
                               origin_method_id=history["identities"][readout]["method_id"],
                               domain_id=int(cell) // 2, task_id=int(cell) % 2, pair_hash=origin["pair_hash"],
                               unique_pairs=origin["unique_pairs"], unique_endpoints=origin["unique_endpoints"],
                               denominator=len(origin["margins"]),
                               window_status="FORWARD" if last > first else "NOT_FORWARD_WINDOW")
                    if last > first:
                        row.update(_relation_counts(np.asarray(origin["margins"]), np.asarray(end["margins"])))
                    yield row


def _trajectory(artifacts, entry, evidence, writers, summary):
    job, result = entry["job"], entry["result"]
    spec, physical = job["spec"], job["physical_spec"]
    cfg = spec["config"]
    root = artifacts / job["directory"]
    if (evidence["data_hash"] != spec["data_hash"] or any(physical[key] != spec[key]
            for key in ("run_id", "dataset", "seed", "source_hash", "data_hash", "scope_hash", "config_hash"))):
        raise ValueError("Mechanism trajectory differs from its frozen numerical source, state or cohort")
    needs_l2 = spec["method_id"] in L2_ARMS and bool(cfg["alpha_pair"] or cfg["lambda_cct"] or cfg["gamma"])
    anchor_by_epoch = {}
    for name, score in result["selected"].items():
        _cohort(score, evidence["validation"])
    for record in result.get("selected_prestep_l2", ()):
        epoch = record["epoch"]
        if epoch in anchor_by_epoch or record["status"] != "L2_COMPLETE" or not record["readouts"]:
            raise ValueError("Selected L2 requires one verified replay per selected epoch")
        anchor_by_epoch[epoch] = record
    provenance = {key: spec[key] for key in HASH_KEYS}
    reference = (physical.get("dose_reference") or {}).get("lambda_cct")
    base = dict(provenance, study_id=STUDY, dataset=spec["dataset"], seed=spec["seed"], method_id=spec["method_id"],
                role=spec["role"], physical_slot_id=physical["slot_id"], evidence_id=entry["execution_id"],
                split="train", alpha_pair=cfg["alpha_pair"], lambda_cct=cfg["lambda_cct"], reference_lambda=reference)
    previous_step = sum(row["steps"] for row in result["resources"] if row["phase"] == "search")
    clocks, last_seen = defaultdict(int), defaultdict(lambda: -1)
    totals, replay_by_readout, views = {}, {}, {}
    for epoch in result["curve"]:
        number = epoch["epoch"]
        if epoch["rows"] != evidence["train_rows"] or not _exact_hash(epoch["order_hash"]):
            raise ValueError("Mechanism epoch differs from the audited Train cohort")
        for score in epoch["validation"].values():
            _cohort(score, evidence["validation"])
        steps = _record_steps(root, epoch, physical, previous_step)
        records = defaultdict(list)
        totals[number] = defaultdict(lambda: (0, 0.))
        for step in steps:
            ctx = step["context"]
            diag = step["diagnostics"]
            banks = _state_step(cfg, ctx, diag, clocks, last_seen, rows=step["rows"])
            if spec["method_id"] in ("X02", "X05", "X06", "X07") and cfg["gaussian"]:
                view = diag.get("gaussian_bce")
                if step["counts"]["extra_view_rows"] > 0 and (not view
                        or not all(view.get(key) is not None for key in ("key", "seed", "dropout_key", "dropout_seed"))
                        or not all(_exact_hash(view.get(key)) for key in ("hash", "dropout_key_hash"))):
                    raise ValueError("Gaussian cross-backbone diagnostic lacks noise and Dropout identities")
                views[number, ctx["batch"]] = step["row_id_hash"], view
            provenance = dict(base, epoch=number, global_step=ctx["global_step"], batch_row_hash=step["row_id_hash"],
                              pre_state_hash=step.get("pre_state_hash"))
            _diagnostic_rows(records, summary, spec, provenance, step, banks)
            _step_mechanism(totals[number], step)
            if fixed := diag.get("L2"):
                if not ctx["last_batch"] or number not in L2_EPOCHS or (
                        epoch.get("last_step_l2") != fixed
                        or epoch.get("last_step_pre_state_hash") != step.get("pre_state_hash")):
                    raise ValueError("Fixed L2 differs from its committed last update")
                _shadow(records, dict(provenance, anchor="FIXED_PRESTEP"), fixed, diag["cells"], evidence["panels"])
        if needs_l2 and number in L2_EPOCHS and not steps[-1]["diagnostics"].get("L2"):
            raise ValueError("Registered fixed L2 evidence is absent")
        if record := anchor_by_epoch.get(number):
            pair_hashes = {c: val["pair_hash"] for c, val in steps[-1]["diagnostics"].get("cells", {}).items()}
            if (len(set(record["readouts"])) != len(record["readouts"])
                    or (record["global_step"], record["row_id_hash"], record["pair_hashes"], record["pre_state_hash"])
                    != (epoch["global_step"], steps[-1]["row_id_hash"], pair_hashes,
                        epoch.get("last_step_pre_state_hash"))):
                raise ValueError("Selected L2 lacks the committed prestate, last batch or current PAIR ordering")
            for readout in record["readouts"]:
                score = result["selected"][readout]
                key = "model" if readout == "online" else "ema"
                if (readout in replay_by_readout or score["selected_epoch"] != number
                        or score["selected_global_step"] != record["global_step"]
                        or record["post_on"][key] != score["model_hash"]):
                    raise ValueError("L2 replay disagrees with the actual selected model or update")
                replay_by_readout[readout] = record
                _shadow(records, dict(provenance, anchor="SELECTED_PRESTEP", readout=readout),
                        record["diagnostics"], steps[-1]["diagnostics"]["cells"], evidence["panels"],
                        post_on=record["post_on"])
        for name, rows in records.items():
            _write_arrow(writers, name, rows)
        previous_step = epoch["global_step"]
    if needs_l2 and set(replay_by_readout) != set(result["selected"]):
        raise ValueError("Registered L2 evidence is absent for a selected readout")
    return totals, replay_by_readout, views


def _write_arrow(writers, name, rows):
    if rows:
        writer = writers[name]
        writer.write_table(pa.Table.from_pylist(rows, schema=writer.schema))


def _matching_pair(entry):
    spec = entry["job"]["spec"]
    method = spec["method_id"]
    if method in ("C03", "C04"):
        return "C04", "matched"
    if method in ("S03", "S04", "S03_PAIR", "S04_PAIR"):
        return method.removesuffix("_PAIR") + "_PAIR", "conditional"
    if method in ("M09", "M10"):
        return "M10", "matched"
    if method in ("G10", "G11"):
        return "G11", "conditional"
    if spec["config"]["gaussian"]:
        return "G01", "matched"
    return "C02", "matched"


def _selected_rows(entries, paired, cohort_evidence):
    rows, relationships, paired_by_source = [], [], defaultdict(list)
    for pair in paired:
        paired_by_source[pair["dataset"], pair["role"], pair["seed"],
                         pair["readout_method"], pair["method_run_id"]].append(pair)
    for key, entry in entries.items():
        dataset, _, role, seed = key
        pair_method, pair_role = _matching_pair(entry)
        pair_ref = entries.get((dataset, pair_method, pair_role, seed))
        for readout, identity in entry["identities"].items():
            end = identity["selected_epoch"]
            length = len(entry["result"]["curve"])
            common_relationship = [] if pair_ref is None or readout not in pair_ref["identities"] else [
                ("common_selected", min(end, pair_ref["identities"][readout]["selected_epoch"]))]
            # Common selected epochs can be neither arm's own best. The fixed probes still
            # supply the common E50 comparison, while common-prefix mechanisms use every step.
            endpoints = [("own_selected", end), ("fixed", 50)] if entry["probes"] else []
            endpoints.extend((kind, last) for kind, last in common_relationship
                             if (last, readout) in entry["probes"])
            observed = []
            if entry["probes"]:
                endpoints.append(("fixed", 10))
                observed = list(_relationships(entry, pair_ref, readout, endpoints))
                relationships.extend(observed)
            own_relations = [row for row in observed if row["origin_mode"] == "each_arm_origin"]
            score = entry["result"]["selected"][readout]
            train, validation = (cohort_evidence[dataset][name] for name in ("train", "validation"))
            base = dict(identity, **{key: score[key] for key in ("macro_auc", "macro_logloss")})
            for c, (train_support, val_support) in enumerate(zip(train, validation, strict=True)):
                cell = f"d{c // 2}t{c % 2}"
                base.update({f"{cell}_train_count": train_support[0], f"{cell}_train_positive": train_support[1],
                             f"{cell}_train_positive_rate": train_support[1] / train_support[0],
                             f"{cell}_validation_count": val_support[0], f"{cell}_validation_positive": val_support[1],
                             f"{cell}_validation_positive_rate": val_support[1] / val_support[0],
                             f"{cell}_selected_auc": score[f"{cell}_auc"],
                             f"{cell}_selected_logloss": score[f"{cell}_logloss"]})
                clean = entries.get((dataset, "C00", "matched", seed))
                if clean:
                    clean_score = clean["result"]["selected"]["fixed_ema"]
                    base.update({f"{cell}_clean_ema_auc": clean_score[f"{cell}_auc"],
                                 f"{cell}_clean_ema_logloss": clean_score[f"{cell}_logloss"]})
            for window, first, last in (("own_selected", 1, end), ("early_5", 1, 5), ("early_10", 1, 10),
                                        ("late_31_50", 31, 50)):
                if last > length:
                    continue
                selected_diagnostic = entry["replay"].get(readout)
                values = _window_values(entry["totals"], last, first, selected_diagnostic)
                status = "NON_PROSPECTIVE" if window.startswith("early") and end <= last else "COMPLETE"
                if window == "own_selected":
                    for origin in (5, 10):
                        for origin_mode, rows_for_origin in (("own", own_relations), ("shared", observed)):
                            needed_mode = "each_arm_origin" if origin_mode == "own" else "shared_reference_origin"
                            applicable = [row["net_correction_fraction"] for row in rows_for_origin
                                          if row["window"] == window and row["first_epoch"] == origin
                                          and row["origin_mode"] == needed_mode and row["window_status"] == "FORWARD"]
                            values[f"relationship_{origin_mode}_e{origin}_net_correction_fraction"] = (
                                sum(applicable) / len(applicable) if applicable else None)
                rows.append(dict(base, window=window, first_epoch=first, last_epoch=last, window_status=status,
                                 **values))
            for pair in paired_by_source[dataset, role, seed, readout, identity["run_id"]]:
                # The comparison ID carries the registered logical role of each endpoint.
                left, right = pair["comparison_id"].split("-vs-")
                ref_method, ref_role, _ = right.split(":")
                if left.split(":")[0] != identity["method_id"]:
                    continue
                ref_key = ("C00", "matched") if ref_method == "B00" else (ref_method, ref_role)
                ref = entries.get((dataset, *ref_key, seed))
                if not ref:
                    continue
                ref_readout = pair["readout_reference"]
                last = min(end, pair["selected_epoch_reference"])
                a = _window_values(entry["totals"], last, selected=entry["replay"].get(readout))
                b = _window_values(ref["totals"], last, selected=ref["replay"].get(ref_readout))
                paired_cells = [v for k, v in pair.items() if k.startswith("delta_d") and k.endswith("_auc")]
                rows.append(dict(base, window="common_selected_prefix", first_epoch=1, last_epoch=last,
                                 window_status="COMPLETE", reference_method_id=ref_method, reference_role=ref_role,
                                 reference_readout=ref_readout, reference_run_id=pair["reference_run_id"],
                                 reference_selected_epoch=pair["selected_epoch_reference"],
                                 delta_macro_auc=pair["delta_macro_auc"], delta_macro_logloss=pair["delta_macro_logloss"],
                                 minimum_cell_delta_auc=min(paired_cells), **a,
                                 **{f"reference_{k}": v for k, v in b.items()},
                                 **{f"delta_{k}": (v - b[k] if v is not None and b.get(k) is not None else None)
                                    for k, v in a.items()}))
    return rows, relationships


def _write_csv(path, rows, keys):
    fields = dict.fromkeys((*keys, *(k for row in rows for k in row)))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(fields), restval="NA")
        writer.writeheader()
        writer.writerows({key: "NA" if value is None else value for key, value in row.items()} for row in rows)


def export_mechanisms(artifacts, output, plan, entries, paired, *, factor_windows=((), ())):
    """Export committed observations and leave scientific claim assignment to the reviewer."""
    from .protocol import execution_id

    diagnostics = artifacts / "diagnostics"
    analysis = output / "analysis"
    diagnostics.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)
    data = {dataset: _data_evidence(artifacts, plan, dataset,
            any(entry["job"]["spec"]["config"]["backbone"] == M3OE
                for key, entry in entries.items() if key[0] == dataset))
            for dataset in sorted({key[0] for key in entries})}
    with ExitStack() as stack:
        diag_tmp = Path(stack.enter_context(TemporaryDirectory(dir=diagnostics)))
        analysis_tmp = Path(stack.enter_context(TemporaryDirectory(dir=analysis)))
        with ExitStack() as files:
            summary = files.enter_context((diag_tmp / "step_summary.jsonl").open("w"))
            writers = {name: files.enter_context(pq.ParquetWriter(
                diag_tmp / f"{name}.parquet", _arrow_schema(fields), compression="zstd"))
                       for name, fields in PARQUET_SCHEMAS.items()}
            for key, entry in entries.items():
                job, result = entry["job"], entry["result"]
                spec, evidence = job["physical_spec"], data[key[0]]
                entry["execution_id"] = execution_id(job)
                entry["probes"] = _relationship_probes(
                    result, spec, evidence["probes"] if spec["config"]["backbone"] == M3OE else {})
                entry["totals"], entry["replay"], entry["gaussian_views"] = _trajectory(
                    artifacts, entry, evidence, writers, summary)
            for (dataset, method, role, seed), entry in entries.items():
                control = {"X02": "X06", "X05": "X07"}.get(method)
                mate = entries.get((dataset, control, role, seed))
                if control and mate is not None and entry["gaussian_views"] != mate["gaussian_views"]:
                    raise ValueError("Cross-backbone Gaussian views differ from the matching PAIR trajectory")
            windows, relationships = _selected_rows(entries, paired, data)
            # Relationship windows are directly queryable in CSV and in the registered effects table.
            for offset in range(0, len(relationships), 4096):
                rows = []
                for row in relationships[offset:offset + 4096]:
                    identity = {k: row[k] for k in (*HASH_KEYS, "study_id", "method_id", "role",
                                                   "dataset", "seed", "readout", "physical_slot_id", "evidence_id")}
                    rows.append(dict(identity, split="train", epoch=row["last_epoch"], global_step=row["end_step"],
                                     record_type="RELATIONSHIP_WINDOW", status=row["window_status"],
                                     pair_hash=row["pair_hash"], receiver_cell=2*row["domain_id"]+row["task_id"],
                                     count=row["denominator"], payload_json=_json(row)))
                _write_arrow(writers, "pair_effects", rows)
        _write_csv(analysis_tmp / "mechanism_selected.csv", windows, WINDOW_KEYS)
        for name, window in (("relationship_selected", "own_selected"), ("relationship_fixed", "fixed"),
                             ("relationship_common_selected", "common_selected")):
            _write_csv(analysis_tmp / f"{name}.csv", [row for row in relationships if row["window"] == window],
                       (*WINDOW_KEYS, "origin_mode", "origin_run_id", "origin_model_hash", "end_model_hash",
                        "domain_id", "task_id", "pair_hash", "denominator"))
        _write_csv(analysis_tmp / "factorial_window_seed.csv", factor_windows[0],
                   ("factorial_id", "dataset", "seed", "window", "first_epoch", "last_epoch", "metric",
                    "interaction", "value"))
        _write_csv(analysis_tmp / "factorial_window_summary.csv", factor_windows[1],
                   ("factorial_id", "dataset", "window", "fixed_epoch", "metric", "interaction", "n", "status"))
        decisions_path = analysis / "mechanism_decisions.json"
        if not decisions_path.exists() or read(decisions_path).get("status") == "PENDING_SCIENTIFIC_REVIEW":
            write(decisions_path, dict(
                study_id=STUDY, status="PENDING_SCIENTIFIC_REVIEW", decisions=[],
                comparison_ids=sorted({row["comparison_id"] for row in paired}),
                source_tables=["mechanism_selected.csv", "relationship_selected.csv", "relationship_fixed.csv",
                               "diagnostics/adam_shadow.parquet"]))
        files = {}
        for temp, dest in ((diag_tmp, diagnostics), (analysis_tmp, analysis)):
            for path in sorted(temp.iterdir()):
                files[f"{dest.name}/{path.name}"] = sha(path)
                path.replace(dest / path.name)
    evidence = dict(study_id=STUDY, schema="cct-mechanism-evidence-v1", files=files,
                    checked_slots=sorted(entry["job"]["spec"]["slot_id"] for entry in entries.values()),
                    mechanism_windows=len(windows), relationship_windows=len(relationships))
    evidence["evidence_hash"] = digest(evidence)
    write(artifacts / "MECHANISM_EVIDENCE.json", evidence)
    return evidence
