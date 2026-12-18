"""Export the prescribed Validation endpoints and seed-paired arithmetic."""
import math

from .history import ARMS, CAP, GROUPS, MODELS, SEEDS, DomainStop, TRAIN_FIELDS, domain_auc, domain_metrics, require
from .replay import exact
from ..ple_protocol_20261218.metrics import mean_defined
from ..ple_protocol_20261218.tables import CELLS, REGIONS, METRICS, region_cells, summaries, write_csv
from ..published_models_20261215.data import read_json
from ..published_models_20261215.runner import sha

SYNC = "sync_selected"
LAST = "sync_last"
ACTUAL = "source_return"
BEST = "source_best"
END = "source_last"
CAP_SELECTED = "sync_cap50_selected"
CAP_LAST = "sync_E50"
ENDPOINTS = (SYNC, LAST, ACTUAL, BEST, END)


def endpoints_for(dataset, arm):
    return ENDPOINTS + (CAP_SELECTED, CAP_LAST) if (dataset, arm) == ("kuairand", "S") else ENDPOINTS


def domain_directory(output, record):
    return output / record["dataset"] / record["arm"] / record["model"] / str(record["seed"]) / f"d{record['physical_domain']}"


def read_attempts(output, record):
    directory = domain_directory(output, record)
    attempts = []
    for path in sorted(directory.glob("attempt_*")):
        result_path = path / "RESULT.json"
        if result_path.is_file():
            result = read_json(result_path)
            attempts.append((path, result))
        else:
            attempts.append((path, {"status": "incomplete", "reason": "No terminal attempt receipt"}))
    return attempts


def checked_replay(group, record, result, receipt):
    """Validate the replay receipt and its stored prefix before using extended metrics."""
    seed, d, L = (record[k] for k in ("seed", "physical_domain", "original_L"))
    require(result["record"] == record and result["source"]["sha256"] == receipt["sha256"]
            and result["initial_verified"] and result["prefix_verified_epochs"] == L,
            "Replay identity or prefix verification mismatch")
    run = group["runs"][seed]
    identity = result["initial_identity"]
    exact("member", run["members"][d], identity["member"])
    exact("initial_state_sha256", run["initial_state_sha256"][d], identity["state_sha256"])
    exact("batch_order_identity", run["batch_order_identity"][d], identity["batch_order_identity"])
    exact("optimizer", group["fits"][seed]["optimizers"][d], identity["optimizer"])
    curve = result["curve"]
    require(len(curve) > L and len(curve) <= CAP, "Replay horizon is invalid")
    stop = DomainStop()
    best_hash = None
    for i, entry in enumerate(curve, 1):
        require(entry["epoch"] == i, "Replay epoch sequence is invalid")
        if i <= L:
            ref = run["curve"][i - 1]
            require(entry["prefix_verified"] and entry["segment"] == "prefix", "Replay prefix not verified")
            exact("training", {k: ref["training"][d][k] for k in TRAIN_FIELDS},
                  {k: entry["training"][k] for k in TRAIN_FIELDS}, i)
            exact("validation", domain_metrics(ref["validation"], d), entry["validation"], i)
            if i in group["peaks"][seed]:
                exact("validation_peak.state_sha256", group["peaks"][seed][i]["state_sha256"][d],
                      entry["state_sha256"], i)
        else:
            require(entry["segment"] == "extension", "Replay extension segment mismatch")
            reference = run["curve"][0]
            expected = reference["training"][d]
            fixed = ("route", "rows", "labels", "updates", "domain_rows")
            exact("training", {k: expected[k] for k in fixed}, {k: entry["training"][k] for k in fixed}, i)
            require(entry["training"]["cumulative_updates"] == i * expected["updates"], "Replay update count mismatch")
            for t in range(2):
                cell = f"d{d}t{t}"
                for field in ("count", "positive", "negative", "positive_rate"):
                    key = f"{cell}_{field}"
                    exact(f"validation.{key}", reference["validation"][key], entry["validation"][key], i)
        terminal = stop.update(i, domain_auc(entry["validation"], d))
        if stop.b == i:
            best_hash = entry["state_sha256"]
        require(terminal == (i == len(curve)), "Replay must terminate at the first source callback decision")
    decision = stop.record()
    require(decision == result["decision"] and decision["status"] == "covered"
            and decision["H"] == len(curve), "Replay source decision mismatch")
    require(result["source_best_state_sha256"] == best_hash
            and result["source_last_state_sha256"] == curve[-1]["state_sha256"]
            and result["returned_state_sha256"] == (best_hash if decision["branch"] == "patience"
                                                    else curve[-1]["state_sha256"]), "Replay returned state hash mismatch")
    return curve, decision


def domain_source(output, group, record, receipt):
    attempts = read_attempts(output, record)
    detail = [dict(path=str(path), status=item["status"], reason=item.get("reason"),
                   elapsed_seconds=item.get("elapsed_seconds")) for path, item in attempts]
    base = record | dict(attempts=detail, original_status=record["status"], original_observed_epochs=record["observed_epochs"],
                         source=None, result_sha256=None, actual_replay_seconds=None)
    d = record["physical_domain"]
    run = group["runs"][record["seed"]]
    if record["status"] == "covered":
        require(not attempts, "An already covered domain has replay attempts")
        return run["curve"], base | dict(source="original", final_status="covered")
    if record["status"] == "unavailable":
        return None, base | dict(final_status="unavailable")
    completed = [(path, item) for path, item in attempts if item["status"] == "complete"]
    require(len(completed) <= 1, "Multiple effective replays for one domain")
    if completed:
        path, result = completed[0]
        try:
            curve, decision = checked_replay(group, record, result, receipt)
        except (ValueError, KeyError, TypeError) as error:
            return None, base | dict(final_status="unavailable", reason=str(error))
        return curve, base | decision | dict(source="replay", final_status="covered",
                                               result_sha256=sha(path / "RESULT.json"),
                                               actual_replay_seconds=result["elapsed_seconds"],
                                               original_status=record["status"])
    reason = attempts[-1][1].get("reason") if attempts else "Pending prescribed replay"
    return None, base | dict(final_status="unavailable" if attempts else "censored", reason=reason)


def cell_rows(group, run, sources, endpoint):
    L = run["last_epoch"]
    sync_cap = None
    if endpoint == CAP_SELECTED:
        # A naturally completed original prefix shorter than E50 is sufficient only after patience.
        if L >= CAP or run["stop_reason"] == "patience":
            sync_cap = max(run["curve"][:CAP], key=lambda e: e["validation"]["macro_auc"])["epoch"]
    cells = {}
    for d, (curve, decision) in enumerate(sources):
        if endpoint == SYNC:
            e, chosen, source = run["selection"]["epoch"], run["curve"], "original"
        elif endpoint == LAST:
            e, chosen, source = L, run["curve"], "original"
        elif endpoint in (CAP_SELECTED, CAP_LAST):
            e = sync_cap if endpoint == CAP_SELECTED else CAP if L >= CAP else None
            chosen, source = run["curve"], "original"
        else:
            e = decision[{ACTUAL: "r", BEST: "b", END: "H"}[endpoint]] if curve is not None else None
            chosen, source = curve, decision["source"]
        role = group["population"].manifest["physical_domains"][d]["roles"]
        for t in range(2):
            c = f"d{d}t{t}"
            item = dict(epoch=e, source=source if e is not None else None, H=decision["H"], b=decision["b"],
                        r=decision["r"], branch=decision["branch"], non_improvement=decision["non_improvement"],
                        domain_status=decision["final_status"], train_rows=role["train"]["rows"],
                        train_positive_rate=role["train"]["positive_rate"][t])
            # Support is fixed even if the chosen endpoint is unavailable.
            support = run["curve"][0]["validation"]
            item.update({field: support[f"{c}_{field}"] for field in ("count", "positive", "negative", "positive_rate")})
            if e is not None and chosen is not None:
                entry = chosen[e - 1]
                training = entry["training"][d] if isinstance(entry["training"], list) else entry["training"]
                item.update(auc=entry["validation"][f"{c}_auc"], logloss=entry["validation"][f"{c}_logloss"],
                            train_bce=training["objective"]["loss"], train_task_bce=training["objective"].get(f"task{t}_bce"),
                            cumulative_updates=training["cumulative_updates"])
            cells[c] = item
    return cells


def aggregate(cells, region):
    selected = region_cells(region)
    chosen = [cells.get(c, {}) for c in selected]
    output = {}
    for name in METRICS:
        values = [item.get(name) for item in chosen]
        output[name] = (math.fsum(values) / len(values) if name == "auc" and region == "macro" and None not in values
                        else mean_defined(values))
    output["covered_cells"] = sum(item.get("auc") is not None for item in chosen)
    output["planned_cells"] = len(selected)
    for name in ("count", "positive", "negative"):
        values = [item.get(name) for item in chosen]
        output[name] = sum(values) if None not in values else None
    output["positive_rate"] = output["positive"] / output["count"] if output["count"] else None
    if region in CELLS:
        return output | cells.get(region, {})
    # Keep each route's actual training quantities and evaluation epoch for grouped regions.
    domains = {c[1]: cells.get(c, {}) for c in selected}
    output["route_epochs"] = {d: item.get("epoch") for d, item in domains.items()}
    output["route_bce"] = {d: item.get("train_bce") for d, item in domains.items()}
    for name in ("train_rows", "cumulative_updates"):
        values = [item.get(name) for item in domains.values()]
        output[name] = sum(values) if None not in values else None
    return output


def export_tables(args, groups, receipt):
    coverage, rows = [], []
    for dataset, arm, model in GROUPS:
        group = groups.get((dataset, arm, model))
        for seed in SEEDS:
            base = dict(dataset=dataset, arm=arm, model=model, seed=seed)
            if group is not None:
                run = group["runs"][seed]
                records = [r for r in group["records"] if r["seed"] == seed]
                sources = [domain_source(args.output, group, r, receipt) for r in records]
                coverage.extend(decision for _, decision in sources)
            else:
                coverage.extend(dict(base, physical_domain=d, final_status="pending_freeze") for d in range(3))
            for endpoint in endpoints_for(dataset, arm):
                cells = cell_rows(group, run, sources, endpoint) if group is not None else {}
                for region in REGIONS:
                    rows.append(dict(base, endpoint=endpoint, region=region,
                                     original_L=run["last_epoch"] if group else None,
                                     original_sync=run["selection"]["epoch"] if group else None,
                                     original_extended=run["extended"] if group else None,
                                     **aggregate(cells, region)))
    index = {(r["dataset"], r["arm"], r["model"], r["seed"], r["endpoint"], r["region"]): r for r in rows}
    for row in rows:
        baseline = index[row["dataset"], row["arm"], "MMoE", row["seed"], SYNC, row["region"]]
        for name in METRICS:
            row[f"sync_MMoE_{name}"] = baseline.get(name)
    paired = paired_rows(index)
    args.analysis.mkdir(parents=True, exist_ok=True)
    write_csv(args.analysis, "coverage", coverage)
    write_csv(args.analysis, "endpoints", rows)
    write_csv(args.analysis, "paired", paired)
    write_csv(args.analysis, "endpoint_summary", summaries(rows, ("dataset", "arm", "model", "endpoint", "region"), METRICS))
    write_csv(args.analysis, "paired_summary", summaries(paired, ("dataset", "arm", "contrast", "model", "endpoint", "reference", "region"), METRICS))
    return dict(domain_records=len(coverage), complete_domains=sum(r["final_status"] == "covered" for r in coverage),
                endpoint_rows=len(rows), paired_rows=len(paired))


def difference(a, b):
    return {metric: a[metric] - b[metric] if a.get(metric) is not None and b.get(metric) is not None else None
            for metric in METRICS}


def paired_rows(index):
    output = []
    for dataset, arms in ARMS.items():
        for seed in SEEDS:
            for region in REGIONS:
                def value(arm, model, endpoint):
                    return index[dataset, arm, model, seed, endpoint, region]

                for arm in arms:
                    base = dict(dataset=dataset, arm=arm, seed=seed, region=region)
                    comparisons = {endpoint: SYNC for endpoint in endpoints_for(dataset, arm)}
                    extra = [(ACTUAL, BEST), (ACTUAL, END)]
                    if (dataset, arm) == ("kuairand", "S"):
                        extra.append((ACTUAL, CAP_SELECTED))
                    for endpoint, reference in [*comparisons.items(), *extra]:
                        changes = {model: difference(value(arm, model, endpoint), value(arm, model, reference))
                                   for model in MODELS}
                        pair_base = dict(base, endpoint=endpoint, reference=reference)
                        if endpoint != reference:
                            for model, delta in changes.items():
                                output.append(dict(pair_base, contrast="D", model=model, **delta))
                            output.append(dict(pair_base, contrast="I", model="PLE-MMoE", **difference(changes["PLE"], changes["MMoE"])))
                        if reference == SYNC:
                            delta = difference(value(arm, "PLE", endpoint), value(arm, "MMoE", endpoint))
                            output.append(dict(pair_base, contrast="C", model="PLE-MMoE", **delta))
                # The two fixed recipes share a population; quantify recipe changes and interaction.
                base_arm = arms[0]
                base = dict(dataset=dataset, arm=f"S-{base_arm}", seed=seed, region=region)
                recipe = {}
                for endpoint in (SYNC, ACTUAL):
                    recipe[endpoint] = {model: difference(value("S", model, endpoint), value(base_arm, model, endpoint))
                                        for model in MODELS}
                    for model, delta in recipe[endpoint].items():
                        output.append(dict(base, endpoint=endpoint, reference=base_arm, contrast="recipe_D", model=model, **delta))
                    delta = difference(recipe[endpoint]["PLE"], recipe[endpoint]["MMoE"])
                    output.append(dict(base, endpoint=endpoint, reference=base_arm, contrast="recipe_C", model="PLE-MMoE", **delta))
                change = {model: difference(recipe[ACTUAL][model], recipe[SYNC][model]) for model in MODELS}
                for model, delta in change.items():
                    output.append(dict(base, endpoint=ACTUAL, reference=SYNC, contrast="recipe_stop_D", model=model, **delta))
                output.append(dict(base, endpoint=ACTUAL, reference=SYNC, contrast="recipe_stop_I", model="PLE-MMoE",
                                   **difference(change["PLE"], change["MMoE"])))
    return output
