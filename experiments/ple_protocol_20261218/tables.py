"""Offline tabular exports from EXP093 aggregate logs and frozen historical endpoints."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

from scipy.stats import t as student_t

from .metrics import CELLS, mean_defined


SEEDS = tuple(range(2022, 2027))
MODELS = ("PLE", "MMoE")
ARMS = {"movielens": ("G", "D", "T", "E", "S"),
        "kuairand": ("G", "D", "T", "E", "E_order", "A", "S")}
ENDPOINT = {"movielens": "E", "kuairand": "A"}
STAGES = ("E1", "E10", "selected", "last")
METRICS = ("auc", "logloss")
REGIONS = (*CELLS, "macro", "domain0", "domain1", "domain2", "task0", "task1")
SUPPORT = {"movielens": ("user_seen", "user_unseen", "item_seen", "item_unseen"),
           "kuairand": ("video_fields_seen", "video_fields_unseen")}
PAPER = {
    ("movielens", "MMoE"): (75.35, 76.96, 76.58, 78.73, 73.19, 74.63, 75.90, 51.27),
    ("movielens", "PLE"): (75.42, 76.23, 75.87, 78.32, 72.73, 72.49, 75.18, 56.49),
    ("kuairand", "MMoE"): (62.03, 60.19, 68.81, 70.91, 64.08, 64.32, 65.05, 44.07),
    ("kuairand", "PLE"): (58.56, 53.48, 68.08, 69.39, 63.63, 63.32, 62.74, 54.05),
}
KEY = ("dataset", "arm", "model", "seed", "role", "stage", "subset", "neighbor", "region")
REPORT = Path(__file__).resolve().parents[2] / "research_report"


def pairs(dataset):
    adjacent = list(zip(ARMS[dataset][:-1], ARMS[dataset][1:]))
    return adjacent, [*adjacent, ("G", ENDPOINT[dataset])]


def read(path):
    return json.loads(path.read_text())


def json_cell(value):
    return json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value


def write_csv(directory, name, rows, columns=()):
    fields = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with (directory / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows({k: "NA" if v is None else json_cell(v) for k, v in row.items()}
                         for row in rows)


def summarize(values, planned):
    valid = [x for x in values if x is not None and math.isfinite(x)]
    n = len(valid)
    avg = statistics.mean(valid) if n else None
    sd = statistics.stdev(valid) if n > 1 else None
    complete = n == planned
    margin = float(student_t.ppf(.975, n - 1)) * sd / math.sqrt(n) if complete and n > 1 else None
    return dict(n=n, planned=planned, complete=complete, mean=avg, sample_sd=sd,
                ci95_low=avg - margin if margin is not None else None,
                ci95_high=avg + margin if margin is not None else None,
                positive=sum(x > 0 for x in valid), negative=sum(x < 0 for x in valid),
                zero=sum(x == 0 for x in valid))


def summaries(rows, groups, value_names):
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in groups)
        by_seed = indexed.setdefault(key, {})
        if row["seed"] in by_seed:
            raise ValueError(f"Duplicate seed in summary: {key}, {row['seed']}")
        by_seed[row["seed"]] = row
    output = []
    for key, group in indexed.items():
        for seeds in (SEEDS, SEEDS[:-1]):
            for metric in value_names:
                values = [group.get(seed, {}).get(metric) for seed in seeds]
                output.append(dict(zip(groups, key)) | {
                    "statistic": metric, "seed_range": f"{seeds[0]}-{seeds[-1]}",
                    "missing_seeds": [seed for seed, v in zip(seeds, values) if v is None],
                    **summarize(values, len(seeds)),
                })
    return output


def region_cells(region):
    if region in CELLS:
        return [region]
    if region == "macro":
        return CELLS
    if region.startswith("domain"):
        return [c for c in CELLS if c[1] == region[-1]]
    return [c for c in CELLS if c[-1] == region[-1]]


def regional(cells, region):
    chosen = [cells.get(c, {}) for c in region_cells(region)]
    result = {metric: mean_defined(c.get(metric) for c in chosen) for metric in METRICS}
    for key in ("n", "positive", "label_mismatch_count"):
        counts = [c.get(key) for c in chosen]
        result[key] = sum(counts) if None not in counts else None
    n = result["n"]
    result["positive_rate"] = result["positive"] / n if n and result["positive"] is not None else None
    return result


def historical_endpoint(report, dataset, model, seed):
    recheck = dataset == "movielens" and model == "PLE"
    folder = "ple_recheck_20261218" if recheck else "published_models_20261217"
    path = report / folder / "raw" / model / dataset / f"seed_{seed}.json"
    candidate = "R1" if recheck else (1 if dataset == "movielens" else 4)
    endpoint = read(path)
    if any(endpoint[k] != v for k, v in dict(dataset=dataset, model=model, seed=seed,
                                             role="test", candidate=candidate).items()):
        raise ValueError(f"Incorrect historical endpoint identity: {path}")
    return endpoint, str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def native_cells(metrics):
    return {c: {"auc": metrics[f"{c}_auc"], "logloss": metrics[f"{c}_logloss"],
                "n": metrics[f"{c}_count"], "positive": metrics[f"{c}_positive"]}
            for c in CELLS}


def groups_for(dataset, arm, diagnostics):
    common_neighbors = {b if arm == a else a for a, b in pairs(dataset)[0] if arm in (a, b)}
    support = set(SUPPORT[dataset])
    if diagnostics:
        for d in diagnostics["domains"]:
            support.update(d["support"])
            common_neighbors.update(d["common"])
    return sorted(support), sorted(common_neighbors)


def stage_rows(base, info, support, neighbors, training=()):
    """One row per seed, stage, region and subset. Missing support remains explicit."""
    metrics = info.get("metrics")
    diag = info.get("diagnostics")
    native = native_cells(metrics) if metrics else {}
    epoch = info.get("epoch")
    train_routes = {r["route"]: r for r in training}
    rows, bins, scoring = [], [], []
    subsets = {("native", ""): native}
    for name in support:
        subsets["support", name] = {}
    for neighbor in neighbors:
        subsets["common_events", neighbor] = {}
        subsets["common_same_labels", neighbor] = {}
    if diag:
        for d in diag["domains"]:
            for task in range(2):
                cell = f"d{d['d']}t{task}"
                for name, values in d["support"].items():
                    subsets["support", name][cell] = values[task]
                for neighbor, values in d["common"].items():
                    value = values[task]
                    for subset, key in (("common_events", "events"), ("common_same_labels", "same_labels")):
                        subsets[subset, neighbor][cell] = value[key] | {
                            "label_mismatch_count": value["label_mismatch_count"]}
    for (subset, neighbor), cells in subsets.items():
        for region in REGIONS if subset != "support" else CELLS:
            result = regional(cells, region)
            row = base | dict(subset=subset, neighbor=neighbor, region=region, epoch=epoch, **result)
            if region in CELLS:
                route = train_routes.get(int(region[1]), {})
                objective = route.get("objective", {})
                row.update(train_rows=route.get("rows"), cumulative_updates=route.get("cumulative_updates"),
                           train_bce=objective.get("loss"),
                           train_task_bce=objective.get(f"task{region[-1]}_bce"))
                if subset == "native" and diag:
                    detail = diag["native"][region]
                    cal = detail["calibration"]
                    row.update({k: v for k, v in cal.items() if k != "bins"})
                    row["sklearn_binary_1d"] = detail["sklearn_binary_1d"]
                    row["sklearn_minus_exp088"] = detail["sklearn_minus_exp088"]
                    bins.extend(base | dict(region=region, epoch=epoch, **b) for b in cal["bins"])
            # Preserve the historical evaluator's native macro arithmetic.
            if subset == "native" and region == "macro" and metrics:
                row.update({key: metrics[f"macro_{key}"] for key in METRICS})
            rows.append(row)
    if diag:
        methods = diag["methods"]
        scopes = [*(("domain"+str(d["d"]), d["scoring"], d.get("coverage")) for d in diag["domains"]),
                  ("domain_mean", diag["scoring_domain_mean"], None), ("pooled", diag["scoring_pooled"], None)]
        for scope, values, coverage in scopes:
            scoring.append(base | dict(scope=scope, epoch=epoch, **values,
                                       coverage=coverage, methods=methods))
    return rows, bins, scoring


def domain_peaks(base, curve, selected_epoch):
    rows = []
    selected = next(e for e in curve if e["epoch"] == selected_epoch)
    for d in range(3):
        cells = [f"d{d}t{t}" for t in range(2)]
        def scores(e):
            return {m: mean_defined(e["validation"][f"{c}_{m}"] for c in cells) for m in METRICS}
        # sorted epoch order breaks ties at the first occurrence.
        chosen = max(sorted(curve, key=lambda e: e["epoch"]), key=lambda e: scores(e)["auc"])
        rows.append(base | dict(domain=d, selected_epoch=selected_epoch, domain_peak_epoch=chosen["epoch"],
                                **{f"selected_{k}": v for k, v in scores(selected).items()},
                                **{f"domain_peak_{k}": v for k, v in scores(chosen).items()},
                                **{f"domain_peak_{c}_{m}": chosen["validation"][f"{c}_{m}"]
                                   for c in cells for m in METRICS}))
    return rows


def collect(raw, report):
    tables = {k: [] for k in ("seed_metrics", "calibration_bins", "scoring_paths",
                             "trajectories", "domain_peaks", "g_reproduction", "matrix_status",
                             "test_endpoints")}
    for dataset, arm_list in ARMS.items():
        for arm, model in itertools.product(arm_list, MODELS):
            directory = raw / dataset / arm / model
            if arm == "G" and (directory / "CONFIGURATION_FROZEN.json").is_file():
                check = read(directory / "CONFIGURATION_FROZEN.json")["historical_validation"]
                for item in check["runs"]:
                    tables["g_reproduction"].append(dict(
                        dataset=dataset, model=model, seed=item["seed"], archive=check["archive"],
                        candidate=check["candidate"], tolerance=check["tolerance"],
                        review_required=item["review_required"],
                        archived_selection_epoch=item["archived_selection"]["epoch"],
                        archived_last_epoch=item["archived_last_epoch"],
                        common_epochs=len(item["epoch_deltas"]),
                        max_common_epoch_abs_delta=item["max_common_epoch_abs_delta"],
                        **{f"selected_delta_{k}": v for k, v in item["selected_delta"].items()},
                    ))
            for seed in SEEDS:
                base = dict(dataset=dataset, arm=arm, model=model, seed=seed)
                path = directory / f"seed_{seed}.json"
                run = read(path) if path.is_file() else None
                if run and any(run[k] != v for k, v in base.items()):
                    raise ValueError(f"Incorrect run identity: {path}")
                status = base | dict(validation_present=run is not None, test_expected=arm == ENDPOINT[dataset],
                                     test_present=None,
                                     group_failure=str(directory / "FAILED.json") if (directory / "FAILED.json").is_file() else "")
                if run:
                    tables["trajectories"].append(base | dict(
                        selected_epoch=run["selection"]["epoch"], last_epoch=run["last_epoch"],
                        stop_reason=run["stop_reason"], extended=run["extended"],
                        selected_updates=run["selection"]["updates"], config=run["config"], cost=run["cost"],
                        source=str(path)))
                    tables["domain_peaks"].extend(domain_peaks(base, run["curve"], run["selection"]["epoch"]))
                for stage in STAGES:
                    info = run["stages"].get(stage, {}) if run else {}
                    support, neighbors = groups_for(dataset, arm, info.get("diagnostics"))
                    rows, bins, scoring = stage_rows(base | dict(role="validation", stage=stage),
                                                      info, support, neighbors, info.get("training", ()))
                    tables["seed_metrics"].extend(rows)
                    tables["calibration_bins"].extend(bins)
                    tables["scoring_paths"].extend(scoring)
                if arm == ENDPOINT[dataset]:
                    endpoint_path = directory / f"test_seed_{seed}.json"
                    endpoint = read(endpoint_path) if endpoint_path.is_file() else {}
                    if endpoint:
                        if any(endpoint[k] != v for k, v in base.items()) or endpoint["role"] != "test":
                            raise ValueError(f"Incorrect diagnostic endpoint identity: {endpoint_path}")
                        if not run or endpoint["selection"] != run["selection"]:
                            raise ValueError(f"Diagnostic endpoint selection mismatch: {endpoint_path}")
                        receipt_path = directory / "TEST_AUTHORIZED.json"
                        if (hashlib.sha256(receipt_path.read_bytes()).hexdigest()
                                != endpoint["test_receipt_sha256"]):
                            raise ValueError(f"Diagnostic Test receipt mismatch: {endpoint_path}")
                        tables["test_endpoints"].append(base | dict(
                            role="diagnostic_test", selected_epoch=endpoint["selection"]["epoch"],
                            cost=endpoint["cost"], source=str(endpoint_path),
                            test_receipt_sha256=endpoint["test_receipt_sha256"]))
                    status["test_present"] = bool(endpoint)
                    rows, bins, scoring = stage_rows(
                        base | dict(role="diagnostic_test", stage="selected"),
                        endpoint | {"epoch": endpoint.get("selection", {}).get("epoch")},
                        groups_for(dataset, arm, endpoint.get("diagnostics"))[0], (),
                        run["stages"]["selected"]["training"] if run else (),
                    )
                    for row in rows:
                        row["source"] = str(endpoint_path) if endpoint else None
                        row["test_receipt_sha256"] = endpoint.get("test_receipt_sha256")
                    tables["seed_metrics"].extend(rows)
                    tables["calibration_bins"].extend(bins)
                    tables["scoring_paths"].extend(scoring)
                if arm == "G":
                    endpoint, source, digest = historical_endpoint(report, dataset, model, seed)
                    rows, _, _ = stage_rows(base | dict(role="formal_archived_test", stage="selected"),
                                            endpoint | {"epoch": endpoint["selection"]["epoch"]}, (), ())
                    for row in rows:
                        row.update(source=source, source_sha256=digest)
                    tables["seed_metrics"].extend(rows)
                    tables["test_endpoints"].append(base | dict(
                        role="formal_archived_test", selected_epoch=endpoint["selection"]["epoch"],
                        cost=endpoint.get("cost"), source=source, source_sha256=digest))
                tables["matrix_status"].append(status)
    return tables


def difference(b, a):
    return b - a if b is not None and a is not None else None


def contrasts(rows):
    index = {tuple(row[k] for k in KEY): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate seed metrics identities")

    def get(dataset, arm, model, seed, role, stage, subset, neighbor, region):
        return index.get((dataset, arm, model, seed, role, stage, subset, neighbor, region), {})

    output = []
    for dataset, arm_list in ARMS.items():
        adjacent, all_pairs = pairs(dataset)
        for seed, stage, region in itertools.product(SEEDS, STAGES, REGIONS):
            base = dict(dataset=dataset, seed=seed, role="validation", stage=stage, region=region)
            for a, b in all_pairs:
                def pair_values(model, subset):
                    a_neighbor, b_neighbor = (b, a) if subset.startswith("common") else ("", "")
                    left = get(dataset, a, model, seed, "validation", stage, subset, a_neighbor, region)
                    right = get(dataset, b, model, seed, "validation", stage, subset, b_neighbor, region)
                    if subset.startswith("common") and left.get("n") is not None and right.get("n") is not None:
                        if left["n"] != right["n"] or (
                            subset == "common_same_labels" and left["positive"] != right["positive"]
                        ):
                            raise ValueError(f"Common subset support mismatch: {base}, {model}, {a}-{b}, {subset}")
                    return left, right

                by_subset = ("native", "common_events", "common_same_labels") if (a, b) in adjacent else ("native",)
                for subset in by_subset:
                    model_changes = {}
                    for model in MODELS:
                        left, right = pair_values(model, subset)
                        values = {m: difference(right.get(m), left.get(m)) for m in METRICS}
                        if subset == "common_events":
                            # The exact I_d decomposition requires identical labels over I_d.
                            native_left, native_right = pair_values(model, "native")
                            identified = (left.get("label_mismatch_count") == 0
                                          and right.get("label_mismatch_count") == 0)
                            output.append(base | dict(kind="evaluation_membership_component", subset=subset,
                                                       comparison=f"{b}-{a}", model=model,
                                                       left_n=left.get("n"), right_n=right.get("n"),
                                                       **{m: difference(difference(native_right.get(m), native_left.get(m)),
                                                                        values[m]) if identified else None
                                                          for m in METRICS}))
                        model_changes[model] = values
                        output.append(base | dict(kind="arm_change", subset=subset,
                                                   comparison=f"{b}-{a}", model=model,
                                                   left_n=left.get("n"), right_n=right.get("n"),
                                                   left_epoch=left.get("epoch"), right_epoch=right.get("epoch"),
                                                   **values))
                    output.append(base | dict(kind="interaction", subset=subset, comparison=f"{b}-{a}",
                                               model="PLE-MMoE",
                                               **{m: difference(model_changes["PLE"][m], model_changes["MMoE"][m])
                                                  for m in METRICS}))
            for arm in arm_list:
                scopes = [("native", "")]
                scopes += [(subset, b if arm == a else a)
                           for a, b in adjacent if arm in (a, b)
                           for subset in ("common_events", "common_same_labels")]
                for subset, neighbor in scopes:
                    ple = get(dataset, arm, "PLE", seed, "validation", stage, subset, neighbor, region)
                    mmoe = get(dataset, arm, "MMoE", seed, "validation", stage, subset, neighbor, region)
                    comparison = f"{arm}:{neighbor}" if neighbor else arm
                    output.append(base | dict(kind="model_difference", subset=subset, comparison=comparison,
                                               model="PLE-MMoE",
                                               **{m: difference(ple.get(m), mmoe.get(m)) for m in METRICS}))
        for seed, region in itertools.product(SEEDS, REGIONS):
            a, b = "G", ENDPOINT[dataset]
            role_a, role_b = "formal_archived_test", "diagnostic_test"
            base = dict(dataset=dataset, seed=seed, stage="selected", region=region, subset="native")
            endpoint_changes = {}
            for arm, role in ((a, role_a), (b, role_b)):
                ple = get(dataset, arm, "PLE", seed, role, "selected", "native", "", region)
                mmoe = get(dataset, arm, "MMoE", seed, role, "selected", "native", "", region)
                endpoint_changes[arm] = {m: difference(ple.get(m), mmoe.get(m)) for m in METRICS}
                output.append(base | dict(role=role, kind="model_difference", comparison=arm, model="PLE-MMoE",
                                           **endpoint_changes[arm]))
            for model in MODELS:
                left = get(dataset, a, model, seed, role_a, "selected", "native", "", region)
                right = get(dataset, b, model, seed, role_b, "selected", "native", "", region)
                output.append(base | dict(role="diagnostic_minus_formal_test", kind="endpoint_change",
                                           comparison=f"{b}-{a}", model=model,
                                           **{m: difference(right.get(m), left.get(m)) for m in METRICS}))
            output.append(base | dict(role="diagnostic_minus_formal_test", kind="interaction",
                                       comparison=f"{b}-{a}", model="PLE-MMoE",
                                       **{m: difference(endpoint_changes[b][m], endpoint_changes[a][m])
                                          for m in METRICS}))
    return output


def paper_comparison(rows):
    result = []
    for row in rows:
        if row["subset"] != "native" or row["role"] not in ("formal_archived_test", "diagnostic_test"):
            continue
        region = row["region"]
        paper = PAPER[row["dataset"], row["model"]]
        for metric in METRICS:
            if region == "macro":
                target = paper[6 if metric == "auc" else 7] / 100
            elif region in CELLS and metric == "auc":
                target = paper[CELLS.index(region)] / 100
            else:
                continue
            value = row[metric]
            result.append({k: row[k] for k in ("dataset", "arm", "model", "seed", "role", "region")} |
                          dict(metric=metric, value=value, paper=target, delta=difference(value, target),
                               relative_pct=100 * (value - target) / target if value is not None else None,
                               target_low=target * .985, target_high=target * 1.015))
    return result


def paper_contrast(rows):
    result = []
    for row in rows:
        if row["kind"] != "model_difference" or row["role"] not in ("formal_archived_test", "diagnostic_test"):
            continue
        region = row["region"]
        ple, mmoe = (PAPER[row["dataset"], m] for m in MODELS)
        for metric in METRICS:
            if region == "macro":
                position = 6 if metric == "auc" else 7
            elif region in CELLS and metric == "auc":
                position = CELLS.index(region)
            else:
                continue
            paper = (ple[position] - mmoe[position]) / 100
            value = row[metric]
            result.append({k: row[k] for k in ("dataset", "seed", "role", "region", "comparison")} |
                          dict(metric=metric, value=value, paper=paper, delta=difference(value, paper)))
    return result


def scoring_model_difference(rows):
    keys = ("dataset", "arm", "seed", "role", "stage", "scope")
    index = {tuple(row[k] for k in keys) + (row["model"],): row for row in rows}
    values = ("exp088_binary", "sklearn_binary_1d", "sklearn_1_6_1_2d_list",
              "formula_1_6_1", "formula_1_2_2")
    result = []
    for key in sorted({entry[:-1] for entry in index}):
        ple, mmoe = (index.get((*key, model), {}) for model in MODELS)
        result.append(dict(zip(keys, key)) |
                      {v: difference(ple.get(v), mmoe.get(v)) for v in values})
    return result, values


def export(raw, directory, report=REPORT):
    tables = collect(raw, report)
    rows = tables["seed_metrics"]
    paired = contrasts(rows)
    paper = paper_comparison(rows)
    paper_c = paper_contrast(paired)
    scoring_c, scoring_columns = scoring_model_difference(tables["scoring_paths"])
    summary_keys = tuple(k for k in KEY if k != "seed")
    tables.update(
        seed_summary=summaries(rows, summary_keys, METRICS),
        contrasts=paired,
        contrast_summary=summaries(paired, ("dataset", "role", "stage", "region", "kind", "subset",
                                            "comparison", "model"), METRICS),
        paper_comparison=paper,
        paper_summary=summaries(paper, ("dataset", "arm", "model", "role", "region", "metric", "paper"),
                                ("value", "delta", "relative_pct")),
        paper_model_difference=paper_c,
        paper_model_difference_summary=summaries(paper_c, ("dataset", "role", "region", "comparison",
                                                            "metric", "paper"), ("value", "delta")),
        scoring_model_difference=scoring_c,
        scoring_model_difference_summary=summaries(scoring_c, ("dataset", "arm", "role", "stage", "scope"),
                                                   scoring_columns),
        scoring_summary=summaries(tables["scoring_paths"], ("dataset", "arm", "model", "role", "stage", "scope"),
                                  scoring_columns),
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        write_csv(directory, name, records)
    return {name: len(records) for name, records in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="EXP093 raw group logs directory")
    parser.add_argument("--output", type=Path, required=True, help="Independent CSV export directory")
    parser.add_argument("--historical-report", type=Path, default=REPORT, help="Frozen report directory")
    args = parser.parse_args()
    print(json.dumps(export(args.raw, args.output, args.historical_report), sort_keys=True))


if __name__ == "__main__":
    main()
