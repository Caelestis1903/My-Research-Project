import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import stdev
import subprocess
import sys

import pytest

from research_report.published_models_20261217 import tables as t


STATE = "a" * 64
COST = dict(seconds=2.0, accelerator_seconds=1.0, process_peak_rss_bytes=80,
            accelerator_peak_allocated_bytes=40, accelerator_peak_reserved_bytes=60)
SMALL_SUPPORT = (4, 2, 2) * 6


def write_json(path, obj):
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")


def write_events(path, events):
    path.write_text("".join(json.dumps(obj) + "\n" for obj in events), encoding="utf-8")


def values(auc, support=SMALL_SUPPORT, loss=.4):
    row = dict(zip(t.SUPPORT, support))
    for cell in t.CELLS:
        row.update({f"{cell}_{field}": value for field, value in (
            ("auc", auc), ("logloss", loss), ("positive_rate", row[f"{cell}_positive"] / row[f"{cell}_count"]),
        )})
    return row | {"macro_auc": math.fsum([auc] * 6) / 6, "macro_logloss": loss}


def stage_cost(count, unit=COST):
    return {field: value * count if field in t.TIMES else value if count else 0
            for field, value in unit.items()}


def ticket_member(task, config):
    shares = dict.fromkeys(t.DOMAINS, 2)
    return dict(
        threshold=.95, total_slots=8, shared_retained=2, private_positive=shares,
        domain_retained=shares, private_only_retained=shares,
        private_overlap={f"{a}_{b}": 2 if task == 0 else 1 for a, b in t.DOMAIN_PAIRS},
        union_difference=shares, rewind_step=config["rewind_epoch"],
        search_steps=config["search_epochs"], hard_ticket_sha256=STATE,
    )


def trajectory(config, candidate, seed, routing, train, support, curve):
    ctx = {"candidate": candidate, "seed": seed}
    routes = t.ROUTES[routing]
    members = [
        dict(route=route, domain=domain, task=task, route_seed=seed + 100_000 * route,
             geometry={"weight": {"shape": [5], "dtype": "torch.float32"}},
             total_parameters=5, trainable_parameters=5)
        for route, (domain, task) in enumerate(routes)
    ]
    search = config.get("search_epochs", 0)
    events = [dict(ctx, event="fit_start", config=config, members=members, cost=COST,
                   total_parameters=5 * len(members), stage="search" if search else "final")]

    def record_epoch(stage, epoch, auc, updates):
        training = []
        for route, (domain, task) in enumerate(routes):
            domain_rows = [count if domain in (None, d) else 0 for d, count in enumerate(train)]
            rows = sum(domain_rows)
            member = dict(route=route, domain_rows=domain_rows, rows=rows, labels=rows * (2 if task is None else 1),
                          updates=1, cumulative_updates=updates)
            if stage == "search":
                member["search_diagnostics"] = {"temperature": config["final_temp"], "threshold": .95}
            if search and stage == "final" and epoch == 1:
                totals = [count * 2 for count in train]
                member["hard_ticket_coverage"] = dict(total_fields=totals, masked_fields=totals if task else [0] * 3)
            training.append(member)
        metrics = values(auc, support)
        events.append(dict(ctx, event="epoch", stage=stage, epoch=epoch, validation=metrics,
                           training=training, training_cost=COST, validation_cost=COST))
        return metrics

    for epoch in range(1, search + 1):
        record_epoch("search", epoch, .98, epoch)
    if search:
        events.append(dict(ctx, event="hard_ticket", members=[ticket_member(task, config) for task in range(2)],
                           cost=COST))
    selected = None
    macro_curve = []
    for epoch, auc in enumerate(curve, 1):
        metrics = record_epoch("final", epoch, auc, epoch + search)
        macro_curve.append(metrics["macro_auc"])
        if selected is None or metrics["macro_auc"] > selected["validation"]["macro_auc"]:
            selected = dict(epoch=epoch, validation=metrics, state_sha256=[STATE] * len(members),
                            updates=[epoch + search] * len(members))
            events.append(dict(ctx, event="validation_peak", **selected))
        if epoch == 50 and selected["epoch"] == 50:
            events.append(dict(ctx, event="extend_budget", epoch=50, max_epochs=75))
    extended = len(curve) > 50
    fit = dict(
        seed=seed, selection=selected, members=members, last_epoch=len(curve), last_validation=metrics,
        peak_end_gap=selected["validation"]["macro_auc"] - metrics["macro_auc"], final_macro_auc_curve=macro_curve,
        epochs_since_peak=len(curve) - selected["epoch"], extended=extended,
        stop_reason="extended_epoch_limit" if extended else "patience",
        cost={"setup": COST, "search": stage_cost(search + bool(search)), "search_validation": stage_cost(search),
              "final": stage_cost(len(curve)), "final_validation": stage_cost(len(curve))},
    )
    events.append(dict(candidate=candidate, event="fit_complete", **fit))
    return events, fit


def make_group(raw, model, dataset, identity, populations):
    directory = raw / model / dataset
    directory.mkdir(parents=True)
    config_path = t.EXPERIMENT / model / "config.json"
    files = {path.as_posix(): hashlib.sha256(t.git_bytes(path)).hexdigest() for path in t.source_paths(model)}
    source = dict(repository_commit=t.COMMIT, files=files,
                  explicit_config={"path": "/unavailable/config.json", "sha256": files[config_path.as_posix()]})
    source["sha256"] = t.digest(source)
    write_json(directory / "SOURCE.json", source)
    pinned = json.loads(t.git_bytes(config_path))
    configs = [pinned["base"] | row for row in pinned["candidates"]]
    schema = {"columns": ["a", "domain"]}
    fingerprint = {field: identity[field] for field in t.IDENTITY_FIELDS}
    population = {"schema": schema, "fingerprint": fingerprint,
                  "raw_path": "/unavailable/rows.csv", "cache_path": "/unavailable/cache"}
    write_json(directory / "POPULATION.json", {"dataset": dataset, "features": schema, **fingerprint})
    shared = dict(model=model, dataset=dataset, seeds=list(t.SEEDS), protocol=t.PROTOCOL)
    routing = t.ROUTING[model]
    events = [
        dict(shared, event="start", routing=routing, candidates=configs, authorize_test=True,
             source_sha256=source["sha256"], hardware=dict(device="cuda:0", device_name="scalar", precision="float32")),
        dict(event="population", identity=population, cost={**COST, "preparation": COST, "seconds": 9}),
    ]
    candidates = []
    for index, config in enumerate(configs, 1):
        runs = []
        for seed in t.SEEDS:
            peak = .70 if index == 1 else .60 if seed == t.SEEDS[0] else .74
            curve = [peak, peak, peak + 1e-10, peak + 1e-10] + [peak] * 16
            fit_events, fit = trajectory(config, index, seed, routing, fingerprint["train_domain_counts"],
                                         populations[dataset, "validation"], curve)
            events.extend(fit_events)
            runs.append(fit)
        score = math.fsum(run["selection"]["validation"]["macro_auc"] for run in runs) / 5
        candidate = dict(index=index, config=config, score=score, seeds=runs)
        candidates.append(candidate)
        events.append(dict(event="candidate_complete", index=index, config=config, score=score))

    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    tuning = {}
    for phase in t.FIT_PHASES:
        costs = [run["cost"][phase] for candidate in candidates for run in candidate["seeds"]]
        tuning[phase] = {field: sum(cost[field] for cost in costs) if field in t.TIMES
                         else max(cost[field] for cost in costs) for field in COST}
    write_json(freeze_path, dict(shared, routing=routing, source=source, population=population,
                                 candidates=candidates, winner=2, budget_review_candidates=[], tuning_cost=tuning))
    frozen_sha = t.sha(freeze_path)
    auth_path = directory / "TEST_AUTHORIZED.json"
    winning = candidates[1]
    auth = dict(
        shared, winner=2, config=winning["config"], source_sha256=source["sha256"], configuration_sha256=frozen_sha,
        test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
        test_split_row_id_hash=identity["split_row_id_hashes"]["test"],
        selections=[dict(seed=run["seed"], **run["selection"]) for run in winning["seeds"]],
    )
    write_json(auth_path, auth)
    auth_sha = t.sha(auth_path)
    events.extend([
        dict(event="configuration_frozen", winner=2, configuration_sha256=frozen_sha, budget_review_candidates=[]),
        dict(event="test_authorized", **auth), dict(event="test_preprocessed", cost=COST),
    ])
    endpoints = []
    for run in winning["seeds"]:
        endpoint = dict(
            model=model, dataset=dataset, seed=run["seed"], role="test", candidate=2, config=winning["config"],
            selection=run["selection"], source_sha256=source["sha256"], test_receipt_sha256=auth_sha,
            metrics=values(.75, populations[dataset, "test"]),
            cost={"restoration": COST, "evaluation": COST},
        )
        endpoints.append(endpoint)
        write_json(directory / f"seed_{run['seed']}.json", endpoint)
        events.append(dict(event="test_endpoint", **endpoint))
    aggregates = {field: {"mean": endpoints[0]["metrics"][field], "sample_sd": 0.0} for field in t.BASE_METRICS}
    write_json(directory / "TEST_SUMMARY.json", dict(
        status="COMPLETE", model=model, dataset=dataset, seeds=list(t.SEEDS), endpoints=endpoints,
        config=winning["config"], configuration_sha256=frozen_sha, source_sha256=source["sha256"],
        test_receipt_sha256=auth_sha, test_preprocessing=COST, aggregate=aggregates,
        cost={stage: stage_cost(5) for stage in t.TEST_PHASES},
    ))
    events.append(dict(event="test_complete", config=winning["config"], aggregate=aggregates))
    write_events(directory / "events.jsonl", events)
    return directory


@pytest.fixture(scope="module")
def scalar_archives(tmp_path_factory):
    root = tmp_path_factory.mktemp("scalar")
    identities = t.frozen_population()
    references, populations = t.load_historical(identities)
    raw = root / "raw"
    for model in t.MODELS:
        for dataset in t.DATASETS:
            make_group(raw, model, dataset, identities[dataset], populations)
    return root, raw, references, identities, populations


def test_cli_and_tables(scalar_archives):
    root, raw, references, _, _ = scalar_archives
    output, repeat = root / "final", root / "repeat"
    script = Path(t.__file__)
    subprocess.run([sys.executable, "-B", str(script), "--raw-dir", str(raw), "--output-dir", str(output)],
                   cwd=root, check=True)
    t.build_tables(raw, repeat)
    expected = {
        "test_seed_metrics.csv": (40, t.KEY, ["domain0_macro_auc", "test_evaluation_seconds"]),
        "test_performance.csv": (96, (*t.GROUP_ID, "region"), ["auc_mean", "logloss_sample_sd"]),
        "test_paired_seed.csv": (11040, (*t.PAIR_ID, "seed"), ["reference_source", "outcome", "reference_endpoint_id"]),
        "test_paired_summary.csv": (2208, t.PAIR_ID, ["reference_source", "t95_high", "wins"]),
        "paper_deltas.csv": (48, ("model", "dataset", "region", "metric"), ["local_scope", "paper_scope"]),
        "candidate_seed_cost.csv": (130, ("model", "dataset", "candidate", "seed"), ["final_validation_seconds"]),
        "group_cost.csv": (8, ("model", "dataset"), ["preparation_seconds", "tuning_search_seconds"]),
        "multifs_masks.csv": (60, ("model", "dataset", "candidate", "seed", "task"), ["hard_ticket_event_line"]),
    }
    records = {}
    for name, (size, ids, fields) in expected.items():
        path = output / name
        assert path.read_bytes() == (repeat / name).read_bytes()
        with path.open() as handle:
            reader = csv.DictReader(handle)
            assert set((*ids, *fields)) <= set(reader.fieldnames)
            rows = list(reader)
        assert len(rows) == len({tuple(row[key] for key in ids) for row in rows}) == size
        records[name] = rows

    seeds = records["test_seed_metrics.csv"]
    assert {row["candidate"] for row in seeds} == {"2"}
    assert {row["selected_epoch"] for row in seeds} == {"3"}
    mgoe = next(
        row for row in references
        if (row["model"], row["dataset"], row["seed"]) == ("MGOE", "kuairand", 2026)
    )
    assert any(row["reference_endpoint_id"] == mgoe["endpoint_id"] for row in records["test_paired_seed.csv"])

    masks = records["multifs_masks.csv"]
    assert {(row["task"], row["domain_sets_identical"], row["all_fields_retained"], row["all_fields_discarded"])
            for row in masks} == {("0", "True", "True", "False"), ("1", "False", "False", "True")}
    assert {float(row["d0_d1_symmetric_difference"]) for row in masks} == {0, 2}
    assert all(int(row["last_search_event_line"]) < int(row["hard_ticket_event_line"])
               < int(row["first_final_event_line"]) for row in masks)
    multifs = next(row for row in records["group_cost.csv"] if row["model"] == "MultiFS")
    assert float(multifs["preparation_seconds"]) == 2
    assert float(multifs["tuning_search_seconds"]) == 2 * 5 * (6 + 6 + 11)
    assert float(multifs["test_restoration_seconds"]) == 10
    paper = {(row["region"], row["metric"]): row for row in records["paper_deltas.csv"]
             if (row["model"], row["dataset"]) == ("MMoE", "movielens")}
    assert float(paper["d0t0", "auc"]["paper_value"]) == pytest.approx(.7535)
    assert float(paper["macro", "auc"]["delta"]) == pytest.approx(.75 - .759)
    assert float(paper["macro", "logloss"]["paper_value"]) == .5127
    assert paper["macro", "auc"]["local_scope"] == "equal_weight_six_cell_macro"
    assert paper["macro", "auc"]["paper_scope"] == "reported_overall"


@pytest.mark.parametrize("fault, expected", [
    ("epoch", r"events.jsonl:.*candidate=1 seed=2022 stage=final epoch=5.*epoch"),
    ("authorization", r"TEST_AUTHORIZED.json.*configuration_sha256"),
    ("endpoint", r"seed_2022.json.*selection"),
    ("source", r"SOURCE.json.*inconsistent source hash.*runner.py"),
    ("stage_cost", r"fit_complete.*candidate=1 seed=2022.*search seconds"),
])
def test_reject_corrupt_receipt(tmp_path, scalar_archives, fault, expected):
    _, raw, _, identities, populations = scalar_archives
    group = tmp_path / "MultiFS" / "movielens"
    shutil.copytree(raw / "MultiFS" / "movielens", group)
    if fault in ("epoch", "stage_cost"):
        path = group / "events.jsonl"
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        if fault == "epoch":
            del lines[next(index for index, row in enumerate(lines)
                           if row["event"] == "epoch" and row["stage"] == "final" and row["epoch"] == 5)]
        else:
            next(row for row in lines if row["event"] == "fit_complete")["cost"]["search"]["seconds"] -= 2
        write_events(path, lines)
    else:
        path = group / {"authorization": "TEST_AUTHORIZED.json", "endpoint": "seed_2022.json",
                        "source": "SOURCE.json"}[fault]
        receipt = json.loads(path.read_text())
        if fault == "authorization":
            receipt["configuration_sha256"] = STATE
        elif fault == "endpoint":
            receipt["selection"]["state_sha256"][0] = "b" * 64
        else:
            receipt["files"][(t.EXPERIMENT / "runner.py").as_posix()] = STATE
            receipt.pop("sha256")
            receipt["sha256"] = t.digest(receipt)
        write_json(path, receipt)
    with pytest.raises(ValueError, match=expected):
        t.read_group(tmp_path, "MultiFS", "movielens", identities, populations)


@pytest.mark.parametrize("task, message", [(0, "zero retained slots"), (1, "all slots retained")])
def test_reject_mask_coverage_contradiction(tmp_path, scalar_archives, task, message):
    _, raw, _, identities, populations = scalar_archives
    group = tmp_path / "MultiFS" / "movielens"
    shutil.copytree(raw / "MultiFS" / "movielens", group)
    path = group / "events.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    hard = next(row for row in lines if row["event"] == "hard_ticket")["members"][task]
    retained = hard["total_slots"] if task == 1 else 0
    for field in ("private_positive", "domain_retained", "private_only_retained"):
        hard[field]["d1"] = retained
    hard["union_difference"]["d1"] = 0 if task == 1 else hard["shared_retained"]
    overlap = min(retained, hard["private_only_retained"]["d0"])
    hard["private_overlap"].update(d0_d1=overlap, d1_d2=overlap)
    write_events(path, lines)

    expected = rf"events\.jsonl:\d+ epoch candidate=1 seed=2022 stage=final epoch=1 task={task} d1: {message}"
    with pytest.raises(ValueError, match=expected):
        t.read_group(tmp_path, "MultiFS", "movielens", identities, populations)


def test_budget_extension(tmp_path):
    config = {"max_epochs": 50, "min_epochs": 20, "patience": 10}
    train = [3, 5, 7]
    population = {"fingerprint": {"train_domain_counts": train}}
    path = tmp_path / "events.jsonl"
    rows = []
    for seed in t.SEEDS:
        extend = seed < 2024
        curve = ([.6 + epoch / 1000 for epoch in range(75)] if extend else [.62] * 20)
        fixture, _ = trajectory(config, 1, seed, "mdr", train, SMALL_SUPPORT, curve)
        write_events(path, fixture)
        stream = t.EventStream(path)
        _, row, _ = t.replay_fit(stream, 1, seed, config, t.ROUTES["mdr"], population, {}, "movielens")
        stream.finish()
        assert row["selected_epoch"] == (75 if extend else 1)
        assert row["stop_reason"] == ("extended_epoch_limit" if extend else "patience")
        rows.append(row)
    assert t.choose_candidates([rows, rows]) == pytest.approx(
        ([math.fsum(row["peak_validation_macro_auc"] for row in rows) / 5] * 2, 1, [1, 2])
    )


def test_paired_statistics_and_region_weights():
    metrics = {f"{cell}_{metric}": value for cell, value in zip(t.CELLS, [.4, .5, .7, .6, .8, .9])
               for metric in t.METRICS}
    regions = t.region_values(metrics)
    assert regions["domain0_macro_auc"] == pytest.approx(.45)
    assert regions["task0_macro_auc"] == pytest.approx(1.9 / 3)
    assert regions["task1_macro_logloss"] == pytest.approx(2.0 / 3)

    common = dict(source=t.SOURCE, model="MMoE", arm="MMoE", estimator="online", dataset="movielens",
                  role="test", reference_model="PLE", reference_arm="PLE", reference_estimator="online", region="macro")
    diff = [-.04, -.02, 0, .01, .01]
    paired = [dict(common, metric=metric, seed=seed, delta=value)
              for metric in t.METRICS for seed, value in zip(t.SEEDS, diff)]
    auc, loss = t.paired_summary(paired, five_seeds_only=True)
    mean = -.008
    sd = math.sqrt(sum((delta - mean) ** 2 for delta in diff) / 4)
    margin = 2.776445105197799 * sd / math.sqrt(5)
    for stats in (auc, loss):
        assert (stats["wins"], stats["ties"], stats["losses"]) == (2, 1, 2)
        assert stats["mean_delta"] == pytest.approx(mean)
        assert stats["sample_sd"] == pytest.approx(sd)
        assert (stats["t95_low"], stats["t95_high"]) == pytest.approx((mean - margin, mean + margin))
    reversed_diff = [-.04, -.02, -.01, 0, .01]
    for row, delta in zip(paired[5:], reversed_diff):
        row["delta"] = delta
    _, loss = t.paired_summary(paired, five_seeds_only=True)
    assert (loss["wins"], loss["ties"], loss["losses"]) == (3, 1, 1)


def test_import_is_scalar_only(tmp_path):
    command = """
import sys
import research_report.published_models_20261217.tables
assert 'torch' not in sys.modules
assert not any(name.startswith('experiments.') for name in sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(t.ROOT)!r})\n" + command],
                   cwd=tmp_path, check=True, capture_output=True)
    assert not list(tmp_path.iterdir())
