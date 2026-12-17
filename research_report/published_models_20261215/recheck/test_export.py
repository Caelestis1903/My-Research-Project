"""Exercise the scalar exporter without a model, dataset or device."""

from copy import deepcopy
import csv
import io
import json
import math
import shutil

import pytest

from experiments.published_models_20261215.recheck import run
from research_report.published_models_20261215 import tables
from research_report.published_models_20261215.recheck import export as exp, launch

TRAIN_COUNTS = [5, 10, 15]
DEVICE = "GPU-fixture"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def append(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)


def metrics(auc, loss=0.5):
    cells = {f"{cell}_{field}": value for cell in exp.CELLS for field, value in (
             ("count", 10), ("positive", 4), ("negative", 6))}
    for region, members in exp.REGIONS.items():
        cells[f"{region}_auc"] = math.fsum([auc] * len(members)) / len(members)
        cells[f"{region}_logloss"] = loss
    return cells


def population(dataset):
    return dict(raw_sha256=dataset, array_hashes={}, encoder_hash="encoder", scaler_hash="scaler",
                train_domain_counts=TRAIN_COUNTS, split_rows=dict(train=30, validation=30, test=30),
                split_row_fingerprints={role: f"{dataset}-{role}" for role in ("train", "validation", "test")},
                split_row_id_hashes={role: f"{role}-row-id" for role in ("train", "validation", "test")})


def candidates(model):
    ids = (exp.LONG_CONTROL, "other", "third") if model == "MPT-Rec" else ("first", "second", "third")
    return [dict(id=key, lr=.001, overrides={}, routing=exp.ROUTING[model], model_module="toy",
                 config=dict(batch_size=10, max_epochs=2, min_epochs=1, patience=1, shuffle=True)) for key in ids]


def graph_receipt(key, roles=(), dataset="movielens"):
    role_data = {role: dict(rows=30, row_sha256=exp.digest(role), key_sha256={
        name: exp.digest([role, name]) for name in ("__graph_user", "__graph_item", "__graph_time")}) for role in roles}
    if dataset == "kuairand":
        for role, record in role_data.items():
            record.update(projection_columns=36, projection_sha256=exp.digest([role, "projection"]))
    return dict(source="fixture", source_sha256={"dataset": "hash"},
                roles=role_data, cache_key=key, cache_hit=key == "test", cache_bytes=12, access_seconds=1,
                build_seconds=.5, process_peak_rss_bytes=100, **({"raw_join_rows": 120} if dataset == "kuairand" else {}))


def evaluation(routing, dataset, model):
    sizes = [10, 10, 10] if routing == "mtl" else [30]
    counters = {}
    if model == "MMFI":
        cells = [[10 * exp.MMFI_PAIRS[dataset]] * 2 for _ in range(3)]
        counters = dict(total_masks=cells, zero_masks=[[0, 0] for _ in cells],
                        zero_mask_fraction=[[0.0, 0.0] for _ in cells])
    return dict(members=[dict(route=i, rows=rows, forwards=rows // 10, seconds=.25, accelerator_seconds=.125)
                         for i, rows in enumerate(sizes)], metrics_seconds=.125, model_counters=counters)


def diagnostic_record(members, member_accelerator):
    costs = [dict(route=i, rows=10, forwards=1, seconds=.25, accelerator_seconds=member_accelerator)
             for i in range(3)]
    group = dict(n=5, positive=2, negative=3, positive_rate=.4, mean_probability=.5, auc=.75, logloss=.5)
    task = dict(users=dict(seen=group, cold=group), uncorrected=dict(auc=.7, logloss=.6),
                train_positive_rate=.4, train_rate_logloss=.7)
    return dict(domains={f"d{i}": dict(task0=task, task1=dict(task, frequency=dict(zero=group, positive=group)))
                         for i in range(3)},
                time_boundary={f"d{i}": dict(last_train_time=member["graph_receipt"]["versions"][-1]["last_event_time"],
                                             before=1, tied=1, after=8) for i, member in enumerate(members)},
                cost=dict(seconds=.875, accelerator_seconds=3*member_accelerator, members=costs,
                          **dict.fromkeys(exp.MEMORY, 0)))


def fit_record(attempt, spec, seed, value, model, dataset, *, stop_reason="max_budget"):
    path = attempt / "candidates" / spec["id"]
    log = path / "events.jsonl"
    members = [dict(route=i, domain=domain, task=task, route_seed=seed + i * 100_000,
                    trainable_parameters=3, total_parameters=3)
               for i, (domain, task) in enumerate(exp.ROUTES[spec["routing"]])]
    if model == "MGOE":
        for member in members:
            member["graph_receipt"] = dict(graph_receipt(f"train-{member['route']}"),
                                           versions=[dict(last_event_time=100 + member["domain"])])
            member["train_graph_coverage_cost"] = dict(seconds=.125, accelerator_seconds=.0625)
    sizes = TRAIN_COUNTS if spec["routing"] == "mtl" else [sum(TRAIN_COUNTS)]
    calls = [(rows + 9) // 10 for rows in sizes]
    training = [dict(route=member["route"], rows=rows, labels=2*rows, optimizer_calls=count,
                     seconds=.5, accelerator_seconds=.25)
                for member, rows, count in zip(members, sizes, calls, strict=True)]
    if model == "MPT-Rec":
        for route in training:
            route["refresh_cost"] = dict(seconds=.125, accelerator_seconds=.0625)
    validation = metrics(value)
    checkpoint = dict(candidate_id=spec["id"], epoch=1, validation=validation,
                      optimizer_steps=calls, state_sha256=[exp.digest(spec["id"]) for _ in members],
                      member_graph_cache_keys=[member.get("graph_receipt", {}).get("cache_key") for member in members])
    epoch_log = [
        dict(event="validation", seed=seed, lr=spec["lr"], epoch=i, metrics=validation,
             best_epoch=1, strict_nonimprovements=i-1, training=deepcopy(training),
             evaluation=evaluation(spec["routing"], dataset, model))
        for i in (1, 2)
    ]
    costs = dict.fromkeys(exp.FIT_COST, 0)
    n = len(members)
    costs.update(seconds=10, build_seconds=1, optimizer_calls=2*sum(calls), train_examples=2*sum(sizes),
                 train_labels=4*sum(sizes), trainable_parameters=3*n, total_parameters=3*n,
                 train_seconds=n, train_accelerator_seconds=.5*n, validation_seconds=.25 + .5*n,
                 validation_accelerator_seconds=.25*n, refresh_seconds=.25*n if model == "MPT-Rec" else 0,
                 refresh_accelerator_seconds=.125*n if model == "MPT-Rec" else 0,
                 graph_coverage_accelerator_seconds=.0625*n if model == "MGOE" else 0)
    costs["accelerator_seconds"] = sum(value for key, value in costs.items() if key.endswith("_accelerator_seconds"))
    summary = dict(seed=seed, lr=spec["lr"], validation=validation, selected_evaluation=epoch_log[0]["evaluation"],
                   best_epoch=1, last_epoch=2, last_validation=validation, epochs_after_best=1, members=members,
                   stop_reason=stop_reason, cost=costs)
    fit = dict(**summary, candidate_id=spec["id"], model_module=spec["model_module"], config=spec["config"],
               checkpoint=checkpoint, events=str(log))
    if model == "MGOE" and seed == exp.SEEDS[0]:
        diagnostic = path / "VALIDATION_DIAGNOSTICS.json"
        member_accelerator = {"first": .0625, "second": .125, "third": .1875}[spec["id"]]
        if dataset == "kuairand":
            member_accelerator /= 2
        write(diagnostic, diagnostic_record(members, member_accelerator))
        fit.update(validation_diagnostics=str(diagnostic), validation_diagnostics_seconds=1)
    append(log, dict(event="candidate_start", seed=seed, candidate=spec),
           dict(event="model_setup", members=members, lr=spec["lr"], seed=seed, routing=spec["routing"],
                shuffle=spec["config"]["shuffle"], build_seconds=1),
           *epoch_log, dict(event="fit_complete", **summary), dict(event="candidate_complete", **fit))
    write(path / "TRAJECTORY.json", run.record_trajectory(log, spec, summary))
    return fit


def seed_records(stage, directory, frozen, seed, pid, fits, original, source, identity, admission):
    entry = frozen["matrix"][exp.SEEDS.index(seed)]
    model, dataset, winner = (entry[key] for key in ("model", "dataset", "candidate_id"))
    attempt = directory / f"seed_{seed}_attempts/run_fixture"
    if seed != exp.SEEDS[0]:
        spec = next(spec for spec in frozen["candidate_configs"] if spec["id"] == winner)
        fits = [fit_record(attempt, spec, seed, .75, model, dataset)]
    fit = next(fit for fit in fits if fit["candidate_id"] == winner)
    search = dict(candidates=fits if seed == exp.SEEDS[0] else [], winner=winner, seed=seed)
    if seed != exp.SEEDS[0]:
        search["reused_search_seed"] = exp.SEEDS[0]
    write(attempt / "CANDIDATE_SEARCH.json", search)
    seal = dict(matrix_entry=entry, matrix_sha256=tables.sha(directory / "CONFIGURATION_FROZEN.json"),
                test_opened=False, **fit["checkpoint"])
    seal_path = attempt / "SELECTION_FROZEN.json"
    receipt_path = attempt / "TEST_AUTHORIZED.json"
    write(seal_path, seal)
    write(receipt_path, exp.authorization(entry, seal, tables.sha(seal_path)))
    write(attempt / "POPULATION.json", identity)
    write(attempt / "SOURCE.json", original)
    write(attempt / "RECHECK_SOURCE.json", source)
    graph = graph_receipt("fit", ("train", "validation"), dataset) if model == "MGOE" else {}
    test_graph = graph_receipt("test", ("test",), dataset) if model == "MGOE" else {}
    preprocessing = dict(cache_hit=True, seconds=1, total_seconds=2, cache_bytes=100, graph_source_receipt=graph)
    threads = 2 if dataset == "kuairand" and model in {"MGOE", "MMFI"} else 1
    hardware = dict(**exp.RUNTIME, device="cuda:0", precision="float32",
                    gpu_uuid="fixture", cuda_visible_devices=DEVICE, threads=threads)
    diagnostics = sum(fit.get("validation_diagnostics_seconds", 0) for fit in fits)
    searching = len(fits) > 1
    endpoint = evaluation(entry["routing"], dataset, model)
    endpoint.update(**dict.fromkeys(exp.MEMORY, 1), preprocessing_seconds=1, endpoint_wall_seconds=2,
                    accelerator_seconds=.125*len(endpoint["members"]))
    result = dict(
        event="complete", status="COMPLETE", model=model, dataset=dataset, seed=seed, candidate_id=winner,
        fit=fit, attempt=str(attempt), backend=hardware, command=["fixture"], preprocessing=preprocessing,
        validation_diagnostics_seconds=diagnostics, wall_seconds=40,
        extra_search_seconds=diagnostics + 10*(len(fits)-1), tuning_seconds=diagnostics + 30*searching,
        test=dict(role="test", metrics=metrics(.25), selection=seal,
                  test_receipt_sha256=tables.sha(receipt_path), graph_source_receipt=test_graph,
                  cost=endpoint),
    )
    write(directory / f"seed_{seed}.json", result)
    append(attempt / "events.jsonl",
           dict(event="start", model=model, dataset=dataset, seed=seed, protocol=exp.PROTOCOL,
                hardware=hardware, source_sha256=original["sha256"], recheck_source_sha256=source["sha256"],
                candidates=frozen["candidate_configs"], command=result["command"]),
           dict(event="data", identity=identity, preprocessing=preprocessing),
           dict(event="test_authorized", seed=seed, epoch=seal["epoch"], state_sha256=seal["state_sha256"]), result)
    key = dict(model=model, dataset=dataset, seed=seed)
    env = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"),
                        str(threads))
    card = admission["cards"][0]
    append(stage / "resources/launches.jsonl",
           dict(**key, pid=pid, event="launch", utc="01", runtime=exp.RUNTIME, recheck_source=source,
                source_sha256=original["sha256"], argv=["launcher", "--threads", str(threads)], env=env, gpu=card,
                reserve_mib=card["proposed_reserve_mib"], allocator_mib=512, cuda_usable_mib=launch.USABLE_MIB),
           dict(**key, pid=pid, event="exit", utc="03", returncode=0, gpu_uuid=DEVICE, wall_seconds=41,
                attempts=[str(attempt)], test_authorizations=[str(receipt_path)]))
    append(stage / "resources/samples.jsonl",
           dict(**admission, **key, event="admission", requested_uuid=DEVICE),
           dict(utc="02", host_ram_fraction=.4, cards=[dict(uuid=DEVICE, session_pids_mib={str(pid): pid})]))


@pytest.fixture
def stage(tmp_path, monkeypatch):
    identities = {dataset: population(dataset) for dataset in exp.DATASETS}
    support = {key: 10 if key.endswith("_count") else 4 if key.endswith("_positive") else 6
               for key in exp.SUPPORT}
    populations = {(dataset, role): tuple(support.values()) for dataset in exp.DATASETS for role in tables.ROLES}
    old_validation, historical = {}, []
    for dataset in exp.DATASETS:
        for seed in exp.SEEDS:
            for model in (*exp.ROUTING, "STEM", "HiNet", "AREAD", "M3oE", "HyperGate", "AutoIFS", "CP"):
                endpoint = f"historic-{model}-{dataset}-{seed}"
                old_validation[model, dataset, seed] = dict(
                    **metrics(.5 if model != "MMFI" else .9), selected_epoch=1, selection_receipt=endpoint)
                historical.append(dict(
                    model=model, dataset=dataset, seed=seed, role="test", arm=model,
                    estimator="fixed_ema" if model == "CP" else "online", endpoint_id=endpoint,
                    source="EXP068" if model in ("M3oE", "HyperGate", "AutoIFS", "CP") else tables.PUBLISHED_SOURCE,
                    **metrics(.9),
                ))
    monkeypatch.setattr(exp, "git_blob", lambda *args: json.dumps(dict(datasets=identities)).encode())
    monkeypatch.setattr(exp, "historical_inputs", lambda value: (historical, old_validation, populations))
    monkeypatch.setattr(exp, "approved_candidates", lambda registry, model, dataset: candidates(model))
    monkeypatch.setattr(exp, "historical_graph", lambda dataset: (
        graph_receipt("fit", ("train", "validation"), dataset), graph_receipt("test", ("test",), dataset)))
    resolve_group = run.resolve_group

    def resolve_fixture(model, dataset):
        original, _, modules = resolve_group(model, dataset)
        return original, candidates(model), modules

    monkeypatch.setattr(run, "resolve_group", resolve_fixture)
    monkeypatch.setattr(launch, "host_ram_fraction", lambda: .4)
    monkeypatch.setattr(launch, "workers", lambda _: {pid: (DEVICE, 1280) for pid in range(4)})
    monkeypatch.setattr(launch, "query", lambda kind, _: [
        ["0", DEVICE, "Fixture", "5000", "24576", "330", "350"]] if kind == "gpu" else
        [[DEVICE, str(pid), "600"] for pid in range(3)])
    monkeypatch.setattr(launch, "utc", lambda: "00")
    admission = json.loads(json.dumps(launch.sample(tmp_path, launch.USABLE_MIB, 1536)))
    sources = {}
    for i, (model, dataset) in enumerate((model, dataset) for model in exp.ROUTING for dataset in exp.DATASETS):
        directory = tmp_path / "raw" / model / dataset
        seed = exp.SEEDS[0]
        attempt = directory / f"seed_{seed}_attempts/run_fixture"
        specs = candidates(model)
        fits = [fit_record(attempt, spec, seed, value, model, dataset)
                for spec, value in zip(specs, [.75, .75, .7], strict=True)]
        original, source = sources[model, dataset] = exp.group_sources(model, dataset, specs)
        graph = graph_receipt("fit", ("train", "validation"), dataset)
        common = dict(model=model, dataset=dataset, protocol=exp.PROTOCOL, data_identity=identities[dataset],
                      source_sha256=original["sha256"], recheck_source_sha256=source["sha256"],
                      config_sha256=source["config_sha256"], graph_source_receipt={
                          key: graph[key] for key in ("source", "roles", "source_sha256")} if model == "MGOE" else {})
        winner = specs[0]
        matrix = dict(**common, candidate_id=winner["id"], **{
            key: winner[key] for key in ("lr", "config", "model_module", "routing")})
        frozen = dict(
            **common, candidate_configs=specs, status="FROZEN", selection_seed=seed, selected_id=winner["id"],
            selected_lr=winner["lr"], validation_only_selection=True, test_opened=False,
            promoted_selection=fits[0]["checkpoint"], matrix=[dict(seed=seed, **matrix) for seed in exp.SEEDS],
            candidate_selection=[dict(id=fit["candidate_id"], lr=fit["lr"], best_epoch=fit["best_epoch"],
                                      validation=fit["validation"]) for fit in fits],
        )
        write(directory / "CONFIGURATION_FROZEN.json", frozen)
        for j, seed in enumerate(exp.SEEDS):
            seed_records(tmp_path, directory, frozen, seed, 100 + i*5 + j, fits, original, source,
                         identities[dataset], admission)
    return tmp_path, populations, sources


def read_csv(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def write_events(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def candidate_case(stage, model, dataset):
    attempt = stage / f"raw/{model}/{dataset}/seed_2022_attempts/run_fixture"
    spec = candidates(model)[1]
    fit = exp.read_json(attempt / "CANDIDATE_SEARCH.json")["candidates"][1]
    return attempt, spec, fit, attempt / "candidates" / spec["id"] / "events.jsonl"


@pytest.mark.parametrize("event", ["test_authorized", "test", "fit_complete"])
def test_discarded_candidate_rejects_extra_events(stage, event):
    path, populations, _ = stage
    attempt, spec, fit, log = candidate_case(path, "MMFI", "movielens")
    records = exp.events(log)
    records.insert(2, {"event": event})
    write_events(log, records)
    with pytest.raises(ValueError, match="candidate event sequence"):
        exp.read_fit(attempt, fit, spec, populations, "movielens", 2022, "MMFI", TRAIN_COUNTS)


def test_candidate_rejects_mismatched_fit_completion(stage):
    path, populations, _ = stage
    attempt, spec, fit, log = candidate_case(path, "MMFI", "movielens")
    records = exp.events(log)
    records[-2]["cost"]["seconds"] += 1
    write_events(log, records)
    with pytest.raises(ValueError, match="fit completion differs"):
        exp.read_fit(attempt, fit, spec, populations, "movielens", 2022, "MMFI", TRAIN_COUNTS)


def test_all_groups_match_runner_sources_and_include_model_dependencies():
    registry = exp.read_json(exp.REPO / exp.EXPERIMENT / "recheck/configs.json")
    for model in exp.ROUTING:
        for dataset in exp.DATASETS:
            specs = exp.approved_candidates(registry, model, dataset)
            original, recheck = exp.group_sources(model, dataset, specs)
            assert original == run.runner.source_receipt(model)
            assert recheck == run.recheck_source_receipt(model, dataset)
            assert any(f"/{model}/model.py" in path for path in original["files"])
            assert any(path.endswith("/recheck/examples/train.py") for path in recheck["files"])
            if model == "MGOE":
                assert any(path.endswith("/recheck/MGOE/diagnostics.py") for path in recheck["files"])


@pytest.mark.parametrize("filename,missing", [("SOURCE.json", "/MMFI/model.py"),
                                                ("RECHECK_SOURCE.json", "/recheck/MMFI/model.py")])
def test_consistent_but_incomplete_source_receipt_rejected(stage, filename, missing):
    path, populations, sources = stage
    matrix = path / "raw/MMFI/movielens/CONFIGURATION_FROZEN.json"
    frozen = exp.read_json(matrix)
    attempt = matrix.parent / "seed_2022_attempts/run_fixture"
    result_path = matrix.parent / "seed_2022.json"
    original, recheck = deepcopy(sources["MMFI", "movielens"])
    receipt = original if filename == "SOURCE.json" else recheck
    receipt["files"] = {key: value for key, value in receipt["files"].items() if not key.endswith(missing)}
    original["sha256"] = exp.digest(original["files"])
    recheck["source_sha256"] = original["sha256"]
    recheck["sha256"] = exp.digest({key: value for key, value in recheck.items() if key != "sha256"})
    write(attempt / "SOURCE.json", original)
    write(attempt / "RECHECK_SOURCE.json", recheck)
    for entry in (frozen, *frozen["matrix"]):
        entry.update(source_sha256=original["sha256"], recheck_source_sha256=recheck["sha256"])
    write(matrix, frozen)
    selection_path, auth_path = (attempt / name for name in ("SELECTION_FROZEN.json", "TEST_AUTHORIZED.json"))
    seal = exp.read_json(selection_path)
    seal.update(matrix_entry=frozen["matrix"][0], matrix_sha256=tables.sha(matrix))
    write(selection_path, seal)
    write(auth_path, exp.authorization(seal["matrix_entry"], seal, tables.sha(selection_path)))
    result = exp.read_json(result_path)
    result["test"].update(selection=seal, test_receipt_sha256=tables.sha(auth_path))
    write(result_path, result)
    log = attempt / "events.jsonl"
    events = exp.events(log)
    events[0].update(source_sha256=original["sha256"], recheck_source_sha256=recheck["sha256"])
    events[-1] = result
    write_events(log, events)
    with pytest.raises(ValueError, match="source/configuration identity differs"):
        exp.read_seed(path, matrix, frozen, 2022, populations, sources["MMFI", "movielens"])


@pytest.mark.parametrize("role,field", [("train", "key_sha256"), ("validation", "projection_sha256"),
                                         ("test", "row_sha256"), ("test", "source")])
def test_graph_identity_binds_actual_pinned_role_receipts(role, field):
    fit, test = deepcopy(exp.historical_graph("kuairand"))
    exp.verify_graph(exp.graph_identity(fit), fit, test, "kuairand", "fixture")
    changed = test if role == "test" else fit
    if field == "source":
        changed[field] = "different graph source"
    else:
        changed["roles"][role].pop(field)
    with pytest.raises(ValueError, match="role-scoped graph input identity differs"):
        exp.verify_graph(exp.graph_identity(fit), fit, test, "kuairand", "fixture")


@pytest.mark.parametrize("mutation,error", [("missing", "diagnostics receipt"), ("path", "diagnostics receipt"),
                                             ("coverage", "subgroup coverage"), ("cost", "wall time"),
                                             ("accelerator", "accelerator_seconds")])
def test_mgoe_diagnostic_receipt_is_required_and_bound(stage, mutation, error):
    path, _, _ = stage
    _, spec, fit, log = candidate_case(path, "MGOE", "kuairand")
    diagnostic = log.parent / "VALIDATION_DIAGNOSTICS.json"
    if mutation == "missing":
        diagnostic.unlink()
    elif mutation == "path":
        fit["validation_diagnostics"] = str(diagnostic.with_name("OTHER.json"))
    else:
        evidence = exp.read_json(diagnostic)
        if mutation == "coverage":
            evidence["domains"]["d1"]["task1"]["frequency"]["positive"]["n"] -= 1
        elif mutation == "accelerator":
            evidence["cost"]["accelerator_seconds"] += .125
        else:
            evidence["cost"]["seconds"] = fit["validation_diagnostics_seconds"] + 1
        write(diagnostic, evidence)
    with pytest.raises(ValueError, match=error):
        exp.verify_diagnostics(log.parent, fit, spec, "MGOE", 2022)


@pytest.mark.parametrize("model,mutation,error", [
    ("MMFI", "missing_masks", "MMFI mask denominators"),
    ("MMFI", "mask_denominator", "MMFI mask denominators"),
    ("MMFI", "mask_count", "MMFI zero-mask counts"),
    ("MPT-Rec", "updates", "training route exposure"),
    ("MPT-Rec", "patience", "Validation patience state"),
    ("MPT-Rec", "negative_time", "invalid seconds"),
    ("MPT-Rec", "duration_sum", "train_seconds"),
])
def test_fit_recomputes_exposure_stopping_costs_and_masks(stage, model, mutation, error):
    path, populations, _ = stage
    attempt, spec, fit, log = candidate_case(path, model, "kuairand")
    records = exp.events(log)
    last = records[-3]
    route = last["training"][1 if model == "MPT-Rec" else 0]
    counters = last["evaluation"]["model_counters"]
    if mutation == "missing_masks":
        counters.clear()
    elif mutation == "mask_denominator":
        counters["total_masks"][1][1] -= 1
    elif mutation == "mask_count":
        counters["zero_masks"][1][1] = counters["total_masks"][1][1] + 1
    elif mutation == "updates":
        route["optimizer_calls"] += 199
        fit["cost"]["optimizer_calls"] += 199
    elif mutation == "patience":
        last["strict_nonimprovements"] = 99
    elif mutation == "negative_time":
        fit["cost"]["train_seconds"] -= 2 * route["seconds"]
        route["seconds"] *= -1
    else:
        fit["cost"]["train_seconds"] += .5
    records[-2]["cost"] = fit["cost"]
    records[-1] = dict(event="candidate_complete", **fit)
    write_events(log, records)
    write(log.with_name("TRAJECTORY.json"), run.record_trajectory(log, spec, fit))
    with pytest.raises(ValueError, match=error):
        exp.read_fit(attempt, fit, spec, populations, "kuairand", 2022, model, TRAIN_COUNTS)


def test_patience_stop_must_be_earned_by_the_ordered_curve(stage):
    path, populations, _ = stage
    control = deepcopy(candidates("MPT-Rec")[0])
    control["config"]["max_epochs"] = 4
    for minimum in (1, 3):
        attempt = path / f"patience_{minimum}"
        control["config"]["min_epochs"] = minimum
        fit = fit_record(attempt, control, 2022, .75, "MPT-Rec", "kuairand", stop_reason="patience")
        if minimum == 1:
            curve, diagnostic_accelerator = exp.read_fit(attempt, fit, control, populations, "kuairand", 2022,
                                                        "MPT-Rec", TRAIN_COUNTS)
            assert len(curve) == 2
            assert diagnostic_accelerator == 0
        else:
            with pytest.raises(ValueError, match="fit stop differs from the approved budget"):
                exp.read_fit(attempt, fit, control, populations, "kuairand", 2022, "MPT-Rec", TRAIN_COUNTS)


@pytest.mark.parametrize("mutation,error", [("missing", "matching GPU admission sample"),
                                             ("host", "host RAM"), ("physical", "physical capacity"),
                                             ("rejected", "admission was rejected"),
                                             ("projection", "session budget")])
def test_rejects_ineligible_admission(stage, mutation, error):
    path, _, _ = stage
    launch_record = exp.events(path / "resources/launches.jsonl")[0]
    samples = exp.events(path / "resources/samples.jsonl")
    sample, card = samples[0], launch_record["gpu"]
    key = (launch_record["model"], launch_record["dataset"], launch_record["seed"])
    exp.verify_admission(launch_record, samples, key, path)
    if mutation == "missing":
        samples.pop(0)
    elif mutation == "host":
        sample["host_ram_fraction"] = .90
    elif mutation == "physical":
        card["physical_unreserved_mib"] = launch_record["reserve_mib"] - 1
    elif mutation == "rejected":
        card["admit"] = False
    else:
        card["session_projected_mib"] = 8193
    sample["cards"][0] = card
    with pytest.raises(ValueError, match=error):
        exp.verify_admission(launch_record, samples, key, path)


def test_full_export_and_relocation(stage, tmp_path):
    stage, _, _ = stage
    exp.export(stage)
    decisions = read_csv(stage / "tables/validation_decision.csv")
    assert len(decisions) == 6
    assert all(row["recommended_source"] == (tables.PUBLISHED_SOURCE if row["model"] == "MMFI" else exp.NEW_SOURCE)
               for row in decisions)
    fit_costs = read_csv(stage / "tables/fit_cost.csv")
    seed_costs = read_csv(stage / "tables/seed_cost.csv")
    assert len(fit_costs) == 42
    assert len(seed_costs) == 30
    for seed in seed_costs:
        key = ("model", "dataset", "seed")
        fits = [fit for fit in fit_costs if all(fit[field] == seed[field] for field in key)]
        has_diagnostics = seed["model"] == "MGOE" and seed["seed"] == "2022"
        expected = {"first": .1875, "second": .375, "third": .5625}
        if seed["dataset"] == "kuairand":
            expected = {candidate: seconds / 2 for candidate, seconds in expected.items()}
        formal, = [fit for fit in fits if fit["accounting"] == "formal"]
        discarded = [fit for fit in fits if fit["accounting"] == "search"]
        discarded_accelerator = sum(float(fit["accelerator_seconds"]) for fit in discarded)
        fit_accelerator = {"MGOE": 2.4375, "MMFI": .75, "MPT-Rec": 2.625}[seed["model"]]
        diagnostic = sum(expected.values()) if has_diagnostics else 0
        for fit in fits:
            expected_fit = expected[fit["candidate_id"]] if has_diagnostics else 0
            assert float(fit["validation_diagnostics_accelerator_seconds"]) == expected_fit
            assert float(fit["accelerator_seconds"]) == fit_accelerator
        assert float(seed["validation_diagnostics_accelerator_seconds"]) == diagnostic
        assert float(seed["formal_accelerator_seconds"]) == float(formal["accelerator_seconds"])
        assert float(seed["search_accelerator_seconds"]) == discarded_accelerator + diagnostic
        assert float(seed["validation_diagnostics_seconds"]) == (3 if has_diagnostics else 0)
        assert float(seed["extra_search_seconds"]) == 10 * len(discarded) + (3 if has_diagnostics else 0)
    assert read_csv(stage / "tables/graph_cost.csv")[0]["observed_build_seconds"] == "0.5"
    assert any(row["milestone"] == "first_at_control_auc"
               for row in read_csv(stage / "tables/mpt_rec_milestones.csv"))
    test = read_csv(stage / "final/test_seed_metrics.csv")
    assert {row["role"] for row in test} == {"test"}
    assert len([row for row in test if row["source"] == exp.NEW_SOURCE]) == 30
    assert len([row for row in test if row["source"] == tables.PUBLISHED_SOURCE and row["model"] == "MGOE"]) == 10
    summary = read_csv(stage / "final/test_paired_summary.csv")
    assert {row["n"] for row in summary} == {"4", "5"}
    assert {"MGOE", "STEM", "HiNet", "M3oE", "HyperGate", "AutoIFS", "CP"} <= {
        row["reference_model"] for row in summary}
    assert all(row["ties"] == row["n"] for row in summary if row["metric"] == "logloss")
    assert all(row["losses"] == row["n"] for row in summary if row["metric"] == "auc")
    recommended = read_csv(stage / "final/test_recommendation.csv")
    assert any(row["model"] == "CP" and row["estimator"] == "fixed_ema" for row in recommended)
    assert any(row["model"] == "AREAD" for row in recommended)
    published = tmp_path / "published"
    for directory in ("raw", "resources"):
        shutil.copytree(stage / directory, published / directory)
    new_row = next(row for row in test if row["source"] == exp.NEW_SOURCE)
    result_path = (published / "final" / new_row["result_path"]).resolve()
    result = exp.read_json(result_path)
    result["test"]["metrics"] = metrics(.98)
    write(result_path, result)
    event_path = (published / "final" / new_row["events_path"]).resolve()
    records = exp.events(event_path)
    records[-1] = result
    write_events(event_path, records)
    exp.export(published)
    assert (published / "tables/validation_decision.csv").read_bytes() == (
        stage / "tables/validation_decision.csv").read_bytes()
    moved = read_csv(published / "final/test_seed_metrics.csv")
    assert float(next(row for row in moved if row["endpoint_id"] == new_row["endpoint_id"])["macro_auc"]) == .98
    assert (published / "final" / new_row["selection_receipt"]).is_file()
    seed = seed_costs[0]
    assert int(seed["nvml_peak_process_mib"]) == int(seed["launch_pid"])
    assert (published / "tables" / seed["samples_path"]).is_file()


def test_rejects_same_lr_substitution_duplicate_authorization_and_later_tie(stage):
    stage, populations, sources = stage
    directory = stage / "raw/MMFI/movielens"
    matrix = directory / "CONFIGURATION_FROZEN.json"
    frozen = exp.read_json(matrix)
    altered = deepcopy(frozen)
    altered["selected_id"] = "second"
    with pytest.raises(ValueError, match="strict Validation selection"):
        exp.verify_matrix(altered, "MMFI", "movielens", population("movielens"), candidates("MMFI"), matrix)
    attempt = directory / "seed_2022_attempts/run_fixture"
    fit = exp.read_json(directory / "seed_2022.json")["fit"]
    with pytest.raises(ValueError, match="earliest validation maximum"):
        exp.read_fit(attempt, {**fit, "best_epoch": 2}, candidates("MMFI")[0], populations, "movielens", 2022,
                     "MMFI", TRAIN_COUNTS)
    write(attempt.parent / "run_second/TEST_AUTHORIZED.json", {})
    with pytest.raises(ValueError, match="one Test authorization"):
        exp.read_seed(stage, matrix, frozen, 2022, populations, sources["MMFI", "movielens"])


@pytest.mark.parametrize("deltas,expected", [
    ([.1, .1, .1, .1, -.5], tables.PUBLISHED_SOURCE),
    ([.5, .1, .1, -.1, 0.0], tables.PUBLISHED_SOURCE),
    ([.1, .1, .1, .1, 0.0], exp.NEW_SOURCE),
])
def test_validation_gate_requires_both_conditions(deltas, expected):
    cohort = [dict(seed=seed, delta_macro_auc=delta, candidate_id="same-lr-winner")
              for seed, delta in zip(exp.SEEDS, deltas, strict=True)]
    decision = exp.validation_decision("MGOE", "movielens", cohort)
    assert decision["recommended_source"] == expected
    assert decision["sensitivity_wins"] == sum(delta > 0 for delta in deltas[1:])


def test_historical_2026_binds_the_pinned_original_validation_seal():
    manifest = tables.read_json(tables.POPULATION_PATH)["datasets"]["kuairand"]
    identity = {key: manifest[key] for key in exp.IDENTITY_FIELDS}
    provenance = exp.git_blob(exp.OLD_COMMIT, exp.ARCHIVE / "final/test_seed_metrics.csv")
    old = next(row for row in csv.DictReader(io.StringIO(provenance.decode()))
               if (row["model"], row["dataset"], row["seed"]) == ("MGOE", "kuairand", "2026"))
    old["seed"] = 2026
    values = exp.historical_selection(old, identity, {})
    assert set(exp.SUPPORT) <= values.keys()
    old["configuration_path"] = old["configuration_path"].replace("_2026_ORIGINAL", "")
    with pytest.raises(ValueError, match="original MGOE KuaiRand 2026"):
        exp.historical_selection(old, identity, {})
