"""Exercise the scalar exporter without a model, dataset or device."""

from copy import deepcopy
import csv
import io
import json
import math
import shutil

import pytest

from research_report.published_models_20261215 import tables
from research_report.published_models_20261215.recheck import export as exp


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
                train_domain_counts=[10, 10, 10], split_rows=dict(train=30, validation=30, test=30),
                split_row_fingerprints={role: f"{dataset}-{role}" for role in ("train", "validation", "test")},
                split_row_id_hashes={role: f"{role}-row-id" for role in ("train", "validation", "test")})


def candidates(model):
    ids = (exp.LONG_CONTROL, "other", "third") if model == "MPT-Rec" else ("first", "second", "third")
    return [dict(id=key, lr=.001, overrides={}, routing=exp.ROUTING[model], model_module="toy",
                 config=dict(batch_size=10, max_epochs=2, min_epochs=1, patience=1)) for key in ids]


def graph_receipt(key, roles=()):
    return dict(source="fixture", source_sha256={"dataset": "hash"},
                roles={role: {"rows": 30} for role in roles}, cache_key=key, cache_hit=key == "test",
                cache_bytes=12, access_seconds=1, build_seconds=.5, process_peak_rss_bytes=100)


def fit_record(attempt, spec, seed, value, model):
    path = attempt / "candidates" / spec["id"]
    log = path / "events.jsonl"
    members = [dict(route=i, domain=domain, task=task, route_seed=seed + i * 100_000,
                    trainable_parameters=3, total_parameters=3)
               for i, (domain, task) in enumerate(exp.ROUTES[spec["routing"]])]
    if model == "MGOE":
        for member in members:
            member["graph_receipt"] = graph_receipt(f"train-{member['route']}")
    validation = metrics(value)
    selected = dict(candidate_id=spec["id"], epoch=1, validation=validation,
                    optimizer_steps=[1 for _ in members], state_sha256=[exp.digest(spec["id"]) for _ in members],
                    member_graph_cache_keys=[member.get("graph_receipt", {}).get("cache_key") for member in members])
    epoch_log = [
        dict(event="validation", seed=seed, lr=spec["lr"], epoch=i, metrics=validation,
             strict_nonimprovements=i-1,
             training=[dict(route=member["route"], optimizer_calls=1, rows=10, labels=20, seconds=1)
                       for member in members], evaluation=dict(metrics_seconds=1, members=[dict(seconds=1)]))
        for i in (1, 2)
    ]
    costs = dict.fromkeys(exp.FIT_COST, 0)
    costs.update(seconds=10, build_seconds=1, optimizer_calls=2*len(members), train_examples=20*len(members),
                 train_labels=40*len(members), trainable_parameters=3*len(members), total_parameters=3*len(members))
    fit = dict(candidate_id=spec["id"], seed=seed, lr=spec["lr"], config=spec["config"], validation=validation,
               model_module=spec["model_module"], best_epoch=1, last_epoch=2, last_validation=validation,
               epochs_after_best=1, members=members, checkpoint=selected, stop_reason="max_budget",
               cost=costs, events=str(log))
    if model == "MGOE" and seed == exp.SEEDS[0]:
        write(path / "VALIDATION_DIAGNOSTICS.json", {"role": "validation"})
        fit["validation_diagnostics_seconds"] = 1
    append(log, dict(event="candidate_start", seed=seed, candidate=spec), dict(event="model_setup", members=members),
           *epoch_log, dict(event="candidate_complete", **fit))
    for row in epoch_log:
        row["cumulative_measured_seconds"] = 1 + row["epoch"] * (2 + len(members))
        for route in row["training"]:
            route["cumulative_optimizer_calls"] = row["epoch"]
    write(path / "TRAJECTORY.json", dict(candidate_id=spec["id"], max_epochs=2, selected_epoch=1,
                                         stop_reason="max_budget", epochs=epoch_log))
    return fit


def seed_records(stage, directory, frozen, seed, pid, fits, original, source, identity):
    entry = frozen["matrix"][exp.SEEDS.index(seed)]
    model, dataset, winner = (entry[key] for key in ("model", "dataset", "candidate_id"))
    attempt = directory / f"seed_{seed}_attempts/run_fixture"
    if seed != exp.SEEDS[0]:
        spec = next(spec for spec in frozen["candidate_configs"] if spec["id"] == winner)
        fits = [fit_record(attempt, spec, seed, .75, model)]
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
    graph = graph_receipt("fit", ("train", "validation")) if model == "MGOE" else {}
    test_graph = graph_receipt("test", ("test",)) if model == "MGOE" else {}
    preprocessing = dict(cache_hit=True, seconds=1, total_seconds=2, cache_bytes=100, graph_source_receipt=graph)
    device = "GPU-fixture"
    hardware = dict(**exp.RUNTIME, device="cuda:0", precision="float32",
                    gpu_uuid="fixture", cuda_visible_devices=device)
    diagnostics = sum(fit.get("validation_diagnostics_seconds", 0) for fit in fits)
    searching = len(fits) > 1
    result = dict(
        event="complete", status="COMPLETE", model=model, dataset=dataset, seed=seed, candidate_id=winner,
        fit=fit, attempt=str(attempt), backend=hardware, command=["fixture"], preprocessing=preprocessing,
        validation_diagnostics_seconds=diagnostics, wall_seconds=30,
        extra_search_seconds=diagnostics + 10*(len(fits)-1), tuning_seconds=diagnostics + 30*searching,
        test=dict(role="test", metrics=metrics(.25), selection=seal,
                  test_receipt_sha256=tables.sha(receipt_path), graph_source_receipt=test_graph,
                  cost=dict(members=[dict(seconds=1)], **dict.fromkeys(
                      (*exp.MEMORY, "accelerator_seconds", "preprocessing_seconds", "endpoint_wall_seconds",
                       "metrics_seconds"), 1))),
    )
    write(directory / f"seed_{seed}.json", result)
    append(attempt / "events.jsonl",
           dict(event="start", model=model, dataset=dataset, seed=seed, protocol=exp.PROTOCOL,
                hardware=hardware, source_sha256=original["sha256"], recheck_source_sha256=source["sha256"],
                candidates=frozen["candidate_configs"], command=result["command"]),
           dict(event="data", identity=identity, preprocessing=preprocessing),
           dict(event="test_authorized", seed=seed, epoch=seal["epoch"], state_sha256=seal["state_sha256"]), result)
    key = dict(model=model, dataset=dataset, seed=seed, pid=pid)
    append(stage / "resources/launches.jsonl",
           dict(**key, event="launch", utc="01", runtime=exp.RUNTIME, recheck_source=source,
                source_sha256=original["sha256"], argv=["launcher"], gpu={"uuid": device}),
           dict(**key, event="exit", utc="03", returncode=0, gpu_uuid=device, wall_seconds=31,
                attempts=[str(attempt)], test_authorizations=[str(receipt_path)]))
    append(stage / "resources/samples.jsonl",
           dict(utc="02", host_ram_fraction=.4, cards=[dict(uuid=device, session_pids_mib={str(pid): pid})]))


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
    for i, (model, dataset) in enumerate((model, dataset) for model in exp.ROUTING for dataset in exp.DATASETS):
        directory = tmp_path / "raw" / model / dataset
        seed = exp.SEEDS[0]
        attempt = directory / f"seed_{seed}_attempts/run_fixture"
        specs = candidates(model)
        fits = [fit_record(attempt, spec, seed, value, model)
                for spec, value in zip(specs, [.75, .75, .7], strict=True)]
        old_file = f"{exp.EXPERIMENT}/runner.py"
        new_file = f"{exp.EXPERIMENT}/recheck/run.py"
        originals = {old_file: exp.source_sha(old_file)}
        original = dict(files=originals, sha256=exp.digest(originals))
        source = dict(files={new_file: exp.source_sha(new_file)}, source_sha256=original["sha256"],
                      config_sha256=exp.digest(specs))
        source["sha256"] = exp.digest(source)
        graph = graph_receipt("fit", ("train", "validation"))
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
            seed_records(tmp_path, directory, frozen, seed, 100 + i*5 + j, fits, original, source, identities[dataset])
    return tmp_path, populations


def read_csv(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def test_full_export_and_relocation(stage, tmp_path):
    stage, _ = stage
    exp.export(stage)
    decisions = read_csv(stage / "tables/validation_decision.csv")
    assert len(decisions) == 6
    assert all(row["recommended_source"] == (tables.PUBLISHED_SOURCE if row["model"] == "MMFI" else exp.NEW_SOURCE)
               for row in decisions)
    assert len(read_csv(stage / "tables/fit_cost.csv")) == 42
    assert len(read_csv(stage / "tables/seed_cost.csv")) == 30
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
    for directory in ("raw", "resources", "final", "tables"):
        shutil.copytree(stage / directory, published / directory)
    new_row = next(row for row in test if row["source"] == exp.NEW_SOURCE)
    assert (published / "final" / new_row["selection_receipt"]).is_file()
    seed = read_csv(stage / "tables/seed_cost.csv")[0]
    assert int(seed["nvml_peak_process_mib"]) == int(seed["launch_pid"])
    assert (published / "tables" / seed["samples_path"]).is_file()


def test_rejects_same_lr_substitution_duplicate_authorization_and_later_tie(stage):
    stage, populations = stage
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
        exp.read_fit(attempt, {**fit, "best_epoch": 2}, candidates("MMFI")[0], populations, "movielens", 2022)
    write(attempt.parent / "run_second/TEST_AUTHORIZED.json", {})
    with pytest.raises(ValueError, match="one Test authorization"):
        exp.read_seed(stage, matrix, frozen, 2022, populations)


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
