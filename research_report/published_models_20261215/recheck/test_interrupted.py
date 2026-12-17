import csv
import json
from pathlib import Path

import pytest

from research_report.published_models_20261215.recheck import interrupted


GROUP = ("MGOE", "kuairand", 2022)
GPU = "GPU-fixture"


def utc(seconds):
    return f"2026-12-17T09:00:{seconds:02d}+00:00"


def emit(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def make_launch(stage, group, pid, seconds):
    model, dataset, seed = group
    argv = ["/fixture/python", "-u", "-c", "cuda-wrapper", "train.py", "--model", model,
            "--dataset", dataset, "--seed", str(seed), "--output", str(stage / "raw")]
    return dict(event="launch", model=model, dataset=dataset, seed=seed, pid=pid, utc=utc(seconds),
                argv=argv, cwd="/fixture/examples", env={interrupted.SESSION: str(stage)},
                gpu={"uuid": GPU}, source_commit="repo", source_sha256="base",
                recheck_source={"sha256": "recheck"})


def make_exit(launch, attempt, seconds, returncode, mode):
    path = attempt.name if mode == "basename" else str(attempt)
    return dict(event="exit", **{field: launch[field] for field in (*interrupted.KEY, "pid")},
                gpu_uuid=GPU, utc=utc(seconds), wall_seconds=seconds - int(launch["utc"][17:19]),
                returncode=returncode, attempts=[path],
                test_authorizations=[str(attempt / "TEST_AUTHORIZED.json")] if returncode == 0 else [])


def start(launch):
    argv = launch["argv"]
    return dict(event="start", **{field: launch[field] for field in interrupted.KEY},
                hardware={"cuda_visible_devices": GPU}, command=[argv[0], *argv[4:]], cwd=launch["cwd"],
                source_sha256="base", recheck_source_sha256="recheck",
                candidates=[{"id": "source_scale"}, {"id": "source_scale_l2"}])


def official(stage, group, pid, seconds=20):
    model, dataset, seed = group
    directory = stage / "raw" / model / dataset
    attempt = directory / f"seed_{seed}_attempts/run_completed"
    launch = make_launch(stage, group, pid, seconds)
    (attempt / "TEST_AUTHORIZED.json").parent.mkdir(parents=True, exist_ok=True)
    (attempt / "TEST_AUTHORIZED.json").write_text("{}")
    result = dict(event="complete", status="COMPLETE", attempt=str(attempt),
                  model=model, dataset=dataset, seed=seed)
    (directory / f"seed_{seed}.json").write_text(json.dumps(result))
    emit(stage / "resources/launches.jsonl", launch, make_exit(launch, attempt, seconds + 5, 0, "absolute"))
    return attempt


def sample(seconds, pids, reservations=()):
    return dict(event="sample", utc=utc(seconds),
                cards=[{"uuid": GPU, "session_pids_mib": pids,
                        "session_reservations_mib": {pid: 1024 for pid in reservations}},
                       {"uuid": "GPU-unrelated", "session_pids_mib": {"101": 9000},
                        "session_reservations_mib": {"101": 9000}}])


def attempt_costs(attempt, launch):
    graph = dict(cache_key="graph", cache_hit=False, access_seconds=2, build_seconds=1)
    emit(attempt / "events.jsonl", start(launch),
         dict(event="data", preprocessing=dict(cache_hit=False, seconds=2, total_seconds=10,
              graph_source_receipt=dict(cache_key="keys", cache_hit=False, access_seconds=8, build_seconds=7))))
    member = dict(route=0, total_parameters=12, trainable_parameters=10, graph_receipt=graph,
                  train_graph_coverage_cost=dict(seconds=0.5, accelerator_seconds=0.25))
    epoch = dict(event="validation", epoch=1,
                 training=[dict(seconds=4, accelerator_seconds=2, optimizer_calls=3,
                                refresh_cost=dict(seconds=1, accelerator_seconds=0.25))],
                 evaluation=dict(metrics_seconds=1, members=[dict(seconds=2, accelerator_seconds=1)]))
    for candidate_id in ("source_scale", "source_scale_l2"):
        log = attempt / "candidates" / candidate_id / "events.jsonl"
        setup = dict(event="model_setup", build_seconds=5, members=[member])
        emit(log, dict(event="candidate_start", candidate={"id": candidate_id}), setup, epoch)
        if candidate_id == "source_scale":
            diagnostic = log.with_name("VALIDATION_DIAGNOSTICS.json")
            diagnostic.write_text(json.dumps({
                "cost": {"seconds": 0.6, "accelerator_seconds": 0.5,
                         "members": [{"accelerator_seconds": 0.5}]},
            }))
            emit(log, dict(event="fit_complete", cost=dict(seconds=14, build_seconds=5, train_seconds=4,
                      train_accelerator_seconds=2, refresh_seconds=1, refresh_accelerator_seconds=0.25,
                      validation_seconds=3, validation_accelerator_seconds=1, optimizer_calls=3,
                      graph_coverage_accelerator_seconds=0.25, accelerator_peak_allocated_bytes=100,
                      accelerator_peak_reserved_bytes=200, host_peak_rss_bytes=300)),
                 dict(event="candidate_complete", validation_diagnostics=str(diagnostic),
                      validation_diagnostics_seconds=0.75))
            member = dict(member, graph_receipt=dict(graph, cache_hit=True, access_seconds=0.25))
        else:
            with log.open("a") as out:
                out.write('{"event":"validation",')


@pytest.fixture
def scenario(tmp_path):
    stage = tmp_path / "original"
    launch = make_launch(stage, GROUP, 101, 0)
    emit(stage / "resources/launches.jsonl", launch)
    finished = official(stage, GROUP, 102)
    aborted = finished.with_name("run_interrupted")
    attempt_costs(aborted, launch)
    emit(stage / "resources/samples.jsonl", sample(1, {}, ("101",)), sample(2, {"101": None}),
         sample(5, {"101": 300}), sample(7, {"101": 500}),
         sample(21, {"101": 2000, "102": 600}))
    return stage, aborted, launch


def test_interrupted_costs_csv_after_relocation(scenario, tmp_path):
    stage, _, _ = scenario
    for pid, group in enumerate(interrupted.GROUPS, 200):
        if group != GROUP:
            official(stage, group, pid)
    moved = tmp_path / "relocated"
    stage.rename(moved)

    interrupted.main(["--stage", str(moved)])
    table = moved / "tables/interrupted_attempts.csv"
    with table.open() as stream:
        row, = csv.DictReader(stream)
    assert row["attempt"].endswith("/run_interrupted")
    assert row["replacement_attempt"].endswith("/run_completed")
    assert Path(table.parent / row["replacement_result"]).is_file()
    assert not stage.exists()
    assert row["launch_session"] == str(stage)
    assert row["launch_pid"] == "101" and row["replacement_launch_pid"] == "102"
    assert row["launch_binding"] == "unmatched_launch"
    assert row["exit_utc"] == row["exit_returncode"] == row["wall_seconds"] == ""
    assert float(row["wall_lower_bound_seconds"]) == 7
    assert row["first_alive_sample_utc"] == utc(1) and row["last_alive_sample_utc"] == utc(7)
    assert row["nvml_peak_process_mib"] == "500" and row["nvml_process_samples"] == "2"
    assert row["test_authorized"] == row["test_completed"] == "False"
    assert len(list((moved / "raw").glob("*/*/seed_*_attempts/*/TEST_AUTHORIZED.json"))) == 30

    first, partial = json.loads(row["candidate_progress"])
    assert (first["candidate_id"], first["last_event"]) == ("source_scale", "candidate_complete")
    assert (partial["candidate_id"], partial["last_event"], partial["last_validation_epoch"]) == (
        "source_scale_l2", "validation", 1)
    assert first["fit_completed"] and not partial["fit_completed"]
    assert row["validation_epochs_completed"] == "2" and row["fits_completed"] == "1"
    assert float(row["train_seconds"]) == 8 and float(row["validation_seconds"]) == 6
    assert float(row["build_seconds"]) == 10 and float(row["refresh_seconds"]) == 2
    assert float(row["graph_coverage_seconds"]) == 1 and float(row["graph_coverage_accelerator_seconds"]) == 0.5
    assert float(row["graph_access_seconds"]) == 10.25 and float(row["observed_graph_build_seconds"]) == 8
    assert row["graph_cache_hits"] == "1" and row["graph_cache_misses"] == "2"
    assert float(row["completed_fits_wall_seconds"]) == 14
    assert float(row["validation_diagnostics_seconds"]) == 0.75
    assert first["validation_diagnostics_seconds"] == 0.75
    assert first["validation_diagnostics_accelerator_seconds"] == 0.5
    assert partial["validation_diagnostics_accelerator_seconds"] is None
    assert float(row["validation_diagnostics_accelerator_seconds"]) == 0.5
    assert float(row["validation_accelerator_seconds"]) == 2


def test_pretest_exit_and_no_second_test(scenario):
    stage, attempt, launch = scenario
    emit(stage / "resources/launches.jsonl", make_exit(launch, attempt, 9, 143, "basename"))
    row, = interrupted.collect(stage, [GROUP])
    assert row["launch_binding"] == "exit_ledger"
    assert row["exit_returncode"] == 143 and row["wall_seconds"] == 9
    assert row["wall_lower_bound_seconds"] == 7
    write_target = attempt / "TEST_AUTHORIZED.json"
    write_target.write_text("{}")
    with pytest.raises(ValueError, match="noncanonical attempt has Test authorization"):
        list(interrupted.collect(stage, [GROUP]))


def test_console_disambiguates_two_missing_exits(scenario):
    stage, attempt, first = scenario
    second = make_launch(stage, GROUP, 111, 10)
    emit(stage / "resources/launches.jsonl", second)
    other = attempt.with_name("run_z_abandoned_second")
    other_data = dict(event="data", preprocessing=dict(cache_hit=True, seconds=0.2, total_seconds=1.5))
    emit(other / "events.jsonl", start(second), other_data)
    with pytest.raises(ValueError, match="expected one unmatched compatible launch"):
        list(interrupted.collect(stage, [GROUP]))

    model, dataset, seed = GROUP
    console = stage / f"console/{model}-{dataset}-{seed}.fixture.log"
    emit(console, second, other_data)
    rows = {Path(row["attempt"]).name: row for row in interrupted.collect(stage, [GROUP])}
    disambiguated = rows[other.name]
    assert disambiguated["launch_pid"] == 111 and disambiguated["launch_binding"] == "console_event"
    assert disambiguated["console_path"] == f"../console/{console.name}"
    assert disambiguated["wall_lower_bound_seconds"] is None
    assert disambiguated["validation_diagnostics_accelerator_seconds"] == 0
    assert rows[attempt.name]["launch_pid"] == first["pid"]


def test_cli_waits_for_complete_matrix(scenario):
    stage, _, _ = scenario
    with pytest.raises(ValueError, match="after every official seed completes"):
        interrupted.main(["--stage", str(stage)])
    assert not (stage / "tables/interrupted_attempts.csv").exists()
