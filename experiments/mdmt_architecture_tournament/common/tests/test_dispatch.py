import json
from types import SimpleNamespace

import pytest

from common import dispatch as d
from common.config import parse_config


GIB_IN_KIB = 1024 ** 2


def host_ram(available_gib):
    return d.HostRAM(60 * GIB_IN_KIB, available_gib * GIB_IN_KIB)


def test_stage_zero_paths_and_explicit_worker_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr("common.config.SUITE_ROOT", tmp_path)
    jobs = d.stage0_jobs()
    assert len(jobs) == 8
    assert {job.row["seed"] for job in jobs} == {2022}
    assert {job.kind for job in jobs if job.mode == "smoke"} == {
        (dataset, arm) for dataset in d.DATA_HASHES for arm in (d.PRIMARY, d.CONTROL, d.NO_BRIDGE)
    }
    assert {job.kind for job in jobs if job.mode == "benchmark"} == {
        (dataset, d.PRIMARY) for dataset in d.DATA_HASHES
    }
    for job in jobs:
        _, path, _ = job.paths()
        command = job.command(path)
        cfg = parse_config(command[3:])
        assert command[:3] == [str(d.PYTHON), "-B", "train.py"]
        assert cfg["device"] == "cuda:0" and cfg["batch_size"] == 1024
        assert cfg["pair_k"] == 16 and cfg["calibration_batch"] == 128
        assert cfg["preflight_steps"] == (200 if job.mode == "benchmark" else None)
        assert cfg["smoke"] == (job.mode == "smoke")
    smoke = jobs[0]
    smoke.paths()[1].mkdir(parents=True)
    formal = d.Job({**smoke.row, "stage": 1})
    assert formal.paths()[1].name == "attempt1"
    formal.paths()[2].touch()
    assert formal.paths()[1].name == "attempt2"
    assert formal.command(formal.paths()[1], "interrupted")[-2:] == ["--attempt-reason", "interrupted"]
    assert smoke.paths()[1].parent.name == "attempt2"


def test_independent_gpu_ram_and_session_memory_limits():
    card = dict(used_mib=20399, total_mib=24000, free_mib=3601, power_w=254.9, limit_w=300,
                pids={99999: 16000})
    ram = host_ram(20)
    assert d.admission(card, ram, 1900, 6000, 2192) == "admit"
    assert d.admission(card, ram, 1900, 6000, 2193) == "session_gpu_memory"
    assert d.admission(card, ram, 1900, 6000, 100, starting=True) == "startup_or_calibration"
    assert d.admission(card, ram, 1900, 6000, 0, active=True) == "startup_or_calibration"
    assert d.admission(card, host_ram(6), 0, 0, 100) == "host_ram"
    assert d.admission(card, d.HostRAM(ram.total_kib, host_ram(6).available_kib + 1), 0, 0, 100) == "admit"
    for busy in (dict(card, used_mib=20400), dict(card, power_w=255)):
        assert d.admission(busy, ram, 0, 0, 100) == "current_gpu_memory_or_power"
    assert d.admission(card, ram, 0, 0, 3602) == "admit"
    assert d.admission(card, ram, 0, 0, 3550, cuda_total_mib=23900) == "physical_gpu_memory"
    assert d.admission(card, ram, 0, 0, 3501, cuda_total_mib=23900) == "admit"
    memory = dict(nvml_process_bytes=d.MIB * 2000, current_cuda_reserved_bytes=d.MIB * 1800,
                  peak_cuda_reserved_bytes=d.MIB * 1850 + 1)
    assert d.full_peak_mib(memory) == 2051


def test_stop_controls_in_both_workspaces(tmp_path, monkeypatch):
    paths = (tmp_path / "original.json", tmp_path / "scheme3.json")
    monkeypatch.setattr(d, "STOP_FILES", paths)
    supervisor = d.Supervisor(tmp_path, -1)
    for path in paths:
        path.write_text('{"stop": false}')
        supervisor.check_stop()
        path.write_text('{"stop": true}')
        with pytest.raises(d.Stopped, match=path.name):
            supervisor.check_stop()
        path.unlink()


def test_formal_dispatch_requires_latest_current_stage0_cpu_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(d.tournament, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(d, "STOP_FILES", ())
    source = {"id": "reviewed"}
    monkeypatch.setattr(d.tournament, "_cpu_preflight_source_id", lambda: source["id"])

    def cuda_receipt(dataset, arm, mode):
        return dict(dataset=dataset, arm=arm, mode=mode, path="/bounded-cuda",
                    full_process_peak_mib=300, nvml_process_bytes=300 * d.MIB,
                    current_cuda_reserved_bytes=1, peak_cuda_reserved_bytes=1,
                    estimated_50_epoch_seconds=12)

    baseline = d.tournament.Run({"trajectory_id": "original", "source_id": "source"}, (), tmp_path, 1)
    monkeypatch.setattr(d.tournament, "_preflight_record", cuda_receipt)
    monkeypatch.setattr(d.tournament, "audit_row", lambda _: baseline)
    queued = []

    def formal_queue(stage, *_):
        queued.append(stage)
        return [], [], None

    def supervise(_supervisor, pending, *_):
        assert pending == []
        return []

    monkeypatch.setattr(d, "formal_queue", formal_queue)
    monkeypatch.setattr(d.Supervisor, "supervise", supervise)
    report = tmp_path / "stage_0_preflight.json"

    assert d.main(["stage1"]) == 1
    assert len(d.read_json(report)["records"]) == 8
    assert d.read_json(report)["status"] == "BLOCKED_PREFLIGHT"

    def pass_cpu(supervisor, name, args):
        assert name == "cpu-pytest" and args[-2:] == ["common/tests", "scheme_3/tests"]
        log = supervisor.directory / "cpu-pytest.log"
        log.write_text("tests passed\n")
        return log

    monkeypatch.setattr(d.Supervisor, "check", pass_cpu)
    assert d.main(["stage0"]) == 0
    assert d.main(["stage1"]) == 0
    assert queued == [1] and d.read_json(report)["cpu_pytest"]["source_id"] == "reviewed"

    source["id"] = "edited"
    assert d.main(["stage1"]) == 1
    assert d.read_json(report)["status"] == "BLOCKED_PREFLIGHT"
    source["id"] = "reviewed"

    (tmp_path / "dispatch" / "stage0-unclosed").mkdir()
    assert d.main(["stage1"]) == 1
    assert d.read_json(report)["status"] == "BLOCKED_PREFLIGHT"

    def fail_cpu(*_):
        raise RuntimeError("cpu-pytest exited 1")

    monkeypatch.setattr(d.Supervisor, "check", fail_cpu)
    assert d.main(["stage0"]) == 1
    assert d.read_json(report)["status"] == "BLOCKED_PREFLIGHT"
    assert d.main(["stage1"]) == 1
    assert len(d.read_json(report)["records"]) == 8
    assert d.read_json(report)["status"] == "BLOCKED_PREFLIGHT"
    assert d.read_json(report)["cpu_pytest"] is None
    assert queued == [1]


def test_formal_queue_excludes_shared_and_audits_carry_forwards(tmp_path, monkeypatch):
    matrix = d.tournament.load_matrix()
    monkeypatch.setattr(d, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr(d.tournament, "REPORT_ROOT", tmp_path)
    memory = dict(nvml_process_bytes=1, current_cuda_reserved_bytes=1, peak_cuda_reserved_bytes=1)

    def run(row):
        path = d.tournament._row_parent(row) / "attempt1"
        return SimpleNamespace(path=path, identity={"trajectory_id": path.parent.name},
                               artifact_hashes={"run_manifest.json": "bound"},
                               reused_stage1=False, epochs=[{"memory": memory}])

    def audit(row):
        assert not row["import_shared"] and not row["reuse_stage1"]
        if row["stage"] == 1 and row["dataset"] == "movielens":
            return run(row)
        raise ValueError("pending")

    def carry(previous, row):
        assert row["reuse_stage1"] and row["dataset"] == "movielens"
        previous.reused_stage1 = True
        return previous

    replays = []

    def replay(stage, actual_matrix, _routing):
        assert actual_matrix == matrix
        replays.append(stage)
        return frozen, [], []

    monkeypatch.setattr(d.tournament, "replay", replay)
    monkeypatch.setattr(d.tournament, "audit_row", audit)
    monkeypatch.setattr(d.tournament, "_carry", carry)
    footprints = {job.kind: 300 for job in d.stage0_jobs()}
    queue, existing, stage1 = d.formal_queue(1, matrix, footprints, None)
    assert len(queue) == len(existing) == 10
    assert stage1 is None
    assert {job.row["seed"] for job in queue} == set(d.SEEDS)
    assert all(not record["reused_stage1"] for record in existing)
    with pytest.raises(ValueError, match="ADVANCE"):
        d.formal_queue(2, matrix, footprints, None)

    receipt_path = tmp_path / "stage_1_screening_summary.json"
    receipt = dict(stage=1, scheme="scheme_3", status="ADVANCE", execution_status="COMPLETE", runs=[])
    for row in matrix["stage1"]:
        if row["dataset"] == "movielens" and not row["import_shared"]:
            result = run(row)
            receipt["runs"].append(dict(path=str(result.path), trajectory_id=result.identity["trajectory_id"],
                                        artifact_hashes=result.artifact_hashes))
    receipt_path.write_text(json.dumps(receipt))
    frozen = json.loads(receipt_path.read_text())
    queue, existing, stage1 = d.formal_queue(2, matrix, footprints, None)
    assert len(queue) == 20 and len(existing) == 10
    assert stage1 == receipt
    assert all(record["reused_stage1"] for record in existing)
    assert {job.kind for job in queue} == {
        ("kuairand", d.PRIMARY), ("kuairand", d.CONTROL), ("kuairand", d.NO_BRIDGE), ("movielens", d.NO_BRIDGE),
    }
    receipt["runs"][0]["artifact_hashes"] = {}
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Carry-forward differs"):
        d.formal_queue(2, matrix, footprints, None)
    assert replays == [1, 1]
    frozen["status"] = "STOPPED"
    with pytest.raises(RuntimeError, match="complete current Stage 1 replay"):
        d.formal_queue(2, matrix, footprints, None)


def test_stage2_dispatch_records_measured_pending_queue_before_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(d, "STOP_FILES", ())
    records = [dict(dataset=job.row["dataset"], arm=job.row["arm"], mode=job.mode)
               for job in d.stage0_jobs()]
    evidence = {"records": records, "queue_estimate": {"stage2_new_gpu_seconds": 999}}
    monkeypatch.setattr(d, "audited_preflight", lambda: evidence)
    monkeypatch.setattr(d, "full_peak_mib", lambda _: 300)

    def target(dataset, protocol):
        assert protocol == d.OFFICIAL
        fit_rows, eval_rows = (200, 30) if dataset == "kuairand" else (100, 10)
        return SimpleNamespace(fit=SimpleNamespace(indices=range(fit_rows)),
                               evaluation=SimpleNamespace(indices=range(eval_rows)))

    monkeypatch.setattr(d.tournament, "_bundle", target)
    matrix = d.tournament.load_matrix()
    roster = [
        ("kuairand", d.PRIMARY, 2022), ("kuairand", d.CONTROL, 2023),
        ("kuairand", d.NO_BRIDGE, 2023), ("movielens", d.NO_BRIDGE, 2022),
    ]
    pending = [d.Job(row) for row in matrix["stage2"] if (row["dataset"], row["arm"], row["seed"]) in roster]
    stage1_panels = {}
    for (dataset, arm, seed), seconds in zip(
        [roster[0], roster[1], ("kuairand", d.PRIMARY, 2023), ("movielens", d.PRIMARY, 2022)],
        (10, 30, 20, 40), strict=True,
    ):
        identity = dict.fromkeys((*d.tournament._PAIR_KEYS, "source_id", "config_id", "initial_state_hash"))
        identity.update(dataset=dataset, arm=arm, seed=seed, stage=1, trajectory_id=f"{dataset}-{arm}-{seed}",
                        fit_rows=100, eval_rows=10)
        timing = dict(train_seconds=seconds, eval_seconds=2, metric_seconds=3, wall_seconds=seconds + 9)
        epochs = tuple(dict(epoch=epoch, timing=timing, online={}, ema={}) for epoch in range(1, 51))
        stage1_panels.setdefault((dataset, arm), {})[seed] = d.tournament.Run(identity, epochs, tmp_path, 1)
    stage1_receipt = {"runs": d.tournament._summarize_runs(stage1_panels)}
    monkeypatch.setattr(d, "formal_queue", lambda *_: (pending, [], stage1_receipt))

    def supervise(supervisor, jobs, *_):
        assert jobs == pending
        event = json.loads((supervisor.directory / "events.jsonl").read_text().splitlines()[-1])
        estimate = event["queue_estimate"]
        assert estimate["source_stage"] == 1
        assert [run["gpu_seconds"] for run in estimate["runs"]] == [1950, 3950, 2950, 2450]
        assert estimate["runs"][2]["source_trajectory_id"] == f"kuairand-{d.PRIMARY}-2023"
        assert estimate["stage2_new_gpu_seconds"] == 11300
        assert estimate["balanced_two_gpu_wall_seconds"] == 5650
        return []

    monkeypatch.setattr(d.Supervisor, "supervise", supervise)
    assert d.main(["stage2"]) == 0
    receipt, = (tmp_path / "dispatch").glob("stage2-*/dispatch.json")
    assert d.read_json(receipt)["queue_estimate"]["stage2_new_gpu_seconds"] == 11300


def test_supervisor_fills_the_eligible_card_from_live_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr(d, "EXAMPLES", tmp_path / "examples")
    monkeypatch.setattr(d, "STOP_FILES", ())
    d.EXAMPLES.mkdir()
    rows = d.tournament.load_matrix()["stage1"][:3]
    jobs = [d.Job(row) for row in rows]
    supervisor = d.Supervisor(tmp_path, -1)
    launches = []

    class Process:
        def __init__(self, pid):
            self.pid = pid
            self.code = None

        def poll(self):
            return 0 if len(launches) == len(rows) else self.code

        def terminate(self):
            self.code = -15

        def wait(self):
            return self.poll()

    def start(command, cwd, log, gpu):
        assert cwd == d.EXAMPLES and gpu == "GPU-ready"
        log.write_bytes(d.FIRST_UPDATE + b"\n")
        path = d.Path(command[command.index("--output") + 1])
        path.mkdir()
        (path / "run_manifest.json").write_text("{}")
        process = Process(len(launches) + 10)
        launches.append((path, process))
        return process

    def sample():
        idle = dict(used_mib=0, total_mib=24000, free_mib=24000, power_w=50, limit_w=300, pids={})
        pids = {process.pid: 1000 for _, process in launches}
        return {"GPU-busy": dict(idle, power_w=255, pids={999: 500}),
                "GPU-ready": dict(idle, pids=pids)}, host_ram(30)

    def audit(row):
        return SimpleNamespace(path=d.tournament._row_parent(row) / "attempt1")

    monkeypatch.setattr(supervisor, "start", start)
    monkeypatch.setattr(d, "sample", sample)
    monkeypatch.setattr(d.tournament, "audit_row", audit)
    monkeypatch.setattr(d.time, "sleep", lambda _: pytest.fail("Expected admission on the eligible card"))
    receipts = supervisor.supervise(jobs, {jobs[0].kind: 1000}, None)
    assert [entry["gpu_uuid"] for entry in receipts] == ["GPU-ready"] * 3
    assert [entry["peak_mib"] for entry in receipts] == [1000] * 3


@pytest.mark.parametrize("abort", [False, True])
def test_supervisor_resamples_ram_pressure_and_keeps_abort_limit(tmp_path, monkeypatch, abort):
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr("common.config.SUITE_ROOT", tmp_path)
    monkeypatch.setattr(d, "EXAMPLES", tmp_path / "examples")
    monkeypatch.setattr(d, "STOP_FILES", ())
    d.EXAMPLES.mkdir()
    jobs = [d.Job(row) for row in d.tournament.load_matrix()["stage1"][:2]]
    old_log = jobs[0].paths()[2]
    old_log.parent.mkdir(parents=True)
    old_log.write_text("Interrupted by the host RAM limit")
    reason = "Retry after the host RAM pause"
    supervisor = d.Supervisor(tmp_path, -1)
    paths = {job.row["seed"]: job.paths()[1] for job in jobs}
    launches, waits, terminated = [], [], []
    samples = iter([6, 30, 6 if abort else 19, 30, 30])
    card = dict(used_mib=0, total_mib=24000, free_mib=24000, power_w=50, limit_w=300, pids={})

    def sample():
        return {"GPU-a": card, "GPU-b": card}, host_ram(next(samples, 30))

    def start(command, cwd, log, gpu):
        job = jobs[len(launches)]
        _, path, expected_log = job.paths()
        assert cwd == d.EXAMPLES and log == expected_log
        assert path == paths[job.row["seed"]]
        assert command == job.command(path, reason if job == jobs[0] else None)
        assert parse_config(command[3:])["batch_size"] == 1024
        launches.append((gpu, path.name))
        pid = len(launches)
        return SimpleNamespace(pid=pid, poll=lambda: 0 if len(launches) == len(paths) else None,
                               terminate=lambda: terminated.append(pid), wait=lambda: -15)

    monkeypatch.setattr(d, "sample", sample)
    monkeypatch.setattr(d.time, "sleep", waits.append)
    monkeypatch.setattr(supervisor, "start", start)
    monkeypatch.setattr(d.tournament, "audit_row", lambda row: SimpleNamespace(path=paths[row["seed"]]))
    footprints = {job.kind: 1000 for job in jobs}
    if abort:
        with pytest.raises(RuntimeError, match="Active workers reached the host RAM limit"):
            supervisor.supervise(jobs.copy(), footprints, reason)
        assert waits == [5] and launches == [("GPU-a", "attempt2")] and terminated == [1]
    else:
        receipts = supervisor.supervise(jobs.copy(), footprints, reason)
        assert waits == [5] and launches == [("GPU-a", "attempt2"), ("GPU-b", "attempt1")]
        assert len(receipts) == 2 and terminated == []


def test_documented_cuda_oom_requires_diagnosis_before_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    job = d.Job(d.tournament.load_matrix()["stage1"][0])
    log = job.paths()[2]
    log.parent.mkdir(parents=True)
    log.write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.5 GiB. "
                   "Including non-PyTorch memory, this process has 7 GiB memory in use.")
    assert d.oom_demand_mib(log) == 8704
    supervisor = d.Supervisor(tmp_path, -1)
    monkeypatch.setattr(d, "STOP_FILES", ())
    monkeypatch.setattr(d, "sample", lambda: ({"GPU": dict(pids={})}, host_ram(30)))
    with pytest.raises(RuntimeError, match="Review the CUDA OOM"):
        supervisor.supervise([job], {job.kind: 1000}, None)
    with pytest.raises(RuntimeError, match="above the 8192 MiB budget"):
        supervisor.supervise([job], {job.kind: 1000}, "Checked the fixed-batch capacity")
