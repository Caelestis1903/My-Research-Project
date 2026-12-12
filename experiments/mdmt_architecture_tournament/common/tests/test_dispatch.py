import json
from types import SimpleNamespace

import pytest

from common import dispatch as d
from common.config import parse_config


def test_stage_zero_paths_and_explicit_worker_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr("common.config.SUITE_ROOT", tmp_path)
    jobs = d.stage0_jobs()
    assert len(jobs) == 8
    assert {job.row["seed"] for job in jobs} == {2022}
    assert {job.kind for job in jobs if job.mode == "smoke"} == {
        (dataset, arm) for dataset in d.DATA_HASHES for arm in (d.PRIMARY, d.CONTROL, d.NO_ROUTER)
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
        assert cfg["member_count"] == 3 and cfg["joint_period"] == 4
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
    assert d.admission(card, .89, 1900, 6000, 2192) == "admit"
    assert d.admission(card, .89, 1900, 6000, 2193) == "session_gpu_memory"
    assert d.admission(card, .89, 1900, 6000, 100, starting=True) == "startup_or_calibration"
    assert d.admission(card, .89, 1900, 6000, 0, active=True) == "startup_or_calibration"
    assert d.admission(card, .90, 0, 0, 100) == "host_ram"
    for busy in (dict(card, used_mib=20400), dict(card, power_w=255)):
        assert d.admission(busy, .89, 0, 0, 100) == "current_gpu_memory_or_power"
    assert d.admission(card, .89, 0, 0, 3602) == "physical_gpu_memory"
    memory = dict(nvml_process_bytes=d.MIB * 2000, current_cuda_reserved_bytes=d.MIB * 1800,
                  peak_cuda_reserved_bytes=d.MIB * 1850 + 1)
    assert d.full_peak_mib(memory) == 2051


def test_stop_controls_in_both_workspaces(tmp_path, monkeypatch):
    paths = (tmp_path / "original.json", tmp_path / "scheme2.json")
    monkeypatch.setattr(d, "STOP_FILES", paths)
    supervisor = d.Supervisor(tmp_path, -1)
    for path in paths:
        path.write_text('{"stop": false}')
        supervisor.check_stop()
        path.write_text('{"stop": true}')
        with pytest.raises(d.Stopped, match=path.name):
            supervisor.check_stop()
        path.unlink()


def test_formal_queue_excludes_shared_and_audits_carry_forwards(tmp_path, monkeypatch):
    matrix = d.tournament.load_matrix()
    monkeypatch.setattr(d, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(d.tournament, "SUITE_ROOT", tmp_path)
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

    def replay(args):
        replays.append(args)
        return 0

    monkeypatch.setattr(d.tournament, "main", replay)
    monkeypatch.setattr(d.tournament, "audit_row", audit)
    monkeypatch.setattr(d.tournament, "_carry", carry)
    footprints = {job.kind: 300 for job in d.stage0_jobs()}
    queue, existing = d.formal_queue(1, matrix, footprints, None)
    assert len(queue) == len(existing) == 10
    assert {job.row["seed"] for job in queue} == set(d.SEEDS)
    assert all(not record["reused_stage1"] for record in existing)
    with pytest.raises(RuntimeError, match="ADVANCE"):
        d.formal_queue(2, matrix, footprints, None)

    receipt_path = tmp_path / "stage_1_screening_summary.json"
    receipt = dict(stage=1, scheme="scheme_2", status="ADVANCE", execution_status="COMPLETE", runs=[])
    for row in matrix["stage1"]:
        if row["dataset"] == "movielens" and not row["import_shared"]:
            result = run(row)
            receipt["runs"].append(dict(path=str(result.path), trajectory_id=result.identity["trajectory_id"],
                                        artifact_hashes=result.artifact_hashes))
    receipt_path.write_text(json.dumps(receipt))
    queue, existing = d.formal_queue(2, matrix, footprints, None)
    assert len(queue) == 20 and len(existing) == 10
    assert all(record["reused_stage1"] for record in existing)
    assert {job.kind for job in queue} == {
        ("kuairand", d.PRIMARY), ("kuairand", d.CONTROL), ("kuairand", d.NO_ROUTER), ("movielens", d.NO_ROUTER),
    }
    receipt["runs"][0]["artifact_hashes"] = {}
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Carry-forward differs"):
        d.formal_queue(2, matrix, footprints, None)
    assert replays == [["--stage", "1"]] * 3
    monkeypatch.setattr(d.tournament, "main", lambda _args: 1)
    with pytest.raises(RuntimeError, match="complete current Stage 1 replay"):
        d.formal_queue(2, matrix, footprints, None)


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

    def start(command, cwd, _log, gpu):
        assert cwd == d.EXAMPLES and gpu == "GPU-ready"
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
                "GPU-ready": dict(idle, pids=pids)}, .5

    def audit(row):
        return SimpleNamespace(path=d.tournament._row_parent(row) / "attempt1")

    monkeypatch.setattr(supervisor, "start", start)
    monkeypatch.setattr(d, "sample", sample)
    monkeypatch.setattr(d.tournament, "audit_row", audit)
    monkeypatch.setattr(d.time, "sleep", lambda _: pytest.fail("Expected admission on the eligible card"))
    receipts = supervisor.supervise(jobs, {jobs[0].kind: 1000}, None)
    assert [entry["gpu_uuid"] for entry in receipts] == ["GPU-ready"] * 3
    assert [entry["peak_mib"] for entry in receipts] == [1000] * 3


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
    monkeypatch.setattr(d, "sample", lambda: ({"GPU": dict(pids={})}, .5))
    with pytest.raises(RuntimeError, match="Review the CUDA OOM"):
        supervisor.supervise([job], {job.kind: 1000}, None)
    with pytest.raises(RuntimeError, match="above the 8192 MiB budget"):
        supervisor.supervise([job], {job.kind: 1000}, "Checked the fixed-batch capacity")
