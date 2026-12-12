import pytest

from common import dispatch as d


def test_live_gpu_limits_and_isolated_session_budget():
    card = {"used_mib": 20399, "total_mib": 24000, "free_mib": 3601,
            "power_w": 254.9, "limit_w": 300, "pids": {99999: 16000}}
    # Other PID residency counts in the card's current telemetry only.
    assert d.admission(card, .89, 1900, 6000, 2192, False, True, 0) == "admit"
    assert d.admission(card, .89, 1900, 6000, 2193, False, True, 0) == "session_gpu_memory"
    assert d.admission(card, .89, 1900, 6000, 2000, True, True, 0) == "startup_or_isolated_calibration"
    assert d.admission(card, .89, 1900, 6000, 0, False, True, 0) == "startup_or_isolated_calibration"
    assert d.admission(card, .90, 0, 0, 1000, False, False, 0) == "host_ram"
    for over_limit in (dict(card, used_mib=20400), dict(card, power_w=255)):
        assert d.admission(over_limit, .89, 0, 0, 1000, False, False, 0) == "current_gpu_memory_or_power"
    assert d.admission(card, .89, 0, 0, 2000, False, False, 22398) == "cuda_usable_memory_after_oom"
    assert d.admission(card, .89, 0, 0, 2000, False, False, 22399) == "admit"


def test_matrix_and_attempt_paths(tmp_path, monkeypatch):
    stage0, stage1, stage2 = (d.jobs_for_stage(stage) for stage in range(3))
    assert [len(panel) for panel in (stage0, stage1, stage2)] == [12, 40, 30]
    assert sum(j.reuse_stage1 for j in stage2) == 10
    assert {j.seed for j in stage1} == {2022, 2023, 2024, 2025, 2026}
    monkeypatch.setattr(d, "SUITE_ROOT", tmp_path)

    smoke, formal = stage0[0], stage1[0]
    assert smoke.kind == formal.kind
    _, path, _ = smoke.paths()
    path.mkdir(parents=True)
    assert path.name == "stage0_smoke"
    assert smoke.paths()[0] == 2
    number, path, log = formal.paths()
    assert number == 1
    assert path.name == "attempt1"
    assert log.name == "attempt1.formal.execution.log"
    (path / "run_manifest.json").touch()
    (formal.seed_path / "attempt4.formal.execution.log").touch()
    number, retry, _ = formal.paths()
    assert number == 5
    command = formal.command(retry, "interrupted")
    assert command[command.index("--batch-size") + 1] == "1024"
    assert command[command.index("--device") + 1] == "cuda:0"
    assert command[-2:] == ["--attempt-reason", "interrupted"]


def test_stop_controls_are_checked_in_both_workspaces(tmp_path, monkeypatch):
    controls = tuple(tmp_path / name for name in ("original.json", "scheme.json"))
    monkeypatch.setattr(d, "STOP_FILES", controls)
    supervisor = d.Supervisor(tmp_path, -1)
    for control in controls:
        d.write_json(control, {"stop": False})
        supervisor.check_stop()
        d.write_json(control, {"stop": True})
        with pytest.raises(d.Stopped, match=control.name):
            supervisor.check_stop()
        control.unlink()


def test_full_process_memory_reconstructs_allocator_peak():
    memory = {"nvml_process_bytes": d.MIB * 2000, "current_cuda_reserved_bytes": d.MIB * 1800,
              "peak_cuda_reserved_bytes": d.MIB * 1850 + 1}
    assert d.full_peak_mib(memory, 2010) == 2051
    assert d.full_peak_mib(memory, 2100) == 2100


def test_stage_zero_receipt_uses_both_benchmarks_and_all_calibrations(tmp_path, monkeypatch):
    receipt = tmp_path / "stage_0_preflight.json"
    session = tmp_path / "stage0-check"
    session.mkdir()
    monkeypatch.setattr(d, "PREFLIGHT", receipt)
    monkeypatch.setattr(d, "source_id", lambda: "fixture")

    class Checks:
        directory = session

        def check(self, name, _arguments, **_kwargs):
            log = self.directory / name
            if name.startswith("cuda-probe"):
                log.write_text('{"name":"RTX 3090","usable_mib":23000}\n')
            else:
                log.write_text("1 passed\n")
            return {"path": str(log)}

        def check_stop(self):
            pass

        def supervise(self, pending, footprints, usable, reason):
            assert len(pending) == 12
            entries = []
            for job in pending:
                footprints[job.kind] = 2000
                entries.append({"job": job.row(), "worker_mode": job.mode, "setup_seconds": 1,
                                "train_rows_per_second": 1000, "validation_rows_per_second": 2000,
                                "metric_seconds": 2, "logging_seconds": 1})
            return entries

    d.preflight(Checks(), "fixture", {"GPU-1": {"name": "RTX 3090", "total_mib": 24000, "pids": {}}}, .25)
    result = d.read_json(receipt)
    assert result["status"] == "PASS"
    assert len(result["bounded_workers"]) == 12
    kuairand = 1 + 50 * (1905825 / 1000 + 2 * 100307 / 2000 + 3)
    movielens = 1 + 50 * (800167 / 1000 + 2 * 100021 / 2000 + 3)
    assert result["stage1_eta"]["serial_gpu_seconds"] == pytest.approx(20 * (kuairand + movielens))
    assert (session / receipt.name).is_file()
