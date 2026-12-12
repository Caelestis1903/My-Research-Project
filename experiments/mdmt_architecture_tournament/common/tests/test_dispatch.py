from copy import deepcopy
import json
from pathlib import Path

import pytest

from common import dispatch as d, tournament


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
    monkeypatch.setattr(d, "SUITE_ROOT", tmp_path)
    monkeypatch.setattr(d, "source_id", lambda: "fixture")
    monkeypatch.setattr(tournament, "_current_sources", lambda _: {"worker.py": "current"})
    cards = {"GPU-1": {"name": "RTX 3090", "total_mib": 24000, "pids": {}}}
    failed = next(job for job in d.jobs_for_stage(0) if job.mode == "bench")
    _, _, failed_log = failed.paths()
    failed_log.parent.mkdir(parents=True)
    failed_log.write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512 MiB.\n")
    prior = tmp_path / "stage0-failed"
    prior.mkdir()
    d.write_json(prior / "preflight-inputs.json", {"source_id": "fixture", "gpu_uuids": ["GPU-1"]})
    (prior / "events.jsonl").write_text(json.dumps({
        "event": "failed", "log": str(failed_log), "full_peak_mib": 3500,
    }) + "\n")

    class Checks:
        directory = session

        def check(self, name, _arguments, *, gpu=None, **_kwargs):
            log = self.directory / name
            header = json.dumps({"gpu_uuid": gpu}) + "\n"
            if name.startswith("cuda-probe"):
                log.write_text(header + '{"name":"RTX 3090","usable_mib":23000}\n')
            else:
                log.write_text(header + "1 passed\n")
            return {"path": str(log), "exit_code": 0}

        def check_stop(self):
            pass

        def event(self, event, **fields):
            assert event == "physical_fit_required"
            assert fields["measured_oom_demand_mib"][0]["demand_mib"] == 4012

        def supervise(self, pending, footprints, usable, reason, demands):
            assert len(pending) == 12
            assert demands == {failed: 4012}
            assert usable == {"GPU-1": 23000}
            assert reason == "reviewed fixed-batch retry"
            entries = []
            for job in pending:
                number, path, log = job.paths()
                assert number == (2 if job == failed else 1)
                path.mkdir(parents=True)
                log.write_text('{"gpu_uuid":"GPU-1"}\n')
                smoke = job.mode == "smoke"
                steps = 1 if smoke else 200
                rows = steps * d.BATCH_SIZE
                validation_rows = 2 * (d.BATCH_SIZE if smoke else d.ROWS[job.dataset, job.split_protocol][1])
                identity = {**job.row(), "device": "cuda:0", "test_access_count": 0}
                d.write_json(path / "run_manifest.json", {
                    **identity, "batch_size": d.BATCH_SIZE, "output": str(path), "smoke": smoke,
                    "preflight_steps": None if smoke else steps, "source_hashes": {"worker.py": "current"},
                })
                record = {
                    **{key: value for key, value in identity.items() if key not in ("stage", "reuse_stage1")},
                    "mode": "smoke" if smoke else "benchmark", "steps": steps,
                    "rows": rows, "validation_rows": validation_rows, "setup_seconds": 1, "warmup_seconds": .5,
                    "train_rows_per_second": 1000, "validation_rows_per_second": 2000,
                    "train_seconds": rows / 1000, "validation_seconds": validation_rows / 2000,
                    "metric_seconds": 2, "logging_seconds": 1, "wall_seconds": 300,
                    "peak_cuda_allocated_bytes": d.MIB * 1500, "peak_cuda_reserved_bytes": d.MIB * 1850,
                    "current_cuda_reserved_bytes": d.MIB * 1800, "nvml_process_bytes": d.MIB * 2000,
                }
                d.write_json(path / "preflight.json", record)
                entries.append({**record, "job": job.row(), "worker_mode": job.mode, "output": str(path),
                                "log": str(log), "gpu_uuid": "GPU-1", "sampled_peak_mib": 2000,
                                "full_peak_mib": 2050})
            return entries

    with pytest.raises(RuntimeError, match="--attempt-reason"):
        d.preflight(Checks(), "fixture", cards, .25)
    d.preflight(Checks(), "fixture", cards, .25, "reviewed fixed-batch retry")
    result = d.read_json(receipt)
    assert result["status"] == "PASS"
    assert len(result["bounded_workers"]) == 12
    kuairand = 1 + 50 * (1905825 / 1000 + 2 * 100307 / 2000 + 3)
    movielens = 1 + 50 * (800167 / 1000 + 2 * 100021 / 2000 + 3)
    assert result["stage1_eta"]["serial_gpu_seconds"] == pytest.approx(20 * (kuairand + movielens))
    assert (session / receipt.name).is_file()
    d.checked_preflight(result, "fixture", cards)

    for mode in ("bench", "smoke"):
        missing = deepcopy(result)
        workers = missing["bounded_workers"]
        workers.pop(next(i for i, entry in enumerate(workers) if entry["worker_mode"] == mode))
        with pytest.raises(ValueError, match="lacks required benchmarks or CUDA smokes"):
            d.checked_preflight(missing, "fixture", cards)

    invalid_summary = deepcopy(result)
    invalid_summary["stage1_eta"]["serial_gpu_seconds"] *= 2
    with pytest.raises(ValueError, match="footprint or timing summary differs"):
        d.checked_preflight(invalid_summary, "fixture", cards)
    invalid_summary = deepcopy(result)
    invalid_summary["footprints_mib"][failed.dataset][failed.arm] = 2000
    with pytest.raises(ValueError, match="footprint or timing summary differs"):
        d.checked_preflight(invalid_summary, "fixture", cards)

    with pytest.raises(ValueError, match="source or device identity differs"):
        d.checked_preflight(result, "different source", cards)
    with pytest.raises(ValueError, match="source or device identity differs"):
        d.checked_preflight(result, "fixture", {"GPU-2": cards["GPU-1"]})

    raw = Path(result["bounded_workers"][0]["output"]) / "preflight.json"
    original = d.read_json(raw)
    for change in ({"steps": 2}, {"validation_rows": 1024}, {"train_rows_per_second": 0},
                   {"wall_seconds": -1}, {"nvml_process_bytes": 0}):
        d.write_json(raw, {**original, **change})
        with pytest.raises(ValueError, match="Invalid bounded Stage 0 record"):
            d.checked_preflight(result, "fixture", cards)
    d.write_json(raw, original)


def test_bounded_retry_uses_physical_fit_on_the_chosen_card(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "SUITE_ROOT", tmp_path)
    job = d.jobs_for_stage(0)[0]
    _, _, log = job.paths()
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"cwd": str(job.examples), "command": ["--attempt-reason", "CUDA out of memory"]}) + "\n")
    assert d.previous_oom(job) == 0
    log.write_text("RuntimeError: CUDA out of memory.\n")
    with pytest.raises(RuntimeError, match="lacks measured process demand"):
        d.previous_oom(job)
    log.write_text("CUDA out of memory. Tried to allocate 1 GiB. This process has 3 GiB in use.\n")
    demand = d.previous_oom(job)
    assert demand == 4096
    cards = {
        "GPU-1": {"used_mib": 20000, "total_mib": 24000, "free_mib": 4000, "power_w": 100, "limit_w": 300},
        "GPU-2": {"used_mib": 17000, "total_mib": 24000, "free_mib": 7000, "power_w": 100, "limit_w": 300},
    }
    monkeypatch.setattr(d, "sample", lambda: (cards, .20))
    job.examples.mkdir(parents=True)
    sup = d.Supervisor(tmp_path, -1)

    def start(command, cwd, worker_log, uuid):
        assert uuid == "GPU-2"
        assert command[-2:] == ["--attempt-reason", "reviewed fixed-batch retry"]
        assert command[command.index("--batch-size") + 1] == "1024"
        assert worker_log.name == "attempt2.stage0_smoke.execution.log"
        raise d.Stopped("launch witnessed")

    monkeypatch.setattr(sup, "start_process", start)
    with pytest.raises(d.Stopped, match="launch witnessed"):
        sup.supervise([job], {}, dict.fromkeys(cards, 23000), "reviewed fixed-batch retry", {job: demand})
