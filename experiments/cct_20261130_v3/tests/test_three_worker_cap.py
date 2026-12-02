import pytest

from experiments.cct_20261130_v3 import cli, supervisor
from experiments.cct_20261130_v3.scheduling import __main__ as scheduling


GPU = dict(uuid="A", used=80, total=100, watts=84, limit=100)
MEASUREMENT = dict(host=dict(used_fraction=.89), processes=[])


@pytest.fixture
def admission(monkeypatch):
    reviewed_admission = supervisor.admission
    argv = ["run", "--supervised", "--roster", "frozen.json"]

    def capture(received):
        assert received is argv
        return supervisor.admission

    monkeypatch.setattr(cli, "main", capture)
    capped = scheduling.main(argv)
    assert supervisor.admission is reviewed_admission
    return capped


def worker(pid, uuid="A", **overrides):
    return {"pid": pid, "uuid": uuid, "allocated": True, **overrides}


def test_cap_counts_study_workers_by_physical_uuid(admission):
    measurement = dict(MEASUREMENT, processes=[dict(pid=100, uuid="A", bytes=9 * 2**30)])
    active = [worker(1), worker(2), worker(3, "B"), worker(4, "B")]
    action, tracked = admission(GPU, measurement, active)
    assert action == "launch"
    assert [row["pid"] for row in tracked["other_pids"]] == [100]
    active.append(worker(5))
    assert admission(GPU, measurement, active) == (None, tracked)
    assert admission(dict(GPU, uuid="B"), measurement, active)[0] == "launch"
    active.remove(worker(5))
    assert admission(GPU, measurement, active)[0] == "launch"


@pytest.mark.parametrize("overrides", [{"allocated": False}, {"measuring": True}])
def test_startup_and_measurement_gate_below_cap(admission, overrides):
    assert admission(GPU, MEASUREMENT, [worker(1, **overrides), worker(2)])[0] is None


def test_pending_startup_is_also_counted(monkeypatch):
    active = [worker(1), worker(2), worker(3, allocated=False)]
    monkeypatch.setattr(supervisor, "admission", lambda *args, **kwargs: ("launch", {}))
    monkeypatch.setattr(cli, "main", lambda _: supervisor.admission(GPU, MEASUREMENT, active))
    assert scheduling.main() == (None, {})


def test_cap_preserves_existing_telemetry_gates(admission):
    active = [worker(1), worker(2)]
    assert admission(dict(GPU, used=85), MEASUREMENT, active)[0] is None
    assert admission(dict(GPU, watts=85), MEASUREMENT, active)[0] is None
    assert admission(GPU, dict(MEASUREMENT, host=dict(used_fraction=.90)), active)[0] is None
    measurement = dict(MEASUREMENT, processes=[dict(pid=1, uuid="A", bytes=8 * 2**30)])
    assert admission(GPU, measurement, active)[0] is None


def test_cap_preserves_post_oom_admission(admission):
    active = [worker(1), worker(2)]
    workload = dict(complete=True, cuda_usable=100, peak_process=21)
    capacity = dict(oom=True, workloads={"fit": workload})
    assert admission(GPU, MEASUREMENT, active, capacity=capacity, workload="fit")[0] is None
    workload["peak_process"] = 20
    assert admission(GPU, MEASUREMENT, active, capacity=capacity, workload="fit")[0] == "launch"
    assert admission(GPU, MEASUREMENT, [], capacity=capacity, workload="unknown")[0] == "measure_isolated"
