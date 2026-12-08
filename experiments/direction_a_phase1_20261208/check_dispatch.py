"""CPU checks for stage release, resource accounting and resumable attempts."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import dispatch as d


def check_release(own_mib, ram, reason):
    arm = d.ARMS[0]
    jobs = []
    releases = []

    def launch(arm, seed, uuid, needs_probe, lock):
        proc = Mock(pid=len(jobs) + 1)
        proc.poll.return_value = None
        job = d.Worker(arm, seed, Path("attempt1"), uuid, proc, needs_probe)
        jobs.append(job)
        return job

    def telemetry(pids, ram):
        used = 9000 + sum(pids.values())
        card = dict(index=0, used_mib=used, free_mib=24000-used, total_mib=24000,
                    power_w=150., limit_w=300., pids={**pids, 99: 9000})
        return {"card0": card}, ram

    with tempfile.TemporaryDirectory() as directory:
        stop = Path(directory) / "STOP"

        def event(kind, **row):
            if kind == "release":
                releases.append((row["pid"], row["reason"]))
                stop.touch()

        samples = [telemetry({}, .5), telemetry({1: 4000}, .5),
                   telemetry({1: 4000, 2: 4192}, .5), telemetry({1: 4000, 2: own_mib-4000}, ram)]
        tasks = [(arm, 2022), (arm, 2023)]
        with patch.multiple(d, verified_queue=Mock(return_value=tasks), pending_tasks=list, launch=launch,
                            sample=Mock(side_effect=samples), event=event, successful=Mock(return_value=False),
                            recover_estimates=lambda: ({arm: 4000}, {arm}, {arm: 500}, {}),
                            rss_sample=lambda pid: (500, 500), STOP_MARKERS=[stop]), \
                patch.object(d.signal, "signal"), patch.object(d.time, "sleep"):
            assert d.supervise("1a", None) == 1
            assert d.sample.call_count == len(samples)
    assert releases == [(2, reason)]
    jobs[0].proc.kill.assert_not_called()
    jobs[1].proc.kill.assert_called_once_with()


def main():
    a, b = d.ARMS[:2]
    queue = d.roster("1a")
    assert len(set(queue)) == 15 and {seed for _, seed in queue} == {2022, 2023, 2024}
    ruling = dict(stage="1a", matching_complete=True, eligible_arms=[a], add_seeds=[2025, 2026])
    assert d.roster("1b", ruling) == [(a, 2025), (a, 2026)]
    assert not d.roster("1b", dict(ruling, eligible_arms=[]))
    for wrong in (dict(matching_complete=False), dict(eligible_arms=[a, a]), dict(add_seeds=[2024, 2025]),
                  dict(eligible_arms=["D6"]), dict(stage="1b")):
        try:
            d.roster("1b", dict(ruling, **wrong))
        except ValueError:
            continue
        raise AssertionError(wrong)

    worker = d.Worker(a, 2022, Path("attempt1"), "card0", SimpleNamespace(pid=1), False,
                      gpu_mib=600, gpu_peak=900, rss_mib=430, rss_peak=500)
    remote = d.Worker(b, 2022, Path("attempt1"), "card1", SimpleNamespace(pid=2), False,
                      gpu_mib=300, gpu_peak=500, rss_mib=250, rss_peak=400)
    card = dict(used_mib=9600, free_mib=14400, total_mib=24000, power_w=150., limit_w=300.)
    rss = {a: 500, b: 400}
    peaks = {a: 900, b: 1000}

    def gate(*, target="card0", fields=None, used=6000, group=(worker, remote), retries=None, key=(b, 2023)):
        return d.admission(target, dict(card, **(fields or {})), used, 10000, group, peaks, set(peaks),
                           rss, key, retries or {})

    ok = gate()
    assert ok["reason"] == "admit" and ok["session_gpu_mib"] == 600 and ok["gpu_growth_mib"] == 300
    assert ok["projected_ram_mib"] == 6620
    assert gate(fields={"free_mib": 1299})["reason"] == "physical_fit"
    assert gate(fields={"free_mib": 1300})["reason"] == "admit"
    assert gate(fields={"used_mib": 5100, "total_mib": 6000})["reason"] == "current_card_memory_or_power"
    assert gate(fields={"power_w": 255})["reason"] == "current_card_memory_or_power"
    assert gate(used=8380)["reason"] == "host_ram" and gate(used=8379)["reason"] == "admit"
    assert gate(used=9000)["reason"] == "host_ram"
    worker.needs_probe = True
    assert gate()["reason"].startswith("pending")
    assert gate(target="card1", fields={"used_mib": 6000})["reason"] == "admit"
    worker.needs_probe = False
    assert gate(retries={(b, 2023): 1000})["reason"] == "isolated_oom_retry"
    assert d.oom_demand("CUDA out of memory. Tried to allocate 256 MiB. This process has 1.5 GiB",
                        worker, 976) == 1792
    worker.gpu_mib, worker.gpu_peak = 6892, 7192
    assert gate()["reason"] == "admit"  # 6,892 own + 300 own growth + 1,000 candidate
    assert gate(retries={(b, 2024): 1001})["reason"] == "session_gpu_budget"
    check_release(8193, .5, "session_gpu_over_budget")
    check_release(8192, .9, "host_ram_over_budget")

    assert d.gpu_demand(a, {a: 200}, set(), {}) == 976
    assert d.gpu_demand(a, {a: 200}, {a}, {}) == 200
    assert d.gpu_demand(a, {a: 1200}, set(), {}) == 1200

    with tempfile.TemporaryDirectory() as directory, patch.object(d, "RUNS", Path(directory)):
        p = d.RUNS / a / "s2022" / "attempt1"
        p.mkdir(parents=True)
        assert d.pending_tasks([(a, 2022)]) == [(a, 2022)]
        csv = b"checked fixture"
        success = dict(complete=True, arm=a, seed=2022, epochs=50, row_count=100, test_access_count=0,
                       csv_sha256=hashlib.sha256(csv).hexdigest())
        for name in ("attempt2", "attempt3"):
            out = p.parent / name
            out.mkdir()
            (out / "validation_epochs.csv").write_bytes(csv)
            (out / "_SUCCESS.json").write_text(json.dumps(success))
            if name == "attempt2":
                assert d.pending_tasks([(a, 2022)]) == []
        try:
            d.pending_tasks([(a, 2022)])
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate completion was accepted")
    print("PASS: stage rosters, exact GPU/RAM boundaries, external residency, cross-card growth, "
          "probe, OOM recovery, resume and duplicate receipts")


if __name__ == "__main__":
    main()
