"""CPU checks for stage release, resource accounting and resumable attempts."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dispatch as d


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
    card = dict(used_mib=6892, free_mib=10000, total_mib=24000, power_w=150., limit_w=300.)
    rss = {a: 500, b: 400}
    peaks = {a: 900, b: 1000}

    def gate(*, target="card0", fields=None, used=6000, group=(worker, remote), retries=None, key=(b, 2023)):
        return d.admission(target, dict(card, **(fields or {})), used, 10000, group, peaks, set(peaks),
                           rss, key, retries or {})

    ok = gate()
    assert ok["reason"] == "admit" and ok["gpu_growth_mib"] == 300
    assert ok["projected_ram_mib"] == 6620
    assert gate(fields={"used_mib": 6893})["reason"] == "whole_card_budget"  # one extra external MiB
    assert gate(fields={"free_mib": 1299})["reason"] == "physical_fit"
    assert gate(fields={"used_mib": 5100, "total_mib": 6000})["reason"] == "current_card_memory_or_power"
    assert gate(fields={"power_w": 255})["reason"] == "current_card_memory_or_power"
    assert gate(used=8380)["reason"] == "host_ram" and gate(used=8379)["reason"] == "admit"
    assert gate(used=9000)["reason"] == "host_ram"
    worker.needs_probe = True
    assert gate()["reason"].startswith("pending")
    assert gate(target="card1", fields={"used_mib": 6000})["reason"] == "admit"
    worker.needs_probe = False
    assert gate(retries={(b, 2023): 1000})["reason"] == "isolated_oom_retry"
    assert gate(retries={(b, 2024): 1001})["reason"] == "whole_card_budget"
    assert d.oom_demand("CUDA out of memory. Tried to allocate 256 MiB. This process has 1.5 GiB",
                        worker, 976) == 1792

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
