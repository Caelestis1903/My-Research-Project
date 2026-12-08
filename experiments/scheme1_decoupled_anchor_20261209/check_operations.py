"""Focused CPU checks for the approved gates and the foreground scheduler's resource predicate."""

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import build_tables as tables
from . import dispatch
from . import provenance as p


def mock_tables():
    stats = {}
    endpoints = {}
    for arm, name, ref, ref_name in tables.comparisons():
        for phase in tables.PHASES:
            for metric in tables.METRICS:
                stats[arm, name, ref, ref_name, phase, metric] = dict(
                    mean=Decimal(0), wins=0, **{f"without_s{seed}": Decimal(0) for seed in p.SEEDS},
                )
        for phase in tables.PHASES:
            for seed in p.SEEDS:
                endpoints[arm, name, seed, phase] = {"macro_auc": .700}
    return stats, endpoints


def check_gates():
    stats, endpoints = mock_tables()

    def set_delta(arm, value, *, ref=p.WD, readout=p.FAST, phase="selected", metric="macro_auc", wins=5):
        bucket = stats[arm, p.FAST, ref, readout, phase, metric]
        bucket.update(mean=Decimal(value), wins=wins,
                      **{f"without_s{seed}": Decimal(value) for seed in p.SEEDS})

    def decision(complete=True):
        return tables.stage_decisions(stats, endpoints, complete)

    def status(rule):
        return decision()[rule]["status"]

    assert decision(False)["stop"]["status"] == "DATA_INSUFFICIENT"
    assert status("stop") == "TRIGGERED" and status("star_free") == "NOT_TRIGGERED"
    set_delta(p.ON, "0.0015", metric="domain2_macro_auc")
    assert status("stop") == "NOT_TRIGGERED" and status("star_free") == "TRIGGERED"

    set_delta(p.GD0, "0.0001", phase="E10")
    set_delta(p.GD0, "-8", metric="epoch")
    for seed in p.SEEDS:
        endpoints[p.GD0, p.FAST, seed, "E50"]["macro_auc"] = .689999999
    assert status("dose_k005") == "TRIGGERED"
    set_delta(p.GD0, "-0.0020", metric="domain1_macro_auc")
    assert status("gd0_close") == "NOT_TRIGGERED"
    set_delta(p.GD0, "-0.002000001", metric="domain1_macro_auc")
    assert status("gd0_close") == "TRIGGERED" and status("dose_k005") == "NOT_TRIGGERED"
    set_delta(p.GD0, "0", metric="domain1_macro_auc")
    for seed in p.SEEDS:
        endpoints[p.GD0, p.FAST, seed, "E50"]["macro_auc"] = .690
    assert status("dose_k005") == "NOT_TRIGGERED"

    set_delta(p.GD0, "0.001")
    set_delta(p.ON, "0.001", ref=p.CTRL, wins=5)
    set_delta(p.ON, "0.001")
    assert status("full") == "NOT_TRIGGERED"
    set_delta(p.ON, "0.001000001", ref=p.CTRL, wins=4)
    assert status("full") == "TRIGGERED" and decision()["full"]["router_parent"] == p.ON
    for seed in p.SEEDS:
        endpoints[p.GD0, p.FAST, seed, "E50"]["macro_auc"] = .689
    assert status("full") == "DATA_INSUFFICIENT"

    set_delta(p.GD0, "-0.001")
    set_delta(p.GD0, "-0.001", phase="E10")
    set_delta(p.GD0, "-0.001", phase="E50")
    assert status("gd0_close") == "TRIGGERED" and status("full") == "NOT_TRIGGERED"
    set_delta(p.ON, "0.0020", metric="domain2_macro_auc")
    assert status("star_free") == "NOT_TRIGGERED"

    set_delta(p.ON, "0.0025", metric="domain2_macro_auc", wins=4)
    set_delta(p.ON, "-0.0010", metric="domain1_macro_auc")
    set_delta(p.ON, "0.0030", ref=p.HG, readout=p.ONLINE, wins=4)
    set_delta(p.ON, "-0.0010", ref=p.HG, readout=p.ONLINE, metric="d1t1_auc")
    set_delta(p.ON, "0.001", ref=p.HG)
    assert decision()["candidate_gates"][p.ON]["status"] == "TRIGGERED"
    assert decision()["movielens"] == dict(status="TRIGGERED", candidate=p.ON)
    stats[p.ON, p.FAST, p.HG, p.ONLINE, "selected", "macro_auc"]["without_s2026"] = Decimal(0)
    assert decision()["candidate_gates"][p.ON]["status"] == "NOT_TRIGGERED"

    set_delta(p.EMA, "0.0005", ref=p.ON)
    assert status("ema_source_threshold") == "TRIGGERED"
    set_delta(p.EMA, "0.0004999999", ref=p.ON)
    assert status("ema_source_threshold") == "NOT_TRIGGERED"
    loss = tables.paired_stats(list(map(Decimal, ["-.02", "-.01", "0", ".01", ".02"])), lower_is_better=True)
    assert loss["wins"] == 2 and loss["mean"] == 0 and loss["without_s2022"] == Decimal(".005")
    assert loss["ci95_low"] < 0 < loss["ci95_high"]


def check_dispatch():
    assert set(dispatch.ROSTER) == {(arm, seed) for arm in p.ARMS for seed in p.SEEDS}
    assert len(dispatch.ROSTER) == 20
    with TemporaryDirectory(dir=p.REPORT) as directory:
        path = Path(directory)
        w = dispatch.Worker(p.GD0, 2022, path, "card0", SimpleNamespace(pid=1))
        remote = dispatch.Worker(p.ON, 2022, path, "card1", SimpleNamespace(pid=2),
                                 current_mib=7900, peak_mib=7900, last_epoch=1, full_peak_mib=7900)
        card = dict(index=0, used_mib=20000, total_mib=24000, free_mib=4000, power_w=200, limit_w=300,
                    pids={1: 2000, 999: 18000})
        peaks = {("card0", p.ON): 4000}
        p.write_json(path / "epoch_001.json", {"resources": {
            "peak_cuda_reserved_bytes": 1250 * dispatch.MIB, "cuda_reserved_bytes": 1000 * dispatch.MIB,
        }})
        with patch.object(dispatch, "event") as logged:
            dispatch.observe(w, card, peaks, "synthetic")
        assert w.current_mib == 2000 and w.full_peak_mib == 2250 and w.last_epoch == 1
        assert logged.call_args.kwargs["peak_mib"] == 2250

        def admission(*, ram=.89, jobs=(w, remote), peak=4000, key=(p.ON, 2024), retry=0, **sample):
            return dispatch.admission("card0", card | sample, ram, jobs,
                                      peaks | {("card0", p.ON): peak}, key, retry, 23500)

        at_limit = admission(peak=5942)
        assert at_limit["reason"] == "admit" and at_limit["session_mib"] == 2000
        assert at_limit["session_reserved_mib"] == 2250
        assert admission(peak=5943)["reason"] == "session_residency_fit"
        assert admission(ram=.90)["reason"] == "host_ram"
        assert admission(power_w=255)["reason"] == "current_card_memory_or_power"
        assert admission(used_mib=20400)["reason"] == "current_card_memory_or_power"
        assert admission(key=(p.EMA, 2022))["reason"] == "isolated_measurement_or_retry"
        assert admission(key=(p.EMA, 2022), jobs=(remote,))["reason"] == "admit"
        assert admission(jobs=(remote,), retry=3700)["reason"] == "physical_residency_fit_after_oom"
        w.current_mib = 0
        assert admission()["reason"] == "waiting_for_worker_startup_or_first_train_and_validation"
        cmd = dispatch.command(p.GD0, 2022, path / "attempt1")
        assert cmd[cmd.index("--batch-size") + 1] == "1024"
        assert cmd[cmd.index("--eval-batch-size") + 1] == "40960"
        assert cmd[cmd.index("--reference-manifest") + 1] == str(dispatch.REFERENCES)
    assert dispatch.oom_demand("This process has 2 GiB. Tried to allocate 256 MiB.", 1200) == 2304


if __name__ == "__main__":
    check_gates()
    check_dispatch()
    print("Stage 1.1 gate and resource checks passed")
