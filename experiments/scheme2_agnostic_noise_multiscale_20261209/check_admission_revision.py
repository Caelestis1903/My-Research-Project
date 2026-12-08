"""CPU fixtures for measured M3 admission and approved-source resume."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import dispatch as d

sys.path.insert(0, str(d.ROOT))

APPROVED = "1" * 64


def check_admission(path):
    gpu = "GPU-m3"
    worker = d.Worker(d.M3, 2022, path, gpu, SimpleNamespace(pid=123), peak=976, current=976)
    card = dict(used_mib=8350, total_mib=10000, cuda_usable_mib=9940, free_mib=1650,
                power_w=50, limit_w=100)
    other_card = dict(card, used_mib=1024, free_mib=8976)

    def decision(card, workers, arm, *, measured=False, peak=976, retry=0):
        return d.admission(card, .20, workers, {d.M3: peak}, arm, retry,
                           diagnostic_measured=measured)["reason"]

    assert decision(card, [worker], d.HG0) == "pending_m3_diagnostic_measurement"
    assert decision(other_card, [], d.HG0) == "admit"
    assert decision(other_card, [], d.M3) == "admit"
    hg = SimpleNamespace(arm=d.HG0, current=512, retry_mib=0)
    assert decision(other_card, [hg], d.M3) == "pending_m3_diagnostic_measurement"
    assert decision(other_card, [hg], d.HG1) == "admit"

    anchor_dir = path / "diagnostics" / "e5"
    anchor_dir.mkdir(parents=True)
    assert d.diagnostic_measurement(worker, APPROVED) is None
    (path / "run_manifest.json").write_text(json.dumps(dict(
        run_closure_sha256=APPROVED, pid=123, cuda_visible_devices=gpu,
    )))
    samples = dict(zip(d.DIAGNOSTIC_STAGES, (2450, 2520, 2560, 2940), strict=True))
    stages = {stage: {"process_gpu_mib": {gpu: mib}} for stage, mib in samples.items()}
    receipt_path = anchor_dir / "receipt.json"
    receipt = dict(status="STOPPED", state_equal=True, anchor=dict(seed=2022, epoch=5, global_step=9800),
                   resources=dict(stages=stages))
    receipt_path.write_text(json.dumps(receipt))
    assert d.diagnostic_measurement(worker, APPROVED) is None
    receipt["status"] = "COMPLETE"
    late_s2 = stages.pop("after_s2")
    receipt_path.write_text(json.dumps(receipt))
    try:
        d.diagnostic_measurement(worker, APPROVED)
    except RuntimeError as error:
        assert "S1/S2 residency" in str(error)
    else:
        raise AssertionError("Missing S2 telemetry released the isolation gate")

    stages["after_s2"] = late_s2
    receipt_path.write_text(json.dumps(receipt))
    measured = d.diagnostic_measurement(worker, APPROVED)
    assert measured["diagnostic_epoch"] == 5 and measured["stage_process_mib"] == samples
    peak = measured["measured_process_peak_mib"]
    assert peak == 2940
    worker.peak = 3110
    assert d.diagnostic_measurement(worker, APPROVED)["measured_process_peak_mib"] == 3110

    worker.current = 2500
    assert decision(card, [worker], d.HG0, measured=True, peak=peak) == "admit"
    assert decision(dict(card, power_w=85), [worker], d.HG0, measured=True, peak=peak) == "current_resource_gate"
    assert decision(other_card, [worker], d.HG0, measured=True, peak=peak,
                    retry=d.BUDGET - peak + 1) == "session_residency_fit"


def check_source_binding(runs):
    path = runs / d.M3 / "s2022" / "attempt1"
    path.mkdir(parents=True)
    (path / "_SUCCESS.json").write_text(json.dumps(dict(run_closure_sha256="2" * 64)))
    with patch.object(d, "RUNS", runs), patch.object(d, "sample") as sample:
        try:
            d.supervise(None, {}, APPROVED)
        except ValueError as error:
            assert "completion run closure differs" in str(error)
        else:
            raise AssertionError("Scheduler accepted a completion from a different run closure")
        sample.assert_not_called()

    from experiments.scheme2_agnostic_noise_multiscale_20261209 import source
    with (patch.object(d, "RUNS", runs), patch.object(source, "verified_run_closure", return_value=APPROVED),
          patch.object(d.subprocess, "Popen") as popen):
        d.launch((d.HG0, 2022), "GPU-hg", 9, APPROVED)
        assert popen.call_args.kwargs["env"]["SCHEME2_RUN_CLOSURE_SHA256"] == APPROVED
        assert popen.call_args.kwargs["cwd"] == d.EXAMPLES


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        path = Path(directory)
        check_admission(path)
        check_source_binding(path / "runs")
    print("PASS M3 admission and scheduler source binding")
