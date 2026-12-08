"""CPU checks for the reviewed run closure and replay identity."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.scheme2_agnostic_noise_multiscale_20261209 import source, worker


def test_verified_run_closure(tmp_path, monkeypatch):
    manifest = tmp_path / "RUN_CLOSURE.json"
    monkeypatch.setattr(source, "RUN_CLOSURE_MANIFEST", manifest)
    with pytest.raises(ValueError, match="Reviewed run closure manifest required"):
        source.verified_run_closure()

    paths = source.run_closure_paths()
    tables = str(Path(source.BASE_FILE).with_name("build_tables.py"))
    assert tables in paths
    assert f"{source.GA31_DIR}/utils/data.py" in paths
    hashes = {name: source.baseline.sha_file(path) for name, path in paths.items()}
    manifest.write_text(json.dumps(hashes))
    assert source.verified_run_closure() == source.baseline.sha_file(manifest)

    hashes[tables] = "0" * 64
    manifest.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match=f"Frozen SHA-256 differs: .*{tables}"):
        source.verified_run_closure()

    del hashes[tables]
    manifest.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="manifest has different files"):
        source.verified_run_closure()


def test_uuid_only_numeric_replay():
    original = dict(device_uuid="GPU-1", device_name="GeForce RTX 3090", cuda="12.6", torch="2.9.0+cu126")
    runtime = dict(original, device_uuid="GPU-2", device="cuda:0")
    expected = dict(row_order_hash="natural", optimizer_steps=1960, updates=1960, ema_updates=1960,
                    exposure_rows=2_006_132, train_objective={"prediction": .5})
    saved = dict(expected, model_hash="reference", macro_auc=.7)
    history = SimpleNamespace(manifest=original, epochs={1: {"online": saved, "ema_fast": saved}})
    readings = {"online": dict(saved, model_hash="current"), "ema_fast": dict(saved)}

    result = worker.replay_epoch(history, 1, expected, readings, runtime)
    assert result["status"] == result["readouts"]["online"]["status"] == "NUMERIC_REPLAY"
    assert result["readouts"]["ema_fast"]["status"] == "EXACT_REPLAY"
    assert result["runtime_differences"] == {"device_uuid": {"historical": "GPU-1", "current": "GPU-2"}}
    with pytest.raises(ValueError, match="model hash differs on matching runtime"):
        worker.replay_epoch(history, 1, expected, readings, original)
    readings["online"]["macro_auc"] = .71
    with pytest.raises(ValueError, match="metric tolerance exceeded"):
        worker.replay_epoch(history, 1, expected, readings, runtime)
