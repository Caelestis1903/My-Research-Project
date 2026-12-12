import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common import atomic_io
from common.config import DATA_MANIFEST, OFFICIAL, PRIMARY, SUITE_ROOT, resolve_config
from common.data_whitelist import DatasetBundle, Split, file_sha256
from common.ema import FastEMA
from common.model_api import ModelOutput
from common.seed_streams import configure_process
from common.worker import _diagnostics, _finish, _probabilities, _train_epoch


def _tiny_bundle():
    x = np.array([[0], [0], [1], [1], [2], [2]], dtype=np.float32)
    y = np.tile(np.array([[0, 0], [1, 1]], dtype=np.float32), (3, 1))
    ids = np.arange(6, dtype=np.int64)
    mask = np.ones((3, 2), dtype=bool)
    mask[0, 1] = False
    supports = {f"d{d}t{t}": {"rows": 2, "positives": 1} for d, t in zip(*np.nonzero(mask))}
    split = Split(x, y, ids, ids, "tiny", supports)
    return DatasetBundle({"columns": ["domain"], "domain_column": "domain"}, "tiny",
                         split, split, mask, {})


def _forward(model, batch, *, training):
    logits = model(batch.x)
    if training:
        logits = torch.nn.functional.dropout(logits, 0.3)
    return ModelOutput(logits.masked_fill(~batch.valid_mask, 0), {}, {})


def _loss(output, batch, model, config, step_context):
    values = torch.nn.functional.binary_cross_entropy_with_logits(output.logits, batch.y, reduction="none")
    mean = values[batch.valid_mask].mean()
    return mean, {"predictive": mean.detach()}


def test_shared_step_order_rng_and_natural_tail():
    bundle = _tiny_bundle()
    device = torch.device("cpu")
    results = []
    for _ in range(2):
        configure_process(2022)
        model = torch.nn.Linear(1, 2)
        optimizer = torch.optim.Adam(model.parameters())
        initial = model.weight.detach().clone()
        ema = FastEMA(model)
        expected = initial.clone()
        seen = []

        def after_update(network, optimizer, context):
            assert ema.updates == len(seen)
            seen.append(context)
            expected.mul_(0.999).add_(network.weight.detach(), alpha=1 - 0.999)

        backend = SimpleNamespace(
            forward_batch=_forward, compute_loss=_loss, post_optimizer_step=after_update,
            collect_diagnostics=lambda *_: {},
        )
        config = dict(family="m3_wd", seed=2022, batch_size=4, grad_clip=None, preflight_steps=None, smoke=False)
        train, _, order, *_ = _train_epoch(model, optimizer, ema, bundle, backend, config, device, 1, lambda: None)
        probabilities = _probabilities(model, bundle, backend, device, 4, lambda: None)
        assert train["rows"] == 6 and train["tail_rows"] == 2 and train["valid_labels"] == 10
        assert train["updates"] == train["forwards"] == train["backwards"] == train["ema_updates"] == 2
        assert seen == [{"epoch": 1, "batch_ordinal": i, "optimizer_step": i} for i in (1, 2)]
        assert torch.equal(ema.model.weight, expected)
        results.append((train, order, probabilities))
    assert results[0][:2] == results[1][:2]
    np.testing.assert_array_equal(results[0][2], results[1][2])


def test_gate_streak_and_expected_ablation_flag():
    sums = dict(g_cross_sq=1, c_cross_sq=1, g_linear_sq=1, c_linear_sq=1,
                g_l2_sum=2, c_l2_sum=2, stream_rows=1, affine_abs_sum=0,
                affine_elements=1, gate_sd_weighted_sum=0, gate_sd_weight=1,
                gate_entropy_sum=0.98, gate_entropy_count=1)
    streak = {}
    for epoch in (6, 7):
        _, alerts, collapse = _diagnostics(sums, epoch, "S1_NO_CONDITION_STREAM", 0.21, streak)
        assert not collapse
        assert alerts == [{"code": "CONDITIONAL_IDENTITY", "expected": True},
                          {"code": "FREQUENT_CLIP", "expected": False}]
    _, alerts, collapse = _diagnostics(sums, 8, "S1_NO_CONDITION_STREAM", 0.0, streak)
    assert collapse and {"code": "GATE_SD", "expected": False} in alerts


def test_incomplete_record_never_has_success(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_1" / "runs" / "attempt1"
    output.mkdir(parents=True)
    with pytest.raises(ValueError, match="full epoch sequence"):
        _finish(output, [], {"epochs": 50}, lambda: None)
    assert not (output / "_SUCCESS.json").exists()


def test_completion_binds_full_csv_and_online_selected_views(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_1" / "runs" / "attempt1"
    output.mkdir(parents=True)
    rows = [
        {"epoch": epoch, "epoch_row_order_hash": str(epoch), "diagnostics": {}, "alerts": [],
         "online": {"macro_auc": 0.6 if epoch in (12, 13) else 0.5}, "ema": {"macro_auc": 0.7}}
        for epoch in range(1, 51)
    ]
    manifest = dict(epochs=50, source_id="src", config_id="cfg", trajectory_id="trajectory", test_access_count=0)
    for row in rows:
        atomic_io.write_json(output / f"epoch_{row['epoch']:03d}.json", row)
    _finish(output, rows, manifest, lambda: None)
    csv_path = output / "validation_epochs.csv"
    receipt = json.loads((output / "_SUCCESS.json").read_text())
    assert receipt["validation_epochs_csv_sha256"] == file_sha256(csv_path)
    assert len(csv_path.read_text().splitlines()) == 51
    assert receipt["selected_epoch"] == receipt["selected"]["epoch"] == 12
    assert receipt["selected"]["ema"]["macro_auc"] == 0.7
    assert receipt["e10"]["epoch"] == 10 and receipt["e50"]["epoch"] == 50


def test_registered_launch_and_reduced_budget_rejection():
    output = SUITE_ROOT / "scheme_1" / "runs" / OFFICIAL / "movielens" / PRIMARY / "s2022" / "attempt1"
    settings = dict(dataset="movielens", arm=PRIMARY, stage=1, seed=2022, device="cuda:0",
                    epochs=50, batch_size=1024, lr=1e-3, ema_rho=0.999, precision="fp32",
                    disable_amp=True, disable_tf32=True, data_manifest=DATA_MANIFEST, output=output)
    first = resolve_config(**settings)
    second = resolve_config(**{**settings, "stage": 2})
    assert first["init_seed"] == second["init_seed"] != first["dropout_seed"]
    assert first["split_protocol"] == second["split_protocol"] == OFFICIAL
    with pytest.raises(ValueError, match="registered settings"):
        resolve_config(**{**settings, "epochs": 49})
    with pytest.raises(ValueError, match="absolute attempt"):
        resolve_config(**{**settings, "output": Path("/tmp/attempt1")})
