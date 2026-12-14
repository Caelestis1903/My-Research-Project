import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common import atomic_io
from common.config import (
    BASELINES, CALIBRATION_BATCH, DATA_MANIFEST, NO_BRIDGE, OFFICIAL, PAIR_K,
    PRIMARY, SUITE_ROOT, resolve_config,
)
from common.data_whitelist import DatasetBundle, Split, file_sha256
from common.ema import FastEMA
from common.model_api import ModelOutput
from common.seed_streams import configure_process
from common.worker import _diagnostics, _evaluate, _finish, _probabilities, _train_epoch, _train_step, make_batch, run


def _tiny_bundle():
    x = np.array([[0], [0], [1], [1], [2], [2]], dtype=np.float32)
    y = np.tile(np.array([[0, 0], [1, 1]], dtype=np.float32), (3, 1))
    ids = np.arange(6, dtype=np.int64)
    mask = np.ones((3, 2), dtype=bool)
    mask[0, 1] = False
    supports = {f"d{d}t{t}": {"rows": 2, "positives": 1} for d, t in zip(*np.nonzero(mask))}
    split = Split(x, y, ids, ids.copy(), "tiny", supports)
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


def test_scheme_context_fit_positions_and_calibration_denominator():
    bundle = _tiny_bundle()
    bundle.fit.indices[:] = bundle.fit.indices[::-1]
    device = torch.device("cpu")
    model = torch.nn.Linear(1, 2)
    optimizer = torch.optim.Adam(model.parameters())
    ema = FastEMA(model)
    state = object()
    seen = []

    def prepare_step(fit_state, batch, context, fetch):
        assert fit_state is state and batch.step_context is context
        assert context["seed"] == 2022
        sampled = fetch(np.array([4, 0, 2, 0], dtype=np.int64))
        assert sampled.step_context is None
        np.testing.assert_array_equal(sampled.row_id.numpy(), [1, 5, 3, 5])
        context["scheme_3"] = True

    def loss(output, batch, network, config, context):
        assert batch.step_context is context and context["scheme_3"]
        assert context["row_id_cpu"].dtype == context["domain_cpu"].dtype == np.int64
        for name, tensor in (("row_id", batch.row_id), ("domain", batch.domain),
                             ("y", batch.y), ("valid_mask", batch.valid_mask)):
            np.testing.assert_array_equal(context[f"{name}_cpu"], tensor.numpy())
        seen.append((context["epoch"], context["batch_ordinal"], context["optimizer_step"],
                     int(batch.valid_mask.sum())))
        rank, _ = _loss(output, batch, network, config, context)
        calibration = rank.new_tensor(10 * context["batch_ordinal"])
        return rank + calibration, {"rank_loss": rank.detach(), "calibration_bce": calibration}

    def counts(network, output, batch, parts, epoch):
        assert batch.step_context.pop("scheme_3")
        added = PAIR_K * batch.step_context["batch_ordinal"]
        return dict(calibration_rows=len(batch.x), calibration_labels=batch.valid_mask.sum(),
                    sampled_rows=added, max_added_rows_per_step=added)

    def finish(network, fit_state, sums, updates):
        assert fit_state is state and updates == 2
        assert sums["shared_grad_norm"] > 0
        assert sums["max_added_rows_per_step"] == 32 and sums["sampled_rows"] == 48
        return {**sums, "calibration_backbone_probe_count": 1,
                **{f"{cell}_pair_grad_finite_fraction": 1 for cell in bundle.fit.supports}}

    backend = SimpleNamespace(
        forward_batch=_forward, compute_loss=loss, prepare_step=prepare_step,
        post_optimizer_step=lambda *_: None, collect_diagnostics=counts,
        shared_grad_norm=lambda network, norms: norms[id(network.weight)], epoch_diagnostics=finish,
    )
    config = dict(family="scheme_3", arm=PRIMARY, seed=2022, batch_size=4, grad_clip=5.0,
                  pair_k=PAIR_K, calibration_batch=CALIBRATION_BATCH, preflight_steps=None, smoke=False)
    for epoch in (1, 2):
        train, stats, *_ = _train_epoch(model, optimizer, ema, bundle, backend, config,
                                         device, epoch, lambda: None, state)
        assert train["ranking_forwards"] == train["calibration_forwards"] == train["updates"] == 2
        assert train["objective_step_count"] == 2
        assert train["objective_calibration_label_count"] == train["valid_labels"] == stats["calibration_labels"] == 10
        assert train["tail_rows"] == 2 and stats["calibration_rows"] == 6
        assert train["objectives"]["calibration_bce"] == (10 * seen[-2][-1] + 20 * seen[-1][-1]) / 10
        assert train["objectives"]["loss"] - train["objectives"]["rank_loss"] == pytest.approx(15)
    assert [entry[:3] for entry in seen] == [(1, 1, 1), (1, 2, 2), (2, 1, 3), (2, 2, 4)]


@pytest.mark.parametrize("trigger, clipped", [(3.0, False), (4.0, True)])
def test_global_clip_and_preclip_norm_preserve_absent_grad(trigger, clipped):
    bundle = _tiny_bundle()
    step = {"epoch": 1, "batch_ordinal": 1, "optimizer_step": 1}
    batch = make_batch(bundle, bundle.fit, slice(None), torch.device("cpu"), step_context=step)
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(())) for _ in range(3)])
    shared, private, inactive = model
    optimizer = torch.optim.Adam(model.parameters())
    ema = FastEMA(model)

    def shared_norm(network, norms):
        assert set(norms) == {id(shared), id(private)}
        return norms[id(shared)]

    backend = SimpleNamespace(
        forward_batch=lambda *_args, **_kwargs: ModelOutput(torch.zeros_like(batch.y), {}, {}),
        compute_loss=lambda *_: (shared * trigger + private * 4, {}),
        shared_grad_norm=shared_norm,
        post_optimizer_step=lambda *_: None,
        collect_diagnostics=lambda *_: {},
    )
    config = dict(family="scheme_3", arm=PRIMARY, grad_clip=5.0)
    _, norms, _ = _train_step(model, optimizer, ema, backend, config, batch, step)
    pre = (trigger ** 2 + 4 ** 2) ** 0.5
    coefficient = 5 / (pre + 1e-6) if clipped else 1.0
    assert norms["grad_norm_pre"].item() == pytest.approx(pre)
    assert norms["grad_norm_post"].item() == pytest.approx(pre * coefficient)
    assert norms["shared_grad_norm"].item() == trigger
    assert norms["clipped_updates"].item() == clipped
    assert shared.grad.item() == pytest.approx(trigger * coefficient)
    assert private.grad.item() == pytest.approx(4 * coefficient)
    assert inactive.grad is None and inactive not in optimizer.state


def test_validation_diagnostics_reuse_each_forward_in_row_order():
    bundle = _tiny_bundle()
    device = torch.device("cpu")
    model = torch.nn.Linear(1, 2)
    ema = FastEMA(model)
    seen = []
    diagnostics = []

    def forward(network, batch, *, training):
        assert not training and batch.step_context is None
        view = 0 if network is model else 1
        seen.append((view, batch.row_id.tolist()))
        aux = (batch.row_id + view * 10)[:, None].to(torch.float32).expand(-1, 2)
        return ModelOutput(torch.zeros_like(batch.y), {"rank_logits": aux.masked_fill(~batch.valid_mask, 0)}, {})

    def validation(aux, labels, domain, mask):
        assert aux["rank_logits"].device == device
        order = aux["rank_logits"][:, 0].tolist()
        np.testing.assert_array_equal(labels, bundle.evaluation.y)
        np.testing.assert_array_equal(domain, bundle.evaluation.x[:, 0])
        assert mask.sum() == 10
        diagnostics.append(order)
        return {"first_logit": order[0]}

    backend = SimpleNamespace(
        VALIDATION_AUX_KEYS=("rank_logits",), forward_batch=forward, validation_diagnostics=validation,
    )
    calls = (model, ema, bundle, backend, device, {"batch_size": 4}, lambda: None)
    _, validation_views, rows, *_ = _evaluate(*calls)
    assert seen == [(0, [0, 1, 2, 3]), (0, [4, 5]), (1, [0, 1, 2, 3]), (1, [4, 5])]
    assert diagnostics == [list(range(6)), list(range(10, 16))]
    assert validation_views == {"online": {"first_logit": 0}, "ema": {"first_logit": 10}}
    assert rows == 12

    metrics, validation_views, rows, *_ = _evaluate(*calls, smoke=True)
    assert metrics == validation_views == {}
    assert rows == 8 and len(diagnostics) == 2


def test_pair_gradient_streak_and_ranking_margin_alert():
    training = {"d0t0_sampled_y0": 16, "d0t0_sampled_y1": 16,
                "d0t0_coverage_y0": 1, "d0t0_coverage_y1": 1,
                "d0t0_pair_grad_norm_mean": 1e-9, "d0t0_margin_mean": 0,
                "shared_grad_norm_mean": 1, "slope_min": 1, "calibration_backbone_grad_norm": 0}
    streak = {}
    for epoch in range(1, 7):
        _, alerts, collapse = _diagnostics(training, {}, ["d0t0"], epoch, NO_BRIDGE, 0.21, streak)
        assert collapse == (epoch >= 3)
        assert ({"code": "d0t0_PAIR_GRADIENT", "expected": False} in alerts) == (epoch >= 3)
        assert ({"code": "d0t0_RANK_MARGIN", "expected": False} in alerts) == (epoch == 6)
        assert {"code": "FREQUENT_CLIP", "expected": False} in alerts


def test_incomplete_record_never_has_success(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_3" / "runs" / "attempt1"
    output.mkdir(parents=True)
    with pytest.raises(ValueError, match="full epoch sequence"):
        _finish(output, [], {"epochs": 50}, lambda: None)
    assert not (output / "_SUCCESS.json").exists()


def test_completion_binds_full_csv_and_online_selected_views(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_3" / "runs" / "attempt1"
    output.mkdir(parents=True)
    rows = [
        {"epoch": epoch, "epoch_row_order_hash": str(epoch), "alerts": [],
         "diagnostics": {"training": {"calibration_rows": 2}, "validation": {"online": {"raw_d0t1_auc": None}}},
         "online": {"macro_auc": 0.6 if epoch in (12, 13) else 0.5}, "ema": {"macro_auc": 0.7}}
        for epoch in range(1, 51)
    ]
    manifest = dict(epochs=50, source_id="src", config_id="cfg", trajectory_id="trajectory",
                    test_access_count=0, family="scheme_3")
    for row in rows:
        atomic_io.write_json(output / f"epoch_{row['epoch']:03d}.json", row)
    _finish(output, rows, manifest, lambda: None)
    csv_path = output / "validation_epochs.csv"
    receipt = json.loads((output / "_SUCCESS.json").read_text())
    assert receipt["validation_epochs_csv_sha256"] == file_sha256(csv_path)
    assert receipt["epoch_json_sha256"]["epoch_012.json"] == file_sha256(output / "epoch_012.json")
    assert len(receipt["epoch_json_sha256"]) == 50
    diagnostics_path = output / "diagnostic_scalars.csv"
    assert receipt["diagnostic_scalars_csv_sha256"] == file_sha256(diagnostics_path)
    with diagnostics_path.open(newline="") as stream:
        values = {row["scalar"]: row["value"] for row in csv.DictReader(stream) if row["epoch"] == "1"}
    assert values == {"training_calibration_rows": "2", "validation_online_raw_d0t1_auc": ""}
    assert len(csv_path.read_text().splitlines()) == 51
    assert receipt["selected_epoch"] == receipt["selected"]["epoch"] == 12
    assert receipt["selected"]["ema"]["macro_auc"] == 0.7
    assert receipt["e10"]["epoch"] == 10 and receipt["e50"]["epoch"] == 50


def test_registered_launch_and_reduced_budget_rejection():
    output = SUITE_ROOT / "scheme_3" / "runs" / OFFICIAL / "movielens" / PRIMARY / "s2022" / "attempt1"
    settings = dict(dataset="movielens", arm=PRIMARY, stage=1, seed=2022, device="cuda:0",
                    epochs=50, batch_size=1024, lr=1e-3, ema_rho=0.999, precision="fp32",
                    disable_amp=True, disable_tf32=True, data_manifest=DATA_MANIFEST, output=output)
    first = resolve_config(**settings)
    second = resolve_config(**{**settings, "stage": 2})
    assert first["init_seed"] == second["init_seed"] != first["dropout_seed"]
    assert first["split_protocol"] == second["split_protocol"] == OFFICIAL
    assert first == resolve_config(**settings, pair_k=PAIR_K, calibration_batch=CALIBRATION_BATCH)
    with pytest.raises(ValueError, match="fixes pair K"):
        resolve_config(**settings, pair_k=2)
    with pytest.raises(ValueError, match="registered settings"):
        resolve_config(**{**settings, "epochs": 49})
    with pytest.raises(ValueError, match="absolute attempt"):
        resolve_config(**{**settings, "output": Path("/tmp/attempt1")})

    arm = BASELINES[0]
    baseline_output = SUITE_ROOT / "common" / "runs" / OFFICIAL / "movielens" / arm / "s2022" / "attempt1"
    baseline = resolve_config(**{**settings, "arm": arm, "output": baseline_output})
    assert "pair_k" not in baseline and "calibration_batch" not in baseline
    with pytest.raises(ValueError, match="produced once"):
        run(baseline, None)
