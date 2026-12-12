import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common import atomic_io
from common.config import BASELINES, DATA_MANIFEST, NO_ROUTER, OFFICIAL, PRIMARY, SUITE_ROOT, resolve_config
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


def test_scheme_context_and_joint_step_across_epoch_tail():
    bundle = _tiny_bundle()
    device = torch.device("cpu")
    model = torch.nn.Linear(1, 2)
    optimizer = torch.optim.Adam(model.parameters())
    ema = FastEMA(model)
    seen = []

    def loss(output, batch, network, config, context):
        assert batch.step_context is context
        assert context["row_id_cpu"].dtype == context["domain_cpu"].dtype == np.int64
        np.testing.assert_array_equal(context["row_id_cpu"], batch.row_id.numpy())
        np.testing.assert_array_equal(context["domain_cpu"], batch.domain.numpy())
        seen.append(tuple(context[key] for key in ("epoch", "batch_ordinal", "optimizer_step")))
        return _loss(output, batch, network, config, context)

    def counts(network, output, batch, parts, epoch):
        joint = batch.step_context["optimizer_step"] % 4 == 0
        rows = 0 if joint else len(batch.row_id)
        return dict(ordinary_steps=int(not joint), joint_steps=int(joint), ordinary_rows=rows,
                    **{f"assigned_rows_{k}": len(range(k, rows, 3)) for k in range(3)})

    backend = SimpleNamespace(
        forward_batch=_forward, compute_loss=loss,
        post_optimizer_step=lambda *_: None, collect_diagnostics=counts,
        member_grad_norms=lambda *_: torch.zeros(3),
    )
    config = dict(family="scheme_2", arm=PRIMARY, seed=2022, batch_size=4, grad_clip=5.0,
                  member_count=3, joint_period=4, preflight_steps=None, smoke=False)
    for epoch, joint, rows in ((1, 0, 6), (2, 1, 4)):
        train, stats, *_ = _train_epoch(model, optimizer, ema, bundle, backend, config, device, epoch, lambda: None)
        assert stats["joint_steps"] == joint
        assert stats["ordinary_rows"] == rows
        assert train["tail_rows"] == 2
    assert seen == [(1, 1, 1), (1, 2, 2), (2, 1, 3), (2, 2, 4)]


@pytest.mark.parametrize("trigger, clipped", [(4.0, False), (6.0, True)])
def test_clip_requires_private_trigger_and_preserves_absent_grad(trigger, clipped):
    bundle = _tiny_bundle()
    step = {"epoch": 1, "batch_ordinal": 1, "optimizer_step": 1}
    batch = make_batch(bundle, bundle.fit, slice(None), torch.device("cpu"), step_context=step)
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(())) for _ in range(3)])
    shared, private, inactive = model
    optimizer = torch.optim.Adam(model.parameters())
    ema = FastEMA(model)

    def member_norms(network, norms):
        assert set(norms) == {id(shared), id(private)}
        return torch.stack((norms[id(private)], torch.zeros(()), torch.zeros(())))

    backend = SimpleNamespace(
        forward_batch=lambda *_args, **_kwargs: ModelOutput(torch.zeros_like(batch.y), {}, {}),
        compute_loss=lambda *_: (shared * 12 + private * trigger, {}),
        member_grad_norms=member_norms,
        post_optimizer_step=lambda *_: None,
        collect_diagnostics=lambda *_: {},
    )
    config = dict(family="scheme_2", arm=PRIMARY, member_count=3, grad_clip=5.0)
    _, norms, _ = _train_step(model, optimizer, ema, backend, config, batch, step)
    pre = (12 ** 2 + trigger ** 2) ** 0.5
    coefficient = 5 / (pre + 1e-6) if clipped else 1.0
    assert norms["grad_norm_pre"].item() == pytest.approx(pre)
    assert norms["grad_norm_post"].item() == pytest.approx(pre * coefficient)
    assert norms["grad_norm_private_0_pre"].item() == trigger
    assert norms["clipped_updates"].item() == clipped
    assert shared.grad.item() == pytest.approx(12 * coefficient)
    assert private.grad.item() == pytest.approx(trigger * coefficient)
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
        aux = (batch.row_id + view * 10)[:, None, None].to(torch.float32).expand(-1, 2, 3)
        return ModelOutput(torch.zeros_like(batch.y), {"member_logits": aux}, {})

    def validation(aux, labels, domain, mask):
        assert aux["member_logits"].device == device
        order = aux["member_logits"][:, 0, 0].tolist()
        np.testing.assert_array_equal(labels, bundle.evaluation.y)
        np.testing.assert_array_equal(domain, bundle.evaluation.x[:, 0])
        assert mask.sum() == 10
        diagnostics.append(order)
        return {"first_logit": order[0]}

    backend = SimpleNamespace(
        VALIDATION_AUX_KEYS=("member_logits",), forward_batch=forward, validation_diagnostics=validation,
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


def test_cosine_streak_and_expected_uniform_flag():
    sums = dict(ordinary_rows=6, assigned_rows_0=2, assigned_rows_1=2, assigned_rows_2=2)
    snapshot = {f"private_shared_norm_ratio_{k}": 0.5 for k in range(3)}
    online = {"d0t0_member_cosine": 0.996, "router_entropy": 1.0,
              **{f"router_weight_{k}": 1 / 3 for k in range(3)}}
    validation = {"online": online, "ema": {}}
    streak = {}
    for epoch in range(1, 6):
        values, alerts, collapse = _diagnostics(
            sums, snapshot, validation, ["d0t0"], epoch, NO_ROUTER, 0.21, streak,
        )
        assert collapse == (epoch == 5)
        assert ({"code": "ROUTER_ENTROPY", "expected": True} in alerts) == (epoch >= 3)
        assert values["assignment_fraction_0"] == 1 / 3
        assert {"code": "FREQUENT_CLIP", "expected": False} in alerts


def test_incomplete_record_never_has_success(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_2" / "runs" / "attempt1"
    output.mkdir(parents=True)
    with pytest.raises(ValueError, match="full epoch sequence"):
        _finish(output, [], {"epochs": 50}, lambda: None)
    assert not (output / "_SUCCESS.json").exists()


def test_completion_binds_full_csv_and_online_selected_views(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path)
    output = tmp_path / "scheme_2" / "runs" / "attempt1"
    output.mkdir(parents=True)
    rows = [
        {"epoch": epoch, "epoch_row_order_hash": str(epoch), "alerts": [],
         "diagnostics": {"sums": {"joint_steps": 2}, "validation": {"online": {"d0t1_member_cosine": None}}},
         "online": {"macro_auc": 0.6 if epoch in (12, 13) else 0.5}, "ema": {"macro_auc": 0.7}}
        for epoch in range(1, 51)
    ]
    manifest = dict(epochs=50, source_id="src", config_id="cfg", trajectory_id="trajectory",
                    test_access_count=0, family="scheme_2")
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
    assert values == {"sum_joint_steps": "2", "validation_online_d0t1_member_cosine": ""}
    assert len(csv_path.read_text().splitlines()) == 51
    assert receipt["selected_epoch"] == receipt["selected"]["epoch"] == 12
    assert receipt["selected"]["ema"]["macro_auc"] == 0.7
    assert receipt["e10"]["epoch"] == 10 and receipt["e50"]["epoch"] == 50


def test_registered_launch_and_reduced_budget_rejection():
    output = SUITE_ROOT / "scheme_2" / "runs" / OFFICIAL / "movielens" / PRIMARY / "s2022" / "attempt1"
    settings = dict(dataset="movielens", arm=PRIMARY, stage=1, seed=2022, device="cuda:0",
                    epochs=50, batch_size=1024, lr=1e-3, ema_rho=0.999, precision="fp32",
                    disable_amp=True, disable_tf32=True, data_manifest=DATA_MANIFEST, output=output)
    first = resolve_config(**settings)
    second = resolve_config(**{**settings, "stage": 2})
    assert first["init_seed"] == second["init_seed"] != first["dropout_seed"]
    assert first["split_protocol"] == second["split_protocol"] == OFFICIAL
    assert first == resolve_config(**settings, member_count=3, joint_period=4)
    with pytest.raises(ValueError, match="joint period at four"):
        resolve_config(**settings, joint_period=2)
    with pytest.raises(ValueError, match="registered settings"):
        resolve_config(**{**settings, "epochs": 49})
    with pytest.raises(ValueError, match="absolute attempt"):
        resolve_config(**{**settings, "output": Path("/tmp/attempt1")})

    arm = BASELINES[0]
    baseline_output = SUITE_ROOT / "common" / "runs" / OFFICIAL / "movielens" / arm / "s2022" / "attempt1"
    baseline = resolve_config(**{**settings, "arm": arm, "output": baseline_output})
    assert "joint_period" not in baseline and "member_count" not in baseline
    with pytest.raises(ValueError, match="produced once"):
        run(baseline, None)
