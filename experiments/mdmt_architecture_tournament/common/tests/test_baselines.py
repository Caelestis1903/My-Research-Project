import json
from copy import deepcopy

import pytest
import torch
from torch import nn

from experiments.mdmt_architecture_tournament.common import baseline_reuse, baseline_worker as backend
from experiments.mdmt_architecture_tournament.common.config import DATA_MANIFEST, HOLDOUT, OFFICIAL, SEEDS
from experiments.mdmt_architecture_tournament.common.data_whitelist import load_dataset
from experiments.mdmt_architecture_tournament.common.model_api import Batch
from experiments.mdmt_architecture_tournament.common.row_order import epoch_permutation
from experiments.mdmt_architecture_tournament.common.seed_streams import derive_seed
from experiments.mdmt_architecture_tournament.common.selection import select_online


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module", params=("kuairand", "movielens"))
def first_batch(request):
    dataset = request.param
    protocol = HOLDOUT if dataset == "kuairand" else OFFICIAL
    bundle = load_dataset(DATA_MANIFEST, dataset, protocol)
    fit = bundle.fit
    positions = epoch_permutation(len(fit.indices), 2022, 1)[:1024]
    rows = fit.indices[positions]
    x, y = torch.from_numpy(fit.x[rows]), torch.from_numpy(fit.y[rows])
    domain = x[:, bundle.dataset_spec["columns"].index("domain_indicator")].long()
    valid = torch.tensor(bundle.valid_cells)[domain]
    return bundle.dataset_spec, Batch(x, y, domain, torch.from_numpy(fit.row_ids[rows]), valid)


def _baseline(first_batch, arm, family):
    schema, batch = first_batch
    dataset = schema["dataset"]
    config = {"arm": arm, "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
              "weight_decay": 1e-5 if dataset == "kuairand" else 1e-4}
    seed = derive_seed(dataset, family, 2022, "init")
    rng = torch.get_rng_state()
    model = backend.build_model(schema, config, seed, "cpu")
    assert torch.equal(torch.get_rng_state(), rng)
    optimizer = backend.build_optimizer(model, config)
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert group["weight_decay"] == config["weight_decay"]
    assert not group["decoupled_weight_decay"]
    assert len(group["params"]) == sum(p.requires_grad for p in model.parameters())
    return schema, batch, model


def test_m3_fixed1_first_batch(first_batch):
    schema, batch, model = _baseline(first_batch, backend.M3, "m3_wd")
    if schema["dataset"] == "kuairand":
        assert sum(p.numel() for p in model.parameters()) == 1614254
    else:
        assert model.input_dim == 16 * len(schema["sparse_columns"]) + 1
        assert (~batch.valid_mask).any()
    assert sum(isinstance(layer, nn.Dropout) for layer in model.modules()) == 15
    model.eval()
    rng = torch.get_rng_state()
    with torch.inference_mode():
        expected = model(batch.x.T)
        found = backend.forward_batch(model, batch, training=False).logits
    torch.testing.assert_close(found[batch.valid_mask].sigmoid(), expected[batch.valid_mask], rtol=0, atol=0)
    assert torch.count_nonzero(found[~batch.valid_mask]) == 0
    assert torch.equal(torch.get_rng_state(), rng)

    model.train()
    forward = backend.forward_batch(model, batch, training=True)
    loss, parts = backend.compute_loss(forward, batch, model, {}, {})
    expected = nn.functional.binary_cross_entropy_with_logits(
        forward.logits[batch.valid_mask], batch.y[batch.valid_mask],
    )
    torch.testing.assert_close(loss, expected)
    assert set(parts) == {"predictive"}
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_hypergate_native_objective_first_batch(first_batch):
    schema, batch, model = _baseline(first_batch, backend.HYPERGATE, "hypergate_wd")
    from experiments.kuairand_diagnosis_20261205._hypergate import HyperGateAdapter

    reference = deepcopy(model)
    reference.__class__ = HyperGateAdapter
    model.eval()
    reference.eval()
    rng = torch.get_rng_state()
    with torch.inference_mode():
        expected = reference(batch.x)
        found = backend.forward_batch(model, batch, training=False).logits
    torch.testing.assert_close(found[batch.valid_mask], expected[batch.valid_mask], rtol=0, atol=0)
    assert torch.count_nonzero(found[~batch.valid_mask]) == 0
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(model._batch(batch.x, batch.domain)[0]["domain_indicator"], batch.domain + 1)

    model.train()
    reference.train()
    dropout_seed = derive_seed(schema["dataset"], "hypergate_wd", 2022, "dropout")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(dropout_seed)
        expected = reference.objective(batch.x, batch.y, batch.valid_mask)
        expected["loss"].backward()
        torch.default_generator.manual_seed(dropout_seed)
        found = backend.forward_batch(model, batch, training=True)
        loss, parts = backend.compute_loss(found, batch, model, {}, {})
        loss.backward()
    assert set(parts) == {"predictive", "domain_aux", "task_aux"}
    for name, value in parts.items():
        assert not value.requires_grad
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    torch.testing.assert_close(loss, expected["loss"], rtol=0, atol=0)
    for left, right in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-5, atol=1e-8)

    if schema["dataset"] == "movielens":
        # Real d0 rows exercise the source's empty-task term without a synthetic label.
        keep = batch.domain == 0
        assert keep.any()
        d0 = Batch(batch.x[keep], batch.y[keep], batch.domain[keep],
                   batch.row_id[keep], batch.valid_mask[keep])
        model.eval()
        reference.eval()
        with torch.inference_mode():
            expected = reference.objective(d0.x, d0.y, d0.valid_mask)
            output = backend.forward_batch(model, d0, training=True)
            loss, _ = backend.compute_loss(output, d0, model, {}, {})
        torch.testing.assert_close(loss, expected["loss"], rtol=0, atol=0)


@pytest.mark.parametrize("baseline_id", ("S2_M3_WD", "A2_HG_SHADOW_EMA", "S2_HG_WD1E5_MS"))
def test_locked_archive(baseline_id):
    archive = baseline_reuse.load_locked(baseline_id)
    assert archive["available"], archive
    assert tuple(archive["records"]) == tuple(archive["provenance"]) == SEEDS
    for seed in SEEDS:
        rows = archive["records"][seed]
        provenance = archive["provenance"][seed]
        selected = select_online(rows)
        assert len(rows) == 50 and selected == provenance["legacy_selection"]["online"]["epoch"]
        assert provenance["test_access_count"] == 0
        assert "d2t1_auc" in rows[selected - 1]["ema"]
        assert rows[selected - 1]["online"]["macro_auc"] == provenance["legacy_selection"]["online"]["macro_auc"]
    if baseline_id != "A2_HG_SHADOW_EMA":
        assert archive["supplied_fast_mean_matches"]


def test_archive_rejects_digest_mismatch(tmp_path, monkeypatch):
    baseline_id = "S2_M3_WD"
    lock = json.loads(baseline_reuse._LOCK_PATH.read_text())
    lock["archives"][baseline_id]["runs"]["2022"]["validation_epochs.csv"] = "0" * 64
    path = tmp_path / "baseline_lock.json"
    path.write_text(json.dumps(lock))
    monkeypatch.setattr(baseline_reuse, "_LOCK_PATH", path)
    result = baseline_reuse.load_locked(baseline_id)
    assert not result["available"]
    assert result["reason"] == "ARCHIVE_VALIDATION_FAILED"
    assert result["seed"] == 2022 and "SHA-256 mismatch" in result["details"]
