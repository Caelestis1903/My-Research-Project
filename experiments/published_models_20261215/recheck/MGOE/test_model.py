"""CPU checks for the three MGOE changes and selected Validation diagnostics."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.published_models_20261215.data import Batch, Packed
from experiments.published_models_20261215.MGOE.graph import build_snapshots
from experiments.published_models_20261215.MGOE.model import MGOE as OriginalMGOE
from experiments.published_models_20261215.recheck.MGOE import CONFIG, build_model, validation_diagnostics
from experiments.published_models_20261215.recheck.MGOE.model import MGOE
from experiments.published_models_20261215.recheck.run import resolve_group, source_record
from experiments.published_models_20261215.runner import evaluate


CPU = torch.device("cpu")


def fixture(domain=0):
    rows = torch.arange(60)
    times = 1000 + rows
    times[18] = times[17]
    users = 100 + rows % 7
    items = 200 + (rows + rows // 7) % 5
    y = torch.stack((rows % 3 != 0, rows % 7 < 3), dim=1).float()
    return Batch(dict(__graph_user=users, __graph_item=items, __graph_time=times),
                 y, torch.full_like(rows, domain), rows)


def graph(batch):
    return build_snapshots(batch.rows.numpy(), *(x.numpy() for x in batch.x.values()), batch.y.numpy())


def config(scale="normalized", lookup="entity", penalty=1e-5):
    return {**CONFIG, "architecture": {**CONFIG["architecture"], "explicit_l2": penalty},
            "attention_scale": scale, "cold_user_embedding": lookup}


def test_candidate_matrix_and_dependencies():
    expected = {
        "movielens": [("source_scale", "source_count", "entity", 1e-5),
                      ("source_scale_cold", "source_count", "snapshot_oov", 1e-5),
                      ("cold_only", "normalized", "snapshot_oov", 1e-5)],
        "kuairand": [("source_scale", "source_count", "entity", 1e-5),
                     ("source_scale_l2", "source_count", "entity", 5e-5),
                     ("l2_only", "normalized", "entity", 5e-5)],
    }
    for dataset, items in expected.items():
        original, candidates, modules = resolve_group("MGOE", dataset)
        _, receipt = source_record(original, candidates, modules)
        assert {path.rsplit("/", 1)[-1] for path in receipt["files"] if "/recheck/MGOE/" in path} == {
            "__init__.py", "model.py", "diagnostics.py",
        }
        for trial, (key, scale, lookup, penalty) in zip(candidates, items, strict=True):
            assert (trial["id"], trial["lr"], trial["routing"]) == (key, 0.005, "mtl")
            settings = trial["config"]
            assert [settings[k] for k in ("batch_size", "min_epochs", "max_epochs", "patience")] == [1024, 4, 10, 5]
            assert settings["attention_scale"] == scale and settings["cold_user_embedding"] == lookup
            assert settings["architecture"] == config(scale, lookup, penalty)["architecture"]
            assert settings["adam_weight_decay"] == 1e-5


def test_original_logits_loss_adam_and_l2():
    batch = fixture()
    arrays, receipt = graph(batch)
    torch.manual_seed(2022)
    original = OriginalMGOE(arrays, receipt, CONFIG["architecture"])
    torch.manual_seed(2022)
    base = MGOE(arrays, receipt, config())
    stronger = MGOE(arrays, receipt, config(penalty=5e-5))
    stronger.load_state_dict(base.state_dict())
    torch.testing.assert_close(original.state_dict(), base.state_dict(), atol=0, rtol=0)
    logits = [model(batch) for model in (original, base, stronger)]
    torch.testing.assert_close(logits[0], logits[1], atol=0, rtol=0)
    losses = [model.training_loss(batch, output, epoch=1, batch_index=0)
              for model, output in zip((original, base, stronger), logits)]
    torch.testing.assert_close(losses[0], losses[1], atol=0, rtol=0)
    torch.testing.assert_close(losses[2]["l2"], 5 * losses[1]["l2"])
    for task in range(2):
        torch.testing.assert_close(losses[2][f"bce_task{task}"], losses[1][f"bce_task{task}"])
    for model, parts in zip((original, base), losses[:2]):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-5)
        parts["loss"].backward()
        optimizer.step()
    torch.testing.assert_close(original.state_dict(), base.state_dict(), atol=0, rtol=0)


def test_count_scaled_aggregation():
    batch = fixture()
    arrays, receipt = graph(batch)
    torch.manual_seed(13)
    model = MGOE(arrays, receipt, config("source_count"))
    attention = model.user_attention[0]
    centers = torch.randn(4, model.dim)
    neighbors = torch.randn(4, model.dim)
    history = neighbors.expand(4, -1, -1).clone()
    history[:, 2] = history[:, 1]
    valid = torch.tensor([[True, True, True, False], [False, False, True, False],
                          [False, False, False, False], [True, True, True, True]])
    structure = torch.rand(4, 4)
    for uniform in (False, True):
        if uniform:
            with torch.no_grad():
                attention.query.weight.zero_()
        for scaled in (False, True):
            model.source_count = scaled
            macro, = model.macro(attention, centers, neighbors, valid, (structure,))
            recent = model.history(attention, centers, history, valid)
            for i, center in enumerate(centers):
                for inputs, weights, found in ((neighbors, structure[i], macro), (history[i], torch.ones(4), recent)):
                    keep = valid[i]
                    active = inputs[keep]
                    values = attention.value(active) * weights[keep, None]
                    coefficient = (attention.query(active) @ attention.key(center) * attention.scale).softmax(0)
                    count = int(keep.sum())
                    if scaled:
                        coefficient = coefficient * count
                    torch.testing.assert_close(found[i], (coefficient[:, None] * values).sum(0))
                    if uniform and scaled:
                        torch.testing.assert_close(found[i], values.sum(0))


def test_train_snapshot_leakage_cold_gradients_and_cascade():
    batch = fixture()
    arrays, receipt = graph(batch)
    torch.manual_seed(2022)
    model = MGOE(arrays, receipt, config("source_count", "snapshot_oov"))
    user, item, version = model.batch_keys(batch)
    prior_last = [receipt["versions"][v]["last_event_time"] for v in version.tolist()]
    assert all(last is None or last < t for last, t in zip(prior_last, batch.x["__graph_time"].tolist()))
    assert version[17] == version[18]
    tied = version[17].item()
    for task in range(2):
        changed = batch.y.clone()
        changed[17, task] = 1 - changed[17, task]
        altered, _ = graph(Batch(batch.x, changed, batch.domain, batch.rows))
        for key in arrays.keys() - {"u_vocab", "i_vocab", "train_rows", "train_versions"}:
            np.testing.assert_array_equal(arrays[key][tied], altered[key][tied])
        assert not np.array_equal(arrays["frequencies"][-1], altered["frequencies"][-1])
        second = MGOE(altered, receipt, config("source_count", "snapshot_oov"))
        second.load_state_dict(model.state_dict())
        tied_batch = Batch({key: x[17:19] for key, x in batch.x.items()}, None, batch.domain[17:19], batch.rows[17:19])
        torch.testing.assert_close(model(tied_batch), second(tied_batch), atol=0, rtol=0)

    seen = model.u_seen[version, user]
    oov = len(model.u_vocab) + 1
    assert seen.any() and (~seen).any()
    assert (model.micro_user_ids(user, version)[~seen] == oov).all()
    torch.testing.assert_close(model.micro_user_ids(user, version)[seen], user[seen])
    logits, base, reported_seen, frequency = model(batch, diagnostics=True)
    torch.testing.assert_close(reported_seen, seen)
    torch.testing.assert_close(frequency, model.correction_count(user, item, version))
    fixed = torch.stack((torch.full_like(base[:, 0], 10), frequency.to(base.dtype)), dim=1)
    torch.testing.assert_close(logits.sigmoid(), base.sigmoid() * fixed.sigmoid())
    assert torch.all(logits[frequency == 0, 1].sigmoid() <= 0.5)
    assert (seen & frequency.eq(0)).any()
    assert frequency.gt(0).any()

    bce = F.binary_cross_entropy_with_logits(logits, batch.y, reduction="none").mean(0)
    projections = [layer.weight for side in (model.user_attention, model.item_attention)
                   for layer in (side[0].query, side[0].key, side[0].value)]
    gradients = torch.autograd.grad(bce.sum(), [*projections, model.cascade], retain_graph=True)
    assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients)
    for task in range(2):
        user_grad, macro_grad, expert_grad, gate_grad = torch.autograd.grad(bce[task], [
            model.user_embed.weight, model.u_macro_embed.weight, model.fusion.experts[0].weight,
            model.fusion.gates[0].weight,
        ], retain_graph=True)
        assert all(torch.isfinite(grad).all() for grad in (user_grad, macro_grad, expert_grad, gate_grad))
        assert user_grad[oov].abs().sum() > 0 and macro_grad.abs().sum() > 0
        assert expert_grad[-1].abs().sum() > 0 and gate_grad[task].abs().sum() > 0
    assert torch.autograd.grad(bce[1], model.towers[0][-1].weight)[0].abs().sum() > 0

    first, last, _ = model.fusion(torch.rand(10, 140), torch.rand(10, 140))
    weights = model.fusion.experts[0].weight
    assert torch.autograd.grad(first.square().mean(), weights, retain_graph=True)[0][4:8].count_nonzero() == 0
    assert torch.autograd.grad(last.square().mean(), weights)[0][:4].count_nonzero() == 0
    model.snapshot_oov = False
    bce = F.binary_cross_entropy_with_logits(model(batch), batch.y)
    assert torch.autograd.grad(bce, model.user_embed.weight)[0][oov].count_nonzero() == 0


def test_selected_diagnostics_use_original_batches_and_label_free_predictions(tmp_path):
    trains = [fixture(domain) for domain in range(3)]
    members = []
    states = []
    for domain, train in enumerate(trains):
        settings = dict(config("source_count", "snapshot_oov"), dataset="movielens", route_id=domain,
                        data_identity={"fixture": True}, cache_dir=str(tmp_path))
        model = build_model({}, num_domains=1, num_tasks=2, config=settings, train_data=train)
        cached = build_model({}, num_domains=1, num_tasks=2, config=settings, train_data=train)
        assert cached.graph_receipt["cache_hit"]
        assert model.graph_receipt["cache_key"] == cached.graph_receipt["cache_key"]
        torch.testing.assert_close(model.frequencies, cached.frequencies)
        torch.testing.assert_close(model.i_cluster, cached.i_cluster)
        states.append(deepcopy(model.state_dict()))
        with torch.no_grad():
            model.towers[0][-1].bias.add_(1)
        members.append(SimpleNamespace(route=domain, domain=domain, task=None, model=model,
                                       positions=lambda data, d=domain: torch.where(data.domain == d)[0]))

    specs = dict(columns=["domain"], dense_columns=[], domain_column="domain")
    graph_keys = list(trains[0].x)
    x = np.repeat(np.arange(3), 60)[:, None]
    train = Packed(specs, (x, torch.cat([batch.y for batch in trains]).numpy(), np.arange(180)),
                   {key: torch.cat([batch.x[key] for batch in trains]).numpy() for key in graph_keys})
    val_y = np.tile([[1., 0.], [0., 1.], [0., 0.]], (3, 1))
    validation = Packed(specs, (np.repeat(np.arange(3), 3)[:, None], val_y, np.arange(180, 189)),
                        dict(__graph_user=np.tile([100, 101, 999], 3), __graph_item=np.tile([200, 201, 999], 3),
                             __graph_time=np.tile([1059, 1060, 1061], 3)))
    diagnostics = validation_diagnostics(members, states, train, validation, batch_size=2, device=CPU)
    assert json.dumps(diagnostics, allow_nan=False)
    assert all(m["forwards"] == 2 for m in diagnostics["cost"]["members"])
    assert all(b == {"last_train_time": 1059, "before": 0, "tied": 1, "after": 2}
               for b in diagnostics["time_boundary"].values())
    scores, _ = evaluate(members, validation, 2, CPU)
    for domain, member in enumerate(members):
        torch.testing.assert_close(member.model.state_dict(), states[domain], atol=0, rtol=0)
        for task in range(2):
            groups = diagnostics["domains"][f"d{domain}"][f"task{task}"]["users"]
            assert [groups[key]["n"] for key in ("seen", "cold")] == [2, 1]
            assert groups["cold"]["auc"] is None
            np.testing.assert_allclose(sum(group["n"] * group["logloss"] for group in groups.values()) / 3,
                                       scores[f"d{domain}t{task}_logloss"])

    validation.y = 1 - validation.y
    again = validation_diagnostics(members, states, train, validation, batch_size=2, device=CPU)
    for domain, tasks in diagnostics["domains"].items():
        for task, entry in tasks.items():
            for key, group in entry["users"].items():
                other = again["domains"][domain][task]["users"][key]
                assert group["mean_probability"] == other["mean_probability"]
                assert group["positive"] == other["negative"]
