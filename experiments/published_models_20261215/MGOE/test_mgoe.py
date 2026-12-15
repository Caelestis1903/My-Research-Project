"""Focused CPU checks for graph math, alignment, model gradients, and RAM restore."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse
from torch.nn import functional as F

from experiments.published_models_20261215.data import Batch
from experiments.published_models_20261215.MGOE import (
    CONFIG, build_model, graph_source_identity, prepare_graph_keys,
)
from experiments.published_models_20261215.MGOE.graph import (
    align_clusters, build_snapshots, gram_diagonal, gram_distances, gram_squared,
    implicit_kmeans, macro_weights, merged_graph, recent_neighbors, weighted_members,
)
from experiments.published_models_20261215.MGOE.graph_keys import KR_FILES, KR_PROJECTION
from experiments.published_models_20261215.MGOE.model import NeighborAttention, product_logits


def test_graph_equations_and_history_visibility():
    labels = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 0], [0, 1]])
    user = np.array([0, 0, 0, 1, 1, 1])
    item = np.array([0, 0, 0, 0, 1, 1])
    graph = merged_graph(user, item, labels, (2, 2))
    np.testing.assert_array_equal(graph.toarray(), [[3, 0], [1, 2]])
    np.testing.assert_array_equal((graph @ graph.T).toarray(), [[9, 3], [3, 5]])
    np.testing.assert_array_equal((graph @ graph.T @ graph).toarray(), [[30, 6], [14, 10]])
    expected = np.power([4, 1], 1 / 1.3)
    np.testing.assert_allclose(macro_weights(graph.toarray(), [0, 1])[0],
                               expected / expected.sum())
    np.testing.assert_array_equal(recent_neighbors(user, item + 1, 2)[1, :4], [1, 2, 2, 0])
    remapped, proof = align_clusters(np.array([0, 1, 1]), np.arange(3), np.array([3, 7, 7]))
    np.testing.assert_array_equal(remapped, [3, 7, 7])
    assert proof["common_entities"] == 3

    rows = np.arange(20)
    times = rows.copy()
    times[2] = times[1]
    current_labels = np.column_stack((rows % 2, rows % 3 == 0))
    other_labels = current_labels.copy()
    other_labels[3] = 1 - other_labels[3]
    graph_a, receipt = build_snapshots(rows, rows % 3, rows % 4, times, current_labels)
    graph_b, _ = build_snapshots(rows, rows % 3, rows % 4, times, other_labels)
    assert graph_a["train_versions"][1] == graph_a["train_versions"][2] == 0
    assert graph_a["train_versions"][3] == 1
    assert receipt["versions"][1]["rows"] == 3
    for field in ("u_1", "i_2", "u_recent", "i_recent", "frequencies"):
        np.testing.assert_array_equal(graph_a[field][1], graph_b[field][1])
    assert not np.array_equal(graph_a["frequencies"][-1], graph_b["frequencies"][-1])


def test_implicit_gram_distances_and_weighted_center_update():
    s = sparse.csr_matrix(np.array([[3, 0, 1], [2, 0, 1], [0, 2, 0], [0, 3, 0]],
                                   dtype=np.float64))
    gram = (s @ s.T).toarray()
    sample_weights = np.array([2.0, 0.5, 1.0, 2.0])
    labels = np.array([0, 0, 1, 1])
    members = weighted_members(labels, sample_weights, 2, np.zeros((4, 2)))
    centers = members.T @ gram
    expected = np.square(gram[:, None, :] - centers[None, :, :]).sum(axis=2)
    squared = gram_squared(s, s.T.tocsr(), members)
    diagonal = gram_diagonal(s, s.T.tocsr())
    np.testing.assert_allclose(gram_distances(diagonal, members, squared), expected, atol=1e-12)
    found, _ = implicit_kmeans(s, sample_weights, 2)
    np.testing.assert_array_equal(found[:, None] == found[None, :],
                                  labels[:, None] == labels[None, :])


def test_macro_projection_and_stable_correction():
    torch.manual_seed(99)
    attention = NeighborAttention(3)
    centers, neighbors = torch.randn(5, 3), torch.randn(4, 3)
    weights = torch.rand(5, 4)
    valid = torch.tensor([[1, 1, 0, 1]] * 4 + [[0, 0, 0, 0]], dtype=torch.bool)
    found, other = attention.macro(centers, neighbors, valid, (weights, weights * 2))
    expected = []
    for center, mask, structure in zip(centers, valid, weights):
        q, k, v = attention.query(neighbors[mask]), attention.key(center), attention.value(neighbors[mask])
        scores = (q @ k * attention.scale).softmax(0)
        expected.append((scores.mul(structure[mask])[:, None] * v).sum(dim=0))
    torch.testing.assert_close(found, torch.stack(expected))
    torch.testing.assert_close(other, 2 * found)
    base, correction = torch.tensor([-100.0, 0.0, 100.0]), torch.tensor([0.0, 10.0, 100.0])
    logits = product_logits(base, correction)
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits.sigmoid(), base.sigmoid() * correction.sigmoid())


def test_model_gradients_tail_cold_start_and_ram_restore(tmp_path):
    torch.manual_seed(20)
    rows = torch.arange(60)
    y = torch.stack(((rows % 3) != 0, (rows % 7) < 3), dim=1).float()
    x = {"__graph_user": 40 + rows % 7, "__graph_item": 20 + rows % 5,
         "__graph_time": 100 + rows}
    batch = Batch(x, y, torch.zeros_like(rows), rows)
    config = dict(CONFIG, dataset="movielens", data_identity={"fixture": True},
                  cache_dir=str(tmp_path), route_id=0)
    model = build_model({}, num_domains=1, num_tasks=2, config=config, train_data=batch)
    same_graph = build_model({}, num_domains=1, num_tasks=2, config=config, train_data=batch)
    assert not model.graph_receipt["cache_hit"] and same_graph.graph_receipt["cache_hit"]
    assert model.graph_receipt["cache_key"] == same_graph.graph_receipt["cache_key"]

    attention = model.user_attention[0]
    projections = [attention.query.weight, attention.key.weight, attention.value.weight]
    initial_projections = [weight.detach().clone() for weight in projections]
    initial_cascade = model.cascade.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-5)
    first, last = torch.randn(12, 140), torch.randn(12, 140)
    fused_first, _, _ = model.fusion(first, last)
    specific = model.fusion.experts[0].weight
    gradient = torch.autograd.grad(fused_first.square().mean(), specific)[0]
    assert gradient[:4].abs().sum() > 0 and gradient[8].abs().sum() > 0
    assert torch.count_nonzero(gradient[4:8]) == 0
    expert_values = model.fusion.experts(
        torch.cat((first.expand(4, -1, -1), last.expand(5, -1, -1)))
    )
    weights = model.fusion.gates(torch.stack((first + last, 2 * last, last))).softmax(-1)
    torch.testing.assert_close(fused_first, (weights[0].T.unsqueeze(-1) * expert_values).sum(0))
    trial = model.fusion.experts[0]
    probe = torch.rand(9, 12, 140)
    slow = torch.stack([F.linear(probe[k], trial.weight[k], trial.bias[k, 0])
                        for k in range(9)])
    torch.testing.assert_close(trial(probe), slow)

    predictions = model(batch)
    assert predictions.shape == (60, 2) and torch.isfinite(predictions).all()
    bce = F.binary_cross_entropy_with_logits(predictions, y, reduction="sum")
    gradients = torch.autograd.grad(
        bce, [*projections, model.cascade], retain_graph=True
    )
    assert all(gradient.abs().sum() > 0 for gradient in gradients)
    model.training_loss(batch, predictions, epoch=1, batch_index=0)["loss"].backward()
    optimizer.step()
    assert all(not torch.equal(weight, initial)
               for weight, initial in zip(projections, initial_projections))
    assert not torch.equal(model.cascade, initial_cascade)
    optimizer.zero_grad()
    cold = Batch({key: torch.tensor([999]) for key in x}, None, torch.tensor([0]), torch.tensor([90]))
    model.eval()
    with torch.no_grad():
        before = model(cold)
        assert model.graph_coverage(cold)["cold_user"] == model.graph_coverage(cold)["cold_item"] == 1
    assert torch.isfinite(before).all()
    checkpoint = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
    assert "frequencies" not in checkpoint[0]
    model.train()
    model.training_loss(batch, model(batch), epoch=2, batch_index=0)["loss"].backward()
    optimizer.step()
    model.load_state_dict(checkpoint[0])
    optimizer.load_state_dict(checkpoint[1])
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(cold), before, rtol=0, atol=0)


def test_verified_role_identity_preserves_all_projected_fields(tmp_path):
    raws = tmp_path / "raw"
    raws.mkdir()
    rows = [
        (1, 8, 1, 20220408, 20, 1, 0),
        (2, 9, 4, 20220408, 10, 0, 1),
        (1, 8, 0, 20220408, 20, 1, 1),
        (2, 8, 1, 20220408, 30, 0, 0),
        (1, 8, 3, 20220408, 40, 0, 0),
    ]
    columns = ["user_id", "video_id", "tab", "date", "time_ms", "is_click", "long_view"]
    for name, part in zip(KR_FILES, (rows[:2], rows[2:4], rows[4:])):
        pd.DataFrame(part, columns=columns).to_csv(raws / name, index=False)
    user_columns = list(KR_PROJECTION[1:26])
    video_columns = list(KR_PROJECTION[26:-3])
    pd.DataFrame({"user_id": [1, 2], **{k: [4, 5] for k in user_columns}}).to_csv(
        raws / KR_FILES[3], index=False
    )
    pd.DataFrame({"video_id": [8, 9], **{k: [6, 7] for k in video_columns}}).to_csv(
        raws / KR_FILES[4], index=False
    )
    pd.DataFrame({"video_id": [8, 9], "counts": [10, 11]}).to_csv(raws / KR_FILES[5], index=False)
    projected = []
    for u, i, tab, _, _, first, last in (rows[1], rows[0], rows[2], rows[3]):
        projected.append([tab, *([u + 3] * len(user_columns)), *([i - 2] * len(video_columns)),
                          i + 2, first, last])
    processed = tmp_path / "processed.csv"
    table = pd.DataFrame(projected, columns=KR_PROJECTION)
    table.to_csv(processed, index=False)
    args = dict(dataset="kuairand", data_path=processed, cache_dir=tmp_path / "cache",
                split_rows={"train": np.array([0, 1]), "validation": np.array([2])},
                graph_source=raws)
    keys, receipt = prepare_graph_keys(**args)
    _, cached = prepare_graph_keys(**args)
    assert graph_source_identity(receipt) == graph_source_identity(cached)
    assert not receipt["cache_hit"] and cached["cache_hit"]
    np.testing.assert_array_equal(keys["train"]["__graph_user"], [2, 1])
    np.testing.assert_array_equal(keys["train"]["__graph_item"], [9, 8])
    assert int(keys["validation"]["__graph_time"][0]) == 20
    assert receipt["roles"]["validation"]["projection_columns"] == 36
    table.loc[2, "server_height"] = -50
    table.to_csv(processed, index=False)
    with pytest.raises(ValueError, match="row 2, server_height"):
        prepare_graph_keys(**args)
