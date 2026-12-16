"""CPU implementation fixtures for EXP088 PLE+SDSP."""

from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from research_report.published_models_20261215 import tables

from experiments.published_models_20261215 import runner
from experiments.published_models_20261215.data import Packed, exp068, file_lock, read_json
from experiments.published_models_20261215.SDSP import model, native, train


CPU = torch.device("cpu")
FEATURES = dict(
    columns=["domain_indicator", *model.MOVIELENS_SPARSE, "age"],
    sparse_columns=["domain_indicator", *model.MOVIELENS_SPARSE], dense_columns=["age"],
    domain_column="domain_indicator",
    vocab_sizes=dict(domain_indicator=3, **{name: 7 for name in model.MOVIELENS_SPARSE}),
)


def arrays(counts, first_id):
    domain = np.repeat(np.arange(3), counts)
    numbers = np.arange(len(domain))
    features = np.column_stack([domain, *((numbers + i) % 7 for i in range(6)), numbers / 100])
    labels = np.column_stack([numbers % 2, (numbers // 2 + domain) % 2]).astype(np.float32)
    return features.astype(np.float32), labels, numbers.astype(np.int64) + first_id


def tiny_config():
    return dict(train.config_for("movielens"), batch_size=6, max_epochs=9)


def fake_population(counts):
    return SimpleNamespace(features=FEATURES, identity={"train_domain_counts": list(counts)},
                           manifest={"dataset": "movielens"})


def test_native_predictor_and_full_prototypes():
    torch.manual_seed(3)
    cfg = tiny_config()
    data = Packed(FEATURES, arrays((4, 4, 4), 0))
    batch = data.batch(torch.tensor([8, 0, 4, 3, 7, 10]), CPU, task=0)
    member = model.build_model(FEATURES, num_domains=3, num_tasks=1,
                               config=dict(cfg, dataset="movielens",
                                           data_identity={"train_domain_counts": [4, 4, 4]}),
                               train_data=data.batch(slice(None), CPU, task=0))
    assert list(member.embeddings) == list(model.MOVIELENS_SPARSE)
    assert all(table.padding_idx is None for table in member.embeddings.values())
    embedded = torch.cat([table(batch.x[name]) for name, table in member.embeddings.items()]
                         + [batch.x["age"][:, None]], dim=1)
    masks = ([[0, 1, 2]] * 3, [[0, 2], [1], [0, 1, 2]])
    for mask in masks:
        member.set_mask(mask)
        expected = torch.zeros_like(batch.y)
        reconstruction = 0
        expected_prototypes = []
        domain_outputs = list(member.domain_outputs(batch.x))
        for domain in range(3):
            experts = [*list(member.private)[domain * 2:domain * 2 + 2], *member.shared]
            values = torch.cat([F.relu(item(embedded)).unsqueeze(1) for item in experts], dim=1)
            weights = F.softmax(member.gates[domain](embedded), dim=1)
            if len(mask[domain]) < 3:
                excluded = [2 + source for source in range(3) if source not in mask[domain]]
                bias = torch.zeros_like(weights)
                bias[:, excluded] = -torch.inf
                weights = F.softmax(weights + bias, dim=1)
            hidden = torch.sum(values * weights.unsqueeze(-1), dim=1)
            torch.testing.assert_close(hidden, domain_outputs[domain])
            rows = batch.domain == domain
            expected[rows] = member.towers[domain](hidden)[rows].sigmoid()
            observed = hidden[rows].detach()
            latent = member.encoders[domain](observed.T).relu()
            decoded = member.decoders[domain](latent).relu().T
            expected_prototypes.append(latent.T)
            reconstruction += torch.norm(decoded - observed, p=2)
        loss, bce, observed_error, prototypes = member.training_objective(batch, cfg["prototype_weight"])
        torch.testing.assert_close(member(batch).sigmoid(), expected)
        torch.testing.assert_close(bce, F.binary_cross_entropy(expected, batch.y))
        torch.testing.assert_close(observed_error, reconstruction)
        torch.testing.assert_close(loss, bce + 0.0001 * reconstruction)
        for prototype, expected_prototype in zip(prototypes, expected_prototypes):
            torch.testing.assert_close(prototype, expected_prototype)
    observed_error.backward()
    assert all(parameter.grad is None for module in (member.private, member.shared, member.gates,
                                                       member.towers, member.embeddings)
               for parameter in module.parameters())
    assert any(parameter.grad is not None and parameter.grad.count_nonzero()
               for parameter in [*member.encoders.parameters(), *member.decoders.parameters()])
    old = member.towers[0][-1].bias.detach().clone()
    optimizer = torch.optim.Adam(member.parameters(), lr=0.01, weight_decay=1e-5)
    optimizer.zero_grad(set_to_none=True)
    F.binary_cross_entropy(member(batch).sigmoid(), batch.y).backward()
    optimizer.step()
    assert not torch.equal(member.towers[0][-1].bias, old)


def test_latent_tail_and_directed_geometry():
    torch.manual_seed(4)
    member = model.PLESDSP(("f",), (), {"f": 4}, (4, 3, 2))
    base = deepcopy(member)
    observed = torch.rand(1, 16, requires_grad=True)
    native_proto, native_decoded = member.reconstruct(0, observed)
    padded = F.pad(observed.detach().T, (0, 3))
    reference_proto = base.encoders[0](padded).relu()
    reference_decoded = base.decoders[0](reference_proto).relu().T[:1]
    torch.testing.assert_close(native_proto, reference_proto.T)
    torch.testing.assert_close(native_decoded, reference_decoded)
    torch.norm(native_decoded - observed.detach()).backward()
    torch.norm(reference_decoded - observed.detach()).backward()
    assert observed.grad is None
    for observed_param, reference_param in zip(member.parameters(), base.parameters()):
        if observed_param.grad is not None:
            torch.testing.assert_close(observed_param.grad, reference_param.grad)

    prototypes = (torch.zeros(10, 16), torch.ones(10, 16), torch.randn(10, 16))
    observed_distances = model.directed_distances(prototypes)
    expected = [[0.0] * 3 for _ in range(3)]
    distance = torch.nn.PairwiseDistance(p=2, eps=1e-6)
    for target in range(3):
        for source in range(3):
            if source != target:
                expected[target][source] = (sum(min(distance(first, second)
                    for second in prototypes[source]) for first in prototypes[target]) / 10).item()
    np.testing.assert_allclose(observed_distances, expected, rtol=1e-6, atol=1e-8)
    assert observed_distances[0][1] != observed_distances[1][0]
    assert model.nearest_domains([0.0, 0.5, 0.5], 1) == [0, 1, 2]


@pytest.mark.parametrize("counts,widths", [((4, 4, 4), (2, 2, 2)),
                                          ((14, 3, 5), (3, 2, 2)),
                                          ((5, 4, 4), (2, 2, 2))])
def test_source_sampler_and_tail(counts, widths):
    data = Packed(FEATURES, arrays(counts, 100))
    batches = native.QuotaSampler(data.domain, widths)
    source_queue = [np.where(data.domain.numpy() == domain)[0].tolist() for domain in range(3)]
    source_rng = np.random.RandomState(2024)
    np.random.seed(2024)
    for _ in range(2):
        for queue in source_queue:
            source_rng.shuffle(queue)
        reference = []
        for i in range(batches.full_batches):
            full = [row for queue, width in zip(source_queue, widths)
                    for row in queue[i * width:(i + 1) * width]]
            source_rng.shuffle(full)
            reference.append(full)
        actual = list(batches)
        assert [positions.tolist() for positions in actual[:len(reference)]] == reference
        residual = actual[len(reference):]
        assert [torch.bincount(data.domain[rows], minlength=3).tolist()
                for rows in residual] == batches.residual_counts
        for i, positions in enumerate(residual, start=len(reference)):
            assert positions.tolist() == [row for queue, width in zip(source_queue, widths)
                                          for row in queue[i * width:(i + 1) * width]]
        order = torch.cat(actual)
        assert sorted(order.tolist()) == list(range(sum(counts)))
        for task in range(2):
            selected = data.batch(order, CPU, task=task)
            torch.testing.assert_close(selected.y[:, 0], data.y[order, task])
            torch.testing.assert_close(selected.rows, data.rows[order])
        assert exp068.equal(np.random.get_state(), source_rng.get_state())


def test_frozen_quota_identities():
    protocol = exp068.load_protocol()
    expected = {
        "movielens": ((798, 1631, 1667), 195, [[339, 554, 554]]),
        "kuairand": ((353, 3560, 183), 488, [[353, 3560, 148], [165, 3058, 0]]),
    }
    for name, (widths, full, tail) in expected.items():
        counts = protocol["datasets"][name]["source"]["train_domain_counts"]
        domain = torch.from_numpy(np.repeat(np.arange(3), counts))
        assert model.quota_widths(counts, 4096) == list(widths)
        sampler = native.QuotaSampler(domain, widths)
        assert sampler.full_batches == full and sampler.residual_counts == tail


class ScriptedRNG:
    def __init__(self, draws, actions):
        self.draws = iter(draws)
        self.actions = iter(actions)

    def random(self):
        return next(self.draws)

    def randint(self, low, high):
        assert (low, high) == (0, 2)
        return next(self.actions)


def test_search_cadence_ties_and_task_isolation():
    selector = native.Selector(tiny_config())
    other_task = native.Selector(tiny_config())
    mask = [[0, 1, 2] for _ in range(3)]
    distances = [[0, 0.5, 0.5], [0.7, 0, 0.2], [0.1, 0.2, 0]]
    rng = ScriptedRNG([0.01, 0.95, 0.02, 0.82, 0.02, 0.03, 0.99, 0.99, 0.99],
                      [1, 0, 0, 0])
    sequence = [
        [0.4, 0.6, 0.7], [0.8, 0.4, 0.6], [0.7, 0.7, 0.65], [0.72, 0.78, 0.62],
        [0.8, 0.78, 0.61], [0.81, 0.7, 0.6], [0.75, 0.8, 0.7],
        [0.8, 0.8, 0.7], [0.81, 0.7, 0.65],
    ]
    for epoch, rewards in enumerate(sequence, 1):
        proposal, decision = selector.observe(epoch, rewards, mask, distances, rng)
        if epoch in {5, 7, 9}:
            assert decision["window_epochs"] == {5: [1, 5], 7: [6, 7], 9: [8, 9]}[epoch]
            assert not selector.window
            assert decision["epsilon_after"] == pytest.approx(0.9 ** ((epoch - 3) // 2))
            mask = proposal
        else:
            assert (proposal, decision) == (None, None)
        if epoch == 5:
            assert decision["window_max_auc"] == [0.8, 0.78, 0.7]
            assert [action["branch"] for action in decision["actions"]] == ["explore", "exploit", "explore"]
            assert decision["actions"][0]["requested_count"] == 1
            assert decision["actions"][0]["realized_state"] == 2
            assert mask == [[0, 1, 2], [0, 1, 2], [2]]
        if epoch == 7:
            assert decision["actions"][0]["branch"] == "exploit"
            assert mask == [[0, 1, 2], [1], [2]]
        if epoch == 9:
            assert decision["before"]["states"][2] == decision["after"]["states"][2]
            assert decision["actions"][1]["realized_state"] == 0
            assert selector.scores[1] == [0.8, None, 0.8]
    assert other_task.epsilon == 1.0 and other_task.window == []
    assert other_task.scores == [[None, None, None]] * 3
    assert distances[0][1] != distances[1][0]


def test_scoring_mask_resume_and_last_full_provenance(tmp_path, monkeypatch):
    cfg = tiny_config()
    counts = (5, 4, 4)
    data = Packed(FEATURES, arrays(counts, 100))
    def fresh():
        return native.build_members(cfg, fake_population(counts), data, 2022, 0.01, CPU, tmp_path)

    first, second = fresh()
    assert {id(p) for p in first.model.parameters()}.isdisjoint(id(p) for p in second.model.parameters())
    checked = []
    training_objective = first.model.training_objective

    def capture(batch, weight):
        result = training_objective(batch, weight)
        checked.append((batch.rows.clone(), runner.exp068.cpu_copy(result[-1])))
        return result

    monkeypatch.setattr(first.model, "training_objective", capture)
    tracker = runner.Selection()
    for epoch in range(1, 6):
        checked.clear()
        activity = native.train_epoch(first, data, cfg, CPU, epoch)
        native.train_epoch(second, data, cfg, CPU, epoch)
        scores = {f"d{d}t{t}_auc": 0.5 + 0.02 * t + 0.01 * epoch for d in range(3) for t in range(2)}
        scores["macro_auc"] = 0.5 + 0.01 * epoch
        provenance, _ = native.after_validation(first, scores, CPU)
        native.after_validation(second, scores, CPU)
        tracker.update(epoch, scores, [first, second])
        assert activity["effective_lr"] == 0.01 == second.optimizer.param_groups[0]["lr"]
        assert activity["residual_domain_counts"] == [[1, 0, 0]]
        assert activity["optimizer_calls"] == 3 and activity["rows"] == 13
        assert len(checked[-1][0]) == 1 and checked[-1][1][1] is None
        geometry = provenance["last_full_batch"]
        source_rows, source_prototype = checked[geometry["batch_index"] - 1]
        assert geometry["batch_index"] == 2
        assert geometry["pre_update_optimizer_step"] == 3 * (epoch - 1) + 1
        assert geometry["row_id_hash"] == hashlib.sha256(source_rows.numpy().tobytes()).hexdigest()
        assert geometry["prototype_hash"] == exp068.state_digest(source_prototype)
        assert first.model.mask_sets() == [[0, 1, 2]] * 3

    assert first.pending_mask != first.model.mask_sets()
    assert first.selector.scores[0] != second.selector.scores[0]
    saved = tracker.best["state"][0]
    assert saved["native"]["pending_mask"] == first.pending_mask
    first_hash = exp068.state_digest(first.model.state_dict())
    batch = data.batch(slice(None), CPU, labels=False)
    first_logits = first.model(batch).detach()
    restored, _ = fresh()
    restored.model.load_state_dict(saved["model"])
    assert restored.model.mask_sets() == [[0, 1, 2]] * 3
    assert exp068.state_digest(restored.model.state_dict()) == first_hash
    torch.testing.assert_close(restored.model(batch), first_logits, atol=0, rtol=0)
    restored.restore(saved)
    for epoch in (6, 7, 8):
        expected_mask = first.pending_mask or first.model.mask_sets()
        uninterrupted = native.train_epoch(first, data, cfg, CPU, epoch)
        resumed = native.train_epoch(restored, data, cfg, CPU, epoch)
        assert uninterrupted["ordered_train_row_id_hash"] == resumed["ordered_train_row_id_hash"]
        assert uninterrupted["objective"] == resumed["objective"]
        assert restored.model.mask_sets() == expected_mask
        assert first.pending_mask is None and restored.pending_mask is None
        assert first.steps == restored.steps
        assert first.optimizer.param_groups[0]["lr"] == restored.optimizer.param_groups[0]["lr"] == 0.01
        scores = dict(scores, macro_auc=0.55)
        provenance, _ = native.after_validation(first, scores, CPU)
        copied, _ = native.after_validation(restored, scores, CPU)
        assert provenance == copied and exp068.equal(restored.snapshot(), first.snapshot())
        tracker.update(epoch, scores, [first, second])
        assert tracker.best["epoch"] == 5


def test_transaction_and_common_table_contract(tmp_path, monkeypatch, capsys):
    counts = (5, 4, 4)
    roles = dict(train=arrays(counts, 100), validation=arrays((4, 4, 4), 200),
                 test=arrays((4, 4, 4), 300))
    opened, forwards = [], []
    raw = tmp_path / "synthetic.csv"
    raw.write_text("synthetic engineering fixture")
    identity = {field: "synthetic" for field in tables.IDENTITY_FIELDS}
    identity.update(
        raw_sha256=runner.sha(raw), train_domain_counts=list(counts),
        split_row_fingerprints={role: exp068.state_digest(value) for role, value in roles.items()},
        split_row_id_hashes={role: exp068.state_digest(value[2]) for role, value in roles.items()},
    )

    class FixturePopulation:
        features = FEATURES
        cost = dict(cache_hit=False, seconds=0.0, cache_bytes=0)

        def __init__(self, dataset, path, cache_dir):
            self.identity = identity
            self.manifest = dict(identity, dataset=dataset)

        def fit_arrays(self):
            opened.extend(["train", "validation"])
            return {role: roles[role] for role in ("train", "validation")}

        def _arrays(self, role):
            receipts = list(tmp_path.glob("SDSP/*/seed_*_attempts/run_*/TEST_AUTHORIZED.json"))
            assert role == "test" and len(receipts) == opened.count("test") + 1
            opened.append(role)
            return roles[role]

    forward = model.PLESDSP.forward

    def label_blind(member, batch):
        assert batch.y is None and not member.training
        forwards.append(batch.rows.min().item())
        return forward(member, batch)

    monkeypatch.setattr(train, "Population", FixturePopulation)
    monkeypatch.setattr(model.PLESDSP, "forward", label_blind)
    args = SimpleNamespace(model="SDSP", dataset="movielens", data=raw, seed=2022, device=CPU,
                           threads=1, graph_source=None)
    directory = tmp_path / "SDSP" / "movielens"
    directory.mkdir(parents=True)
    cfg = tiny_config()
    lock = directory / ".seed_2022.lock"
    with file_lock(lock):
        result = train.run_seed(args, cfg, directory, tmp_path)
    assert opened == ["train", "validation", "test"]
    test_started = next(index for index, row in enumerate(forwards) if row >= 300)
    assert all(200 <= row < 300 for row in forwards[:test_started])
    assert all(row >= 300 for row in forwards[test_started:])

    frozen, matrix_hash = tables.read_matrix(directory / "CONFIGURATION_FROZEN.json",
                                            "SDSP", "movielens", identity)
    assert len(frozen["candidates"]) == 2 and len(frozen["matrix"]) == 5
    finished = directory / "seed_2022.json"
    rows, costs, graphs = tables.read_seed(finished, "SDSP", "movielens", 2022, frozen,
                                          matrix_hash, {}, tmp_path)
    assert [row["role"] for row in rows] == ["validation", "test"]
    assert costs["n_routes"] == 2 and graphs == []
    test_rows, _, _ = tables.read_seed(finished, "SDSP", "movielens", 2022, frozen,
                                      matrix_hash, {}, tmp_path, test_only=True)
    assert test_rows == rows[1:]
    search = read_json(Path(result["attempt"]) / "LR_SEARCH.json")
    assert result["fit"] == search["candidates"][search["winner"]]
    before = list(forwards)
    with file_lock(lock):
        assert train.run_seed(args, cfg, directory, tmp_path) == result
    assert forwards == before and opened.count("test") == 1
    finished.rename(directory / "interrupted.json")
    with file_lock(lock), pytest.raises(RuntimeError, match="has no finalized endpoint"):
        train.run_seed(args, cfg, directory, tmp_path)
    assert opened.count("test") == 1
    assert capsys.readouterr().out.count('"event": "test_authorized"') == 1
    assert all(file.suffix in {".csv", ".json", ".jsonl", ".lock"}
               for file in tmp_path.rglob("*") if file.is_file())
