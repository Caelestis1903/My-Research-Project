import math

import pytest
import torch

from experiments.mdmt_history_information_20261103.protocol import cpu_copy, state_digest
from experiments.published_models_20261215.data import Batch
from experiments.published_models_20261217.MultiFS import CONFIG, ROUTING, build_model


SCHEMA = {
    "columns": ["item", "age", "domain_indicator", "user"],
    "dense_columns": ["age"],
    "vocab_sizes": {"item": 3, "user": 2, "domain_indicator": 3},
    "domain_column": "domain_indicator",
}


def _member(schema=SCHEMA, **overrides):
    config = dict(CONFIG["base"], embedding_dim=1, mlp_dims=[])
    config.update(overrides)
    return build_model(schema, num_domains=3, num_tasks=1, config=config, train_data=None)


def _batch(domains=(2, 0, 1), labels=True):
    domain = torch.tensor(domains)
    return Batch(
        x={"user": torch.tensor([1, 0, 0]), "domain_indicator": domain,
           "age": torch.tensor([0.0, 0.5, 1.0]), "item": torch.tensor([0, 2, 1])},
        y=torch.tensor([[0.0], [1.0], [1.0]]) if labels else None,
        domain=domain,
        rows=torch.tensor([19, 8, 13]),
    )


def test_config_and_route_contract():
    assert ROUTING == "mdr"
    assert CONFIG["candidates"] == [{"lr": 0.0003}, {"lr": 0.001}, {"lr": 0.001, "search_epochs": 10}]
    with pytest.raises(ValueError, match="three domains and one task"):
        build_model(SCHEMA, num_domains=3, num_tasks=2, config=CONFIG["base"], train_data=None)
    schema = dict(SCHEMA, columns=["item", "domain_indicator", "user"], dense_columns=[])
    member = _member(schema)
    assert member._field_indices(_batch()).tolist() == [[0, 5, 7], [2, 3, 6], [1, 4, 6]]


def test_field_offsets_oov_continuous_age_fm_shared_heads_and_mixed_readout():
    member = _member()
    batch = _batch()
    assert member._field_indices(batch).tolist() == [[0, 3, 6, 8], [2, 3, 4, 7], [1, 3, 5, 7]]
    with torch.no_grad():
        member.embedding.weight[:, 0].copy_(torch.arange(1, 10))
        for domain, head in enumerate(member.heads):
            head[-1].weight.zero_()
            head[-1].weight[0, 0] = domain + 1
            head[-1].bias.fill_(domain)

    # Initial masks are one. The pairwise sums over [1,0,7,9], [3,2,5,8], [2,4,6,8]
    # are 79, 111, and 140. Head k adds (k+1)*item_embedding+k.
    output = member(batch)
    torch.testing.assert_close(output["shared_logits"], torch.tensor([
        [80.0, 82.0, 84.0], [114.0, 118.0, 122.0], [142.0, 145.0, 148.0],
    ]))
    torch.testing.assert_close(output["logits"], torch.tensor([[84.0], [114.0], [145.0]]))
    output["logits"].sum().backward()
    assert member.embedding.weight.grad[0, 0] > 0
    assert member.embedding.weight.grad[7, 0] > 0
    member.eval()
    evaluation = member(_batch(labels=False))
    assert set(evaluation) == {"logits"}
    torch.testing.assert_close(evaluation["logits"], output["logits"])


def test_continuous_mask_threshold_and_clip_per_occurrence():
    member = _member()
    indices = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        member.shared_gate[:4] = torch.tensor([0.5, 1.0, -1.0, -1000.0])
        for gate, value in zip(member.private_gates, (0.0, -1.0, 1.0), strict=True):
            gate[:4] = torch.tensor([value, value, value, -1000.0])
        member.threshold.copy_(member.mask_scale * member.shared_gate[0].sigmoid())
    shared, private = member._masks(indices)
    private_expected = member.mask_scale * torch.tensor([0.0, -1.0, 1.0]).sigmoid()
    torch.testing.assert_close(private[:, 0, 0], private_expected)
    torch.testing.assert_close(private[:, 0, 1], shared[0, 1].expand(3))
    torch.testing.assert_close(private[:, 0, 2], private_expected)
    assert private[:, 0, 3].count_nonzero() == 0
    (10 * private[0, 0, 0]).backward()
    assert member.threshold.grad == 0
    assert member.shared_gate.grad[0] == 0
    assert member.private_gates[0].grad[0] > 0

    with torch.no_grad():
        member.threshold.fill_(0.5)
    member.zero_grad(set_to_none=True)
    _, domain_masks = member._masks(torch.tensor([[0], [0]]))
    (10 * domain_masks[0].sum()).backward()
    assert member.threshold.grad == -2
    sigmoid = 1 / (1 + math.exp(-0.5))
    derivative = member.mask_scale * sigmoid * (1 - sigmoid)
    assert member.shared_gate.grad[0].item() == pytest.approx(2 * (10 + 1) * derivative)


def test_search_loss_with_unequal_domains_and_a_missing_domain():
    member = _member()
    batch = _batch((0, 2, 0))
    with torch.no_grad():
        member.shared_gate.zero_()
        for gate, logit in zip(member.private_gates, (-math.log(3), 0.0, math.log(3)), strict=True):
            gate.fill_(logit)
    output = {
        "logits": torch.tensor([[0.0], [math.log(3)], [-math.log(3)]]),
        "shared_logits": torch.tensor([[-math.log(3), 0.0, math.log(3)]]).expand(3, 3),
    }
    terms = member.training_loss(batch, output, epoch=1, batch_index=0)
    bce = (math.log(2) + math.log(4 / 3) + math.log(4)) / 3
    sparse = 9 * (1e-8 * 0.5 + 2e-9 * (2 / 3 * 0.25 + 1 / 3 * 0.75))
    overlap = 9 * 5e-9 * (2 / 3 * 0.25 * 0.5 + 0.25 * 0.75 + 1 / 3 * 0.5 * 0.75)
    assert terms["domain_bce"].item() == pytest.approx(bce)
    assert terms["shared_bce"].item() == pytest.approx(bce)
    assert terms["sparse_penalty"].item() == pytest.approx(sparse, rel=1e-6, abs=0)
    assert terms["overlap_penalty"].item() == pytest.approx(overlap, rel=1e-6, abs=0)
    assert terms["loss"].item() == pytest.approx(4 * bce + sparse + overlap)
    terms["loss"].backward()
    # The absent domain receives overlap gradients at every slot, including unused slots.
    assert torch.all(member.private_gates[1].grad > 0)
    with torch.no_grad():
        for head in member.heads:
            head[-1].weight.zero_()
            head[-1].bias.zero_()
        member.embedding.weight.zero_()
    shared_output = member(batch)
    shared_bce = member.training_loss(batch, shared_output, epoch=1, batch_index=0)["shared_bce"]
    member.zero_grad(set_to_none=True)
    shared_bce.backward()
    assert all(head[-1].bias.grad.abs().item() > 0 for head in member.heads)


@pytest.mark.parametrize(("threshold", "retained", "private_only", "difference"), [
    (-1.0, [[0, 3], [0, 3], [0, 3]], [0, 0, 0], [1, 1, 0]),
    (0.0, [[0, 1, 3], [0, 2, 3], [0, 3]], [1, 1, 0], [0, 0, 0]),
    (0.95, [[0, 1, 3], [0, 2, 3], [0, 3]], [1, 1, 0], [0, 0, 0]),
    ("scale", [[1, 3], [0, 2], [3]], [2, 2, 1], [1, 1, 1]),
])
def test_hard_ticket_uses_learned_threshold_and_strict_positive_sign(
    threshold, retained, private_only, difference,
):
    member = _member(search_epochs=2)
    member.begin_search_epoch(1)
    member.begin_search_epoch(2)
    with torch.no_grad():
        for gate, values in zip(
            (member.shared_gate, *member.private_gates),
            ([1, 0, -1, 1], [-1, 1, -1, 1], [1, -1, 1, -1], [-1, 0, -1, 1]),
            strict=True,
        ):
            gate.fill_(-1)
            gate[:4] = torch.tensor(values)
        member.threshold.fill_(member.mask_scale if threshold == "scale" else threshold)
    audit = member.finish_search()
    assert member.hard_shared_mask.nonzero().flatten().tolist() == [0, 3]
    assert [mask.nonzero().flatten().tolist() for mask in member.hard_domain_masks] == retained
    assert member.hard_domain_masks.max().item() == pytest.approx(member.mask_scale)
    assert audit["total_slots"] == 9
    assert audit["shared_retained"] == 2
    assert list(audit["private_positive"].values()) == [2, 2, 1]
    assert list(audit["domain_retained"].values()) == list(map(len, retained))
    assert list(audit["private_only_retained"].values()) == private_only
    assert list(audit["union_difference"].values()) == difference
    assert audit["private_overlap"] == {"d0_d1": 0, "d0_d2": int(threshold == "scale"), "d1_d2": 0}
    if threshold == 0.95:
        batch = _batch()
        coverage = member.final_batch_coverage(batch)
        assert set(coverage) == {"masked_fields", "total_fields"}
        for counts in coverage.values():
            assert counts.shape == (3,) and counts.dtype == torch.int64 and counts.device.type == "cpu"
        # d2's zero-age slot is retained, with both categorical OOV positions counted.
        assert coverage["masked_fields"].tolist() == [3, 3, 2]
        assert coverage["total_fields"].tolist() == [4, 4, 4]
        with torch.no_grad():
            member.embedding.weight.fill_(1.0)
            for domain, head in enumerate(member.heads):
                head[-1].weight.zero_()
                head[-1].weight[0, 0] = domain + 1
                head[-1].bias.zero_()
        batch.x["item"][1] = 1
        output = member(batch)
        scale = member.mask_scale
        # d0's private item adds an MLP term and a nonzero item-age FM interaction.
        torch.testing.assert_close(output["logits"], torch.tensor([
            [3 * scale], [scale + 0.5 * scale**2], [0.0],
        ]))
        assert output["shared_logits"][1].count_nonzero() == 0


def test_stage_optimizers_rewind_snapshot_independence_and_ram_reload():
    member = _member(search_epochs=2)
    batch = _batch()
    another_task = _member(search_epochs=2)
    parameters = tuple(member.parameters())
    assert len(parameters) == len(tuple(another_task.parameters()))
    assert all(left.data_ptr() != right.data_ptr() for left, right in zip(parameters, another_task.parameters()))
    assert member.hard_domain_masks.data_ptr() != another_task.hard_domain_masks.data_ptr()
    gates = (member.shared_gate, *member.private_gates, member.threshold)
    with torch.no_grad():
        for parameter in member._backbone_parameters():
            parameter.fill_(0.1)
        member.shared_gate[:3].zero_()
        for gate, value in zip(member.private_gates, (0.1, 0.2, 0.3), strict=True):
            gate.fill_(value)
    initial_gates = cpu_copy(gates)
    search = member.make_optimizer(stage="search", lr=0.001)
    assert [group["lr"] for group in search.param_groups] == pytest.approx([0.001, 0.001, 0.00001])
    assert [group["weight_decay"] for group in search.param_groups] == [3e-6, 0, 0]
    assert all(group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8 for group in search.param_groups)
    assert {id(p) for group in search.param_groups for p in group["params"]} == {id(p) for p in parameters}

    member.begin_search_epoch(1)
    assert member.search_diagnostics()["temperature"] == 1
    optimization = member.training_loss(batch, member(batch), epoch=1, batch_index=0)
    optimization["loss"].backward()
    assert all(gate.grad is not None and gate.grad.count_nonzero() > 0 for gate in gates)
    search.step()
    assert all(not torch.equal(gate, initial) for gate, initial in zip(gates, initial_gates, strict=True))
    rewind_parameters = cpu_copy(member._backbone_parameters())

    member.begin_search_epoch(2)
    assert member.search_diagnostics()["temperature"] == 100
    assert member.search_diagnostics()["threshold"] == member.threshold.item()
    search.zero_grad(set_to_none=True)
    member.training_loss(batch, member(batch), epoch=2, batch_index=0)["loss"].backward()
    search.step()
    assert any(not torch.equal(p, rewind) for p, rewind in zip(member._backbone_parameters(), rewind_parameters))
    search_gates = cpu_copy(gates)
    audit = member.finish_search()
    assert audit["rewind_step"] == 1 and audit["search_steps"] == 2
    assert member._rewind is None
    for current, expected in zip(member._backbone_parameters(), rewind_parameters, strict=True):
        torch.testing.assert_close(current, expected, rtol=0, atol=0)
    for gate, expected in zip(gates, search_gates, strict=True):
        torch.testing.assert_close(gate, expected, rtol=0, atol=0)

    final = member.make_optimizer(stage="final", lr=0.001)
    assert len(final.param_groups) == 1 and final.param_groups[0]["weight_decay"] == 3e-6
    assert not final.state and search.state
    assert {id(p) for p in final.param_groups[0]["params"]} == {id(p) for p in member._backbone_parameters()}
    ticket_before = cpu_copy({key: member.state_dict()[key] for key in ("hard_shared_mask", "hard_domain_masks", "ticket")})
    assert audit["hard_ticket_sha256"] == state_digest(ticket_before)
    terms = member.training_loss(batch, member(batch), epoch=1, batch_index=0)
    assert set(terms) == {"loss", "domain_bce", "shared_bce"}
    torch.testing.assert_close(terms["loss"], terms["domain_bce"] + 3 * terms["shared_bce"])
    terms["loss"].backward()
    assert all(gate.grad is None for gate in gates)
    final.step()
    for key, value in ticket_before.items():
        torch.testing.assert_close(member.state_dict()[key], value, rtol=0, atol=0)
    for gate, expected in zip(gates, search_gates, strict=True):
        torch.testing.assert_close(gate, expected, rtol=0, atol=0)

    state = cpu_copy(member.state_dict())
    another_task.load_state_dict(state, strict=True)
    assert another_task.ticket.item()
    assert state_digest(another_task.state_dict()) == state_digest(state)
    member.eval()
    another_task.eval()
    torch.testing.assert_close(another_task(_batch(labels=False))["logits"],
                               member(_batch(labels=False))["logits"], rtol=0, atol=0)
