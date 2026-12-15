from importlib import import_module
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


package = import_module("experiments.published_models_20261215.MPT-Rec")


def fixture():
    schema = {
        "sparse_columns": ["item", "domain_indicator"],
        "dense_columns": ["age"],
        "domain_column": "domain_indicator",
        "vocab_sizes": {"item": 4, "domain_indicator": 3},
    }
    batch = SimpleNamespace(
        x={"item": torch.tensor([0, 1, 3]), "age": torch.tensor([0.0, 0.2, 0.7])},
        y=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        rows=torch.tensor([104, 11, 82]),
    )
    config = {**package.CONFIG, "route_seed": 11}
    model = package.build_model(schema, num_domains=1, num_tasks=2, config=config, train_data=batch)
    return model, batch


def test_predictions_loss_and_gradient_reversal():
    torch.manual_seed(2031)
    model, batch = fixture()
    output = model(batch)
    encoded = torch.cat([batch.x["age"][:, None], model.embeddings["item"](batch.x["item"])], dim=1)
    shared = model.shared_expert(encoded)
    task_logits, shared_logits = [], []
    for task in range(2):
        prompted = model.specific_experts[task](encoded) * model.task_embeddings.weight[task]
        values = torch.stack((prompted, shared), dim=2)
        weights = model.gates[task](encoded).softmax(dim=1)
        task_logits.append(model.towers[task]((values @ weights.unsqueeze(2)).squeeze(2)))
        shared_logits.append(model.towers[task](shared))
    task_logits = torch.cat(task_logits, dim=1)
    shared_logits = torch.cat(shared_logits, dim=1)
    torch.testing.assert_close(task_logits, output["logits"])
    torch.testing.assert_close(shared_logits, output["shared_logits"])

    loss = model.training_loss(batch, output, epoch=3, batch_index=1)
    slots = torch.searchsorted(model.training_rows, batch.rows)
    expected_nll = F.cross_entropy(model.classifier(shared), model.latent_assignments[slots])
    expert_tower_weights = [param for name, param in model.named_parameters()
                            if name.startswith(("shared_expert", "specific_experts", "towers"))
                            and name.endswith(".weight")]
    expected_reg = (5e-5 * model.embeddings["item"].weight.square().sum()
                    + 3.5e-6 * sum(weight.square().sum() for weight in expert_tower_weights))
    torch.testing.assert_close(loss["regularizer"], expected_reg)
    torch.testing.assert_close(loss["classifier_nll"], expected_nll)
    expected_bce = task_logits.new_zeros(())
    for task in range(2):
        fused_bce = F.binary_cross_entropy(task_logits[:, task].sigmoid(), batch.y[:, task])
        shared_bce = F.binary_cross_entropy(shared_logits[:, task].sigmoid(), batch.y[:, task])
        torch.testing.assert_close(loss[f"fused_bce_task{task}"], fused_bce)
        torch.testing.assert_close(loss[f"shared_bce_task{task}"], shared_bce)
        expected_bce = expected_bce + fused_bce + 0.9 * shared_bce
    torch.testing.assert_close(loss["loss"], expected_bce + 0.1 * expected_nll + expected_reg)

    params = (output["shared"], model.classifier.weight, model.specific_experts[0][0].weight)
    usual_loss = F.cross_entropy(model.classifier(output["shared"]), model.latent_assignments[slots])
    usual_shared, usual_weight, _ = torch.autograd.grad(usual_loss, params, allow_unused=True, retain_graph=True)
    reversed_shared, reversed_weight, specific = torch.autograd.grad(
        loss["classifier_nll"], params, allow_unused=True, retain_graph=True,
    )
    torch.testing.assert_close(reversed_shared, -loss["grl_coefficient"] * usual_shared)
    torch.testing.assert_close(reversed_weight, usual_weight)
    assert specific is None

    optimizer = torch.optim.Adam(model.parameters(), lr=package.CONFIG["learning_rates"][0])
    weights = [model.embeddings["item"].weight, model.task_embeddings.weight, model.gates[0].weight,
               model.shared_expert[0].weight, model.specific_experts[0][0].weight, model.towers[0][-1].weight]
    old_weights = [weight.detach().clone() for weight in weights]
    (loss["fused_bce_task0"] + loss["fused_bce_task1"]).backward()
    optimizer.step()
    assert all(not torch.equal(before, after) for before, after in zip(old_weights, weights))


def test_reassignment_ties_rows_and_restoration():
    model, batch = fixture()
    with torch.no_grad():
        for tower in model.towers:
            tower[-1].weight.zero_()
            tower[-1].bias.fill_(2.0)

    def slice_rows(index):
        return SimpleNamespace(x={name: values[index] for name, values in batch.x.items()},
                               y=batch.y[index], rows=batch.rows[index])

    batches = [slice_rows([2]), slice_rows([0, 1])]
    initial = model.latent_assignments.clone()
    assert model.after_train_epoch(iter(batches), epoch=1)["latent_task_counts"] == initial.bincount(minlength=2).tolist()
    torch.testing.assert_close(model.latent_assignments, initial)
    with pytest.raises(ValueError, match="every training row exactly once"):
        model.after_train_epoch([batches[0], batches[0], batches[1]], epoch=2)
    torch.testing.assert_close(model.latent_assignments, initial)

    stats = model.after_train_epoch(iter(batches), epoch=2)
    torch.testing.assert_close(model.latent_assignments, torch.tensor([1, 0, 0]))
    assert stats["latent_task_counts"] == [2, 1]
    assert stats["latent_changed"] == (initial != model.latent_assignments).sum().item()
    assert stats["reassignment_examples"] == 3
    assert model.training
    assert model(batches[0])["logits"].shape == (1, 2)

    state = BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    restored, _ = fixture()
    restored.load_state_dict(torch.load(state))
    torch.testing.assert_close(restored.latent_assignments, model.latent_assignments)
    torch.testing.assert_close(restored.eval()(batch)["logits"], model.eval()(batch)["logits"])
