import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

from ...MMFI import CONFIG, build_model as build_original
from ...MMFI.model import _Cell
from .model import build_model


def fixture(categorical_count, dense):
    generator = torch.Generator().manual_seed(13)
    fields = [f"field_{index}" for index in range(categorical_count)]
    specs = dict(domain_column="domain", sparse_columns=["domain", *fields],
                 dense_columns=["age"] if dense else [], vocab_sizes=dict.fromkeys(fields, 7))
    x = {field: torch.randint(7, (7,), generator=generator) for field in fields}
    if dense:
        x["age"] = torch.rand(7, generator=generator)
    return specs, SimpleNamespace(x=x, domain=torch.arange(7) % 3,
                                  y=torch.randint(2, (7, 2), generator=generator).float())


def construct(builder, specs, **config):
    torch.manual_seed(2022)
    return builder(specs, num_domains=3, num_tasks=2, config={**CONFIG, **config}, train_data=None)


class FixedScores(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Parameter(torch.tensor([[-0.4, 0., 0.7]]))

    def forward(self, values):
        return self.scores


class MMFITest(unittest.TestCase):
    def test_readout_and_score_gradients(self):
        cell = _Cell(3, 3, CONFIG).eval()
        cell.pair_scores = FixedScores()
        scores = cell.pair_scores.scores
        tokens = torch.arange(1, 4.).view(1, 3, 1).expand(-1, -1, CONFIG["embedding_dim"])
        bottom = torch.zeros(1, 3, CONFIG["shared_bottom_dim"])
        shared = torch.zeros(1, 3, CONFIG["shared_experts"], CONFIG["expert_dim"])
        stream = tokens, bottom, shared
        context = torch.zeros(1, CONFIG["indicator_dim"])
        with torch.no_grad():
            cell.pair_reduce.weight.copy_(torch.tensor([[0.5, 1., 1.5]]))
        pair_sum, _, weights = cell(stream, stream, context)
        hard = scores.detach().tanh().relu()
        torch.testing.assert_close(weights, hard)
        torch.testing.assert_close(pair_sum[0, 0], (hard * cell.pair_reduce.weight * tokens[..., 0]).sum())
        expected_gradient = (scores.detach() > 0) * (1 - hard.square()) * cell.pair_reduce.weight * tokens[..., 0]
        torch.testing.assert_close(torch.autograd.grad(pair_sum[0, 0], scores)[0], expected_gradient)
        cell.pair_reduce = None
        pair_sum, _, weights = cell(stream, stream, context)
        pair_weights, field_weights = cell.token_weights(stream, stream, context)
        torch.testing.assert_close(weights, scores.softmax(1))
        torch.testing.assert_close(pair_weights.sum(1), torch.ones(1))
        torch.testing.assert_close(field_weights.sum(1), torch.ones(1))
        torch.testing.assert_close(pair_sum[0, 0], (weights * tokens[..., 0]).sum())
        soft_gradient = torch.autograd.grad(pair_sum[0, 0], scores)[0]
        torch.testing.assert_close(soft_gradient, weights * (tokens[..., 0] - pair_sum[0, 0]))
        self.assertTrue((soft_gradient != 0).all())

    def test_paired_initialization_training_and_eval(self):
        for categorical, dense, pairs in ((6, True, 21), (33, False, 528)):
            with self.subTest(pairs=pairs):
                specs, batch = fixture(categorical, dense)
                original = construct(build_original, specs)
                original_rng = torch.get_rng_state()
                base = construct(build_model, specs)
                original_output, base_output = original(batch), base(batch)
                torch.testing.assert_close(original_output["logits"], base_output["logits"], atol=0, rtol=0)
                options = dict(epoch=1, batch_index=0)
                torch.testing.assert_close(original.training_loss(batch, original_output, **options),
                                           base.training_loss(batch, base_output, **options), atol=0, rtol=0)
                original = construct(build_original, specs)
                original_state = original.state_dict()
                for hard, dropout in ((True, 0), (True, 0.2), (False, 0)):
                    model = construct(build_model, specs, hard_sparse=hard, tower_dropout=dropout)
                    torch.testing.assert_close(torch.get_rng_state(), original_rng, atol=0, rtol=0)
                    self.assertEqual(model.reporting_metadata["hard_sparse"], hard)
                    self.assertEqual(model.num_pairs, pairs)
                    expected_state = {key: value for key, value in original_state.items()
                                      if hard or ".pair_reduce." not in key}
                    torch.testing.assert_close(model.state_dict(), expected_state, atol=0, rtol=0)
                    self.assertEqual(sum(p.numel() for p in original.parameters()) -
                                     sum(p.numel() for p in model.parameters()), 0 if hard else 6 * pairs)
                    for tower in model.towers:
                        modules = list(tower)
                        self.assertEqual(sum(isinstance(layer, nn.Dropout) for layer in modules), 3 if dropout else 0)
                        for index, layer in enumerate(modules):
                            if isinstance(layer, nn.Dropout):
                                self.assertIsInstance(modules[index - 1], nn.ReLU)
                                self.assertEqual(layer.p, dropout)
                        self.assertIsInstance(modules[-1], nn.Linear)
                    output = model(batch)
                    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                    model.training_loss(batch, output, **options)["loss"].backward()
                    for parameter in (model.pairs.embedding.weight, model.fields.embedding.weight,
                                      model.cells[0][0].pair_scores[0].weight, model.towers[0][-1].weight):
                        self.assertTrue(torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0)
                    previous_weight = model.towers[0][-1].weight.detach().clone()
                    optimizer.step()
                    self.assertFalse(torch.equal(previous_weight, model.towers[0][-1].weight))
                    self.check_eval(model, batch, pairs)

    @torch.no_grad()
    def check_eval(self, model, batch, pairs):
        model.eval()
        output = model(batch)
        stats = {key: value.clone() for key, value in model.named_buffers()}
        torch.rand(19)
        torch.testing.assert_close(model(batch), output, atol=0, rtol=0)
        self.assertTrue(torch.equal(output["metrics"]["total_masks"], batch.domain.bincount()[:, None].expand(-1, 2) * pairs))
        chunks = [slice(0, 3), slice(3, 6), slice(6, 7)]
        pieces = [model(SimpleNamespace(x={key: x[rows] for key, x in batch.x.items()},
                                        domain=batch.domain[rows], y=None)) for rows in chunks]
        torch.testing.assert_close(torch.cat([piece["logits"] for piece in pieces]), output["logits"])
        for key, counts in output["metrics"].items():
            torch.testing.assert_close(sum(piece["metrics"][key] for piece in pieces), counts)
        pairs, fields = model.streams(batch)
        logits = []
        rows = torch.arange(batch.domain.numel())
        for task, tower in enumerate(model.towers):
            context = (model.domain_embedding(batch.domain) * model.task_embedding.weight[task]
                       * model.context_scale[task, batch.domain])
            all_domains = [torch.cat(cell[task](pairs, fields, context)[:2], dim=1) for cell in model.cells]
            pair, field = torch.stack(all_domains, dim=1)[rows, batch.domain].chunk(2, dim=1)
            logits.append(tower(torch.cat((pair, field + model.cell_bias[task, batch.domain]), dim=1)))
        torch.testing.assert_close(torch.cat(logits, dim=1), output["logits"])
        torch.testing.assert_close(dict(model.named_buffers()), stats, atol=0, rtol=0)
        state = deepcopy(model.state_dict())
        model.towers[0][-1].bias.add_(1)
        model.load_state_dict(state)
        torch.testing.assert_close(model(batch), output, atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
