"""Audit the five registered arms on one fixed natural Train batch, in memory."""
import argparse
import itertools
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205.provenance import INPUT_ROOT

from .build_tables import load_reference
from .diagnostics import EmbeddingGroups, GateMoments
from .models import D1, D2, D3, D4, D5, GATES, build_model, make_optimizer, validate_gates
from .worker import ARMS, HG, REF, configuration, evaluate_hypergate, verify_sources

CPU = torch.device("cpu")
SEED = 2022
REPORT = baseline.REPO / "research_report/direction_a_phase1_20261208"


def config_for(arm):
    model = ARMS[arm]
    return configuration(argparse.Namespace(
        arm=arm, model=model, data_root=INPUT_ROOT, epochs=50, batch_size=1024,
        eval_batch_size=512 if model == HG else 40960, lr=.001,
        weight_decay=0. if model == HG else 1e-5, dropout=.3, rho=.999,
    ))


def build(bundle, arm, seed=SEED):
    base_arm = baseline.HG if arm in GATES else baseline.A1
    baseline.setup(seed, base_arm, CPU)
    return build_model(bundle, arm, seed)


def historical(bundle, base_arm):
    baseline.setup(SEED, base_arm, CPU)
    model = baseline.build_model(bundle, base_arm)
    return model, torch.get_rng_state()


def natural_batch(bundle):
    domain = bundle.train_x[:, -1]
    labels = bundle.train_y
    chosen = []
    for d in range(3):
        for t in range(2):
            for y in (0, 1):
                chosen.extend(np.flatnonzero((domain == d) & (labels[:, t] == y))[:8])
    rows = np.unique(chosen)
    x, y = torch.from_numpy(bundle.train_x[rows]), torch.from_numpy(labels[rows])
    for d in range(3):
        assert all(set(task.tolist()) == {0., 1.} for task in y[x[:, -1] == d].T)
    return x, y


def one_update(model, arm, x, y, *, optimizer=None):
    config = config_for(arm)
    model.train()
    shadow = baseline.Shadow(model, config["rho"])
    if optimizer is None:
        optimizer = make_optimizer(model, arm, config)
    before = [p.detach().clone() for p in model.parameters()]
    result, _ = baseline.update(
        model, optimizer, {"ema_fast": shadow}, x, y, config["base_arm"], config, SEED, 1,
    )
    assert all(torch.isfinite(value) for value in result.values())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(torch.isfinite(p).all() for p in (*model.parameters(), *shadow.model.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert optimizer.state
    assert all(state["step"].item() == 1 for state in optimizer.state.values())
    for original, current, ema in zip(before, model.parameters(), shadow.model.parameters(), strict=True):
        expected = original.mul(config["rho"]).add(current.detach(), alpha=1 - config["rho"])
        torch.testing.assert_close(ema, expected, rtol=0, atol=0)
    return result


def check_initial_hashes(bundle, references):
    for arm in (D1, D4):
        for seed in baseline.SEEDS:
            model = build(bundle, arm, seed)
            ref = load_reference(references, REF[ARMS[arm]], seed)
            assert baseline.state_digest(model.state_dict()) == ref["init_hash"], (arm, seed)
        print(f"{arm} historical initialization matches all five seeds", flush=True)


def check_d1(bundle, x, y):
    model = build(bundle, D1)
    config = config_for(D1)
    optimizer = make_optimizer(model, D1, config)
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0., 1e-5]
    groups = [set(id(p) for p in group["params"]) for group in optimizer.param_groups]
    assert groups[0] == {id(p) for p in model.embedding.parameters() if p.requires_grad}
    assert not groups[0] & groups[1]
    assert groups[0] | groups[1] == {id(p) for p in model.parameters() if p.requires_grad}
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(groups[0] | groups[1])

    for j, name in enumerate(bundle.features.columns[:-1]):
        width = bundle.features.vocab_sizes[name]
        counts = np.bincount(bundle.train_x[:, j].astype(np.int64), minlength=width)
        emb = model.embedding.embed_dict[str(j)].weight
        unused = np.flatnonzero((counts == 0) & emb.detach().ne(0).any(dim=1).numpy())
        if len(unused):
            token = int(unused[0])
            break
    else:
        raise AssertionError("No nonzero initialized row absent from frozen Train")
    original, rng = historical(bundle, baseline.A1)
    original_emb = original.embedding.embed_dict[str(j)].weight
    reference_optimizer = baseline.make_optimizer(original, config)
    initial = emb[token].detach().clone()
    assert torch.equal(initial, original_emb[token])
    one_update(model, D1, x, y, optimizer=optimizer)
    torch.set_rng_state(rng)
    one_update(original, D1, x, y, optimizer=reference_optimizer)
    assert torch.equal(emb[token], initial)
    assert not torch.equal(original_emb[token], initial)
    print(f"D1 optimizer groups and absent token match protocol ({name}, ID {token})", flush=True)


def check_d2(bundle, x, y):
    original, rng = historical(bundle, baseline.A1)
    model = build(bundle, D2)
    assert torch.equal(torch.get_rng_state(), rng)
    original_state = original.state_dict()
    state = model.state_dict()
    unmodified = {key for key in original_state if not key.startswith("slot_weight.")}
    assert unmodified == {key for key in state if not key.startswith(("star_u.", "star_v."))}
    assert all(torch.equal(state[key], original_state[key]) for key in unmodified)
    assert not hasattr(model, "slot_weight")
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 829_358
    assert isinstance(model.star_mlp.domain_specific[-1], nn.Dropout)
    assert model.star_mlp.domain_specific[-1].p == .3
    with torch.no_grad():
        model.eval()
        embedded = model.embedding(x.T, model.features, squeeze_dim=True)
        masks = [(x[:, -1] == d) for d in range(3)]
        star = embedded.new_zeros((len(x), 512))
        for d in range(3):
            assert model.star_u[d].shape == (544, 16) and model.star_v[d].shape == (16, 512)
            modulation = model.modulation(d)
            assert torch.equal(modulation, torch.zeros_like(modulation))
            assert torch.equal(model.star_weight(d), original.shared_weight)
            affine = embedded @ original.shared_weight + original.slot_bias[d] + original.shared_bias
            star = torch.where(masks[d].unsqueeze(1), affine, star)
        expected = original.star_mlp(star) + original.skip_conn(embedded)
        assert torch.equal(model.star(embedded, masks), expected)
    one_update(model, D2, x, y)
    assert all(p.grad is not None and p.grad.ne(0).any() for p in model.star_v)
    print("D2 preserved state, RNG, shared STAR equivalence, parameter count and V gradients passed", flush=True)


def capture(output_list, *, retain=False):
    def hook(_module, inputs, output):
        if retain:
            output.retain_grad()
        output_list.append((inputs, output))
    return hook


def check_d3(bundle, x, y):
    original, rng = historical(bundle, baseline.A1)
    model = build(bundle, D3)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not hasattr(model, "tower")
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 1_597_226
    unchanged = {key for key in original.state_dict() if not key.startswith("tower.")}
    assert all(torch.equal(model.state_dict()[key], original.state_dict()[key]) for key in unchanged)
    assert model.bal_d == .5 and model.exp_d == model.exp_t == model.bal_t == 1
    h = torch.linspace(-1, 1, 64).unsqueeze(0)
    for d in range(3):
        assert torch.equal(model.film(h, d), h)
    for t, tower in enumerate(model.shared_tower):
        assert [type(layer) for layer in tower] == [nn.Linear, nn.LayerNorm, nn.ReLU, nn.Dropout, nn.Linear]
        assert (tower[0].in_features, tower[0].out_features) == (64, 64)
        assert tower[1].normalized_shape == (64,) and tower[3].p == .3
        assert (tower[-1].in_features, tower[-1].out_features) == (64, 1)
        old = original.tower[t * 3].state_dict()
        assert all(torch.equal(value, old[key]) for key, value in tower.state_dict().items())

    recorded = {}
    modules = {"gate": model.gate, "shared": model.expert, "domain": model.domain_expert,
               "task": model.task_expert, "tower": model.shared_tower}
    with ExitStack() as stack:
        for group, sequence in modules.items():
            recorded[group] = [[] for _ in sequence]
            for module, events in zip(sequence, recorded[group], strict=True):
                stack.enter_context(module.register_forward_hook(capture(events, retain=group == "tower")))
        one_update(model, D3, x, y)

    shared = torch.stack([event[0][1] for event in recorded["shared"]], dim=1)
    domain = [event[0][1] for event in recorded["domain"]]
    tasks = [event[0][1] for event in recorded["task"]]
    assert all(len(events) == 1 for events in recorded["gate"])
    for t in range(2):
        tower_calls = recorded["tower"][t]
        assert len(tower_calls) == 3
        assert any(p.grad is not None and p.grad.ne(0).any() for p in model.shared_tower[t].parameters())
        for d, ((actual,), output) in enumerate(tower_calls):
            gate = recorded["gate"][t * 3 + d][0][1]
            mixed = .5 * domain[d]
            for j in range(3):
                if j != d:
                    mixed += .25 * domain[j]
            expected = torch.bmm(gate.unsqueeze(1), shared).squeeze(1) + mixed + tasks[t]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            mask = x[:, -1] == d
            assert output.grad[mask].ne(0).any()
            assert not output.grad[~mask].ne(0).any()
    print("D3 preserved state, FiLM identity, expert mix, task-major gates and shared tower gradients passed",
          flush=True)


def check_d4(bundle, x, y):
    original, rng = historical(bundle, baseline.HG)
    model = build(bundle, D4)
    assert torch.equal(torch.get_rng_state(), rng)
    original.eval()
    model.eval()
    with torch.no_grad():
        assert torch.equal(original(x), model(x))
        with_aux = original.objective(x, y)
        no_aux = model.objective(x, y)
        assert torch.equal(no_aux["predictive"], with_aux["predictive"])
        assert not no_aux["domain_aux"] and not no_aux["task_aux"]
        torch.testing.assert_close(with_aux["loss"] - no_aux["loss"],
                                   with_aux["domain_aux"] + with_aux["task_aux"])
    anchors = (model.network.domain_anchor_embedding.weight, model.network.task_anchor_embedding.weight)
    before = [p.detach().clone() for p in anchors]
    one_update(model, D4, x, y)
    for initial, anchor in zip(before, anchors, strict=True):
        assert torch.equal(anchor, initial)
        assert anchor.grad is None or torch.count_nonzero(anchor.grad) == 0
    for module in (model.network.domain_aug_module, model.network.task_aug_module):
        assert any(p.grad is not None and p.grad.ne(0).any() for p in module.parameters())
    print("D4 logits, loss difference, fixed anchors and augmentation gradients passed", flush=True)


def check_d5(bundle, x, y):
    for arm in (D4, D5):
        for gates in itertools.product((False, True), repeat=3):
            try:
                validate_gates(arm, gates)
            except ValueError:
                assert gates != GATES[arm]
            else:
                assert gates == GATES[arm]

    original, rng = historical(bundle, baseline.HG)
    model = build(bundle, D5)
    assert torch.equal(torch.get_rng_state(), rng)
    assert baseline.state_digest(model.state_dict()) == baseline.state_digest(original.state_dict())
    core = model.network
    assert core.domain_embedding.padding_idx == core.domain_anchor_embedding.padding_idx == 0
    disabled = [core.domain_gate, *core.biasing_gate]
    disabled_calls, expert_calls, fusion_calls = [], [], []
    with torch.no_grad():
        fields, d = model._batch(x)
        expected = torch.cat((core.embedding(fields).flatten(1), core.domain_embedding(d + 1)), dim=1)
        assert expected.shape == (len(x), 544)
    with ExitStack() as stack:
        for module in disabled:
            stack.enter_context(module.register_forward_hook(capture(disabled_calls)))
        for module in core.experts:
            stack.enter_context(module.register_forward_hook(capture(expert_calls)))
        for module in core.fusion_gates.values():
            stack.enter_context(module.register_forward_hook(capture(fusion_calls)))
        terms = one_update(model, D5, x, y)
    assert not disabled_calls
    assert all(p.grad is None for module in disabled for p in module.parameters())
    assert len(expert_calls) == 4 and len(fusion_calls) == 2
    for (features, biases), _ in expert_calls:
        assert torch.equal(features, expected)
        assert [len(bias) for bias in biases] == core.config["model"]["expert_mlp_layer"]
        assert all(torch.count_nonzero(bias) == 0 for bias in biases)
    for _, weights in fusion_calls:
        assert weights.shape == (len(x), 4) and torch.all(weights >= 0)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(len(x)))
    assert terms["domain_aux"] > 0 and terms["task_aux"] > 0
    assert torch.equal(terms["loss"], terms["predictive"] + terms["domain_aux"] + terms["task_aux"])
    for module in (core.domain_anchor_embedding, core.task_anchor_embedding, core.domain_aug_module,
                   core.task_aug_module, core.embedding, core.domain_embedding,
                   *core.experts, *core.fusion_gates.values(), *core.towers.values()):
        assert any(p.grad is not None and p.grad.ne(0).any() for p in module.parameters())
    print("D5 whitelist, retained initialization, bypasses, expert inputs, fusion and auxiliary gradients passed",
          flush=True)


def check_diagnostics(bundle, x, y):
    model = build(bundle, D1)
    moments = EmbeddingGroups(model, bundle).summarize(model, D1)
    groups = moments["embedding_groups"]
    assert all(len(group["fields"]) == 33 for group in groups.values())
    assert all(group["count"] == sum(f["count"] for f in group["fields"]) for group in groups.values())
    assert len(moments["domain_embedding"]) == len(moments["star"]["frobenius_l2_by_domain"]) == 3

    domains = x[:, -1].long()
    counts = torch.bincount(domains, minlength=3).tolist()
    for arm in (D4, D5):
        model = build(bundle, arm).eval()
        config = config_for(arm)
        sample = SimpleNamespace(val_x=x.numpy(), val_y=y.numpy())
        direct = baseline.evaluate(model, sample, baseline.HG, config, CPU)
        calls = []
        with (
            patch("experiments.direction_a_phase1_20261208.worker.VAL_COUNTS", counts),
            model.register_forward_hook(capture(calls)),
        ):
            observed, diagnostic = evaluate_hypergate(model, sample, config, CPU)
        assert direct == observed and len(calls) == 1
        values = diagnostic["gate_by_domain"]
        for row in values:
            assert row["domain_gate"]["disabled"] == row["biasing_gate"]["disabled"] == (arm == D5)
            for task in row["fusion_gate"]["statistics"]:
                assert len(task["expert_mean"]) == len(task["expert_population_sd"]) == 4
                assert abs(sum(task["expert_mean"]) - 1.) < 1e-6

    test = GateMoments()
    sample_domains = torch.tensor([0, 1, 0, 2, 1, 2])
    embeddings = torch.tensor([[1., 2.], [1., 1.]] * 3)
    bias = torch.tensor([[0., 2.], [2., 4.]] * 3)
    weights = torch.tensor([[.25, .25, .25, .25], [.5, .25, .125, .125]] * 3)
    for sl in (slice(0, 3), slice(3, 6)):
        test.add(sample_domains[sl], embeddings[sl], [bias[sl]], [weights[sl], weights[sl]])
    for d, row in enumerate(test.summarize([2, 2, 2])["gate_by_domain"]):
        selector = sample_domains == d
        for values, stat, neutral in (
            (embeddings, row["domain_gate"]["statistics"], 1.),
            (bias, row["biasing_gate"]["statistics"][0], 0.),
        ):
            selected = values[selector].double()
            assert stat["mean"] == selected.mean()
            assert stat["mean_population_sd"] == selected.std(dim=0, correction=0).mean()
            assert stat["neutral_rms"] == ((selected - neutral).square().mean() ** .5).item()
        task = row["fusion_gate"]["statistics"][0]
        assert task["expert_mean"] == weights[selector].double().mean(dim=0).tolist()
        assert task["expert_population_sd"] == weights[selector].double().std(dim=0, correction=0).tolist()
    print("Diagnostics passed group counts, prediction parity, gate coverage and component moments", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=REPORT / "reference_manifest.json")
    args = parser.parse_args()
    dispatcher = "experiments/direction_a_phase1_20261208/dispatch.py"
    pinned_dispatcher = "experiments/kuairand_step2_20261207/dispatch.py"
    for hypergate in (False, True):
        sources = verify_sources(args.references, hypergate)
        assert sources[dispatcher] == baseline.sha_file(baseline.REPO / dispatcher)
        assert sources[pinned_dispatcher] == "b5ff5104f905f837c109edcae6394d3643fd41194c3718ce7b107a540bd30eff"
    print("Dispatcher source digests verified for both models", flush=True)
    bundle = baseline.load_inputs()
    x, y = natural_batch(bundle)
    print(f"Frozen inputs verified. CPU Train batch has {len(x)} rows across all three domains", flush=True)
    check_initial_hashes(bundle, args.references)
    for check in (check_d1, check_d2, check_d3, check_d4, check_d5):
        check(bundle, x, y)
    check_diagnostics(bundle, x, y)
    print("CPU checks passed with test_access_count=0", flush=True)


if __name__ == "__main__":
    main()
