"""Deterministic numerical selector fixtures on native architectures and small states."""
import copy
import json
import random

import numpy as np
import torch

from . import provenance as prov
from .provenance import V, p
from .selector import (
    VARIANTS, DERANGEMENTS, OTHER_TARGETS, EdgeStats, History, Selector,
    adam_change, adam_state, alternatives, apply_actions, bias_layers, candidate_scales, choose, eval_mode, finite,
    direction_vectors, group_scores, immediate_scores, panel_vjp, select_panel, shadow_vectors, unit,
    shuffled_edges, vat_probe,
)

ATOL, RTOL = 1e-7, 1e-4


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            random.getstate(), np.random.get_state())


def check_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    return float((actual-expected).abs().max())


def exact_residual(actual, expected):
    return dict(mismatched_elements=int((actual != expected).sum()),
                max_abs=float((actual-expected).abs().max()))


def check_exact(actual, expected, label):
    assert torch.equal(actual, expected), f"{label}: {exact_residual(actual, expected)}"


def check_shuffle():
    assert len(DERANGEMENTS) == 44 and tuple(sorted(DERANGEMENTS)) == DERANGEMENTS
    edges = torch.full((3, 6, 6), .1)
    edges[0].zero_()
    edges[1].fill_(.4)
    for source, targets in enumerate(OTHER_TARGETS):
        edges[1, source, targets[3]] = -.1
    pattern = (3, 4, 0, 1, 2)
    shuffled = shuffled_edges(edges, [DERANGEMENTS.index(pattern)]*6)
    assert torch.equal(edges.sort(dim=-1).values, shuffled.sort(dim=-1).values)
    for source in range(6):
        assert torch.equal(edges[:, source, source], shuffled[:, source, source])
    original = group_scores(edges)
    after = group_scores(shuffled)
    assert choose(original) == [1, 1, 1] and choose(after) == [2, 2, 2]
    assert torch.allclose(original[:, 1, 4], torch.full((3,), .15))
    assert torch.allclose(after[:, 1, 1], torch.full((3,), -.1))
    assert choose(group_scores(edges*0)) == [0, 0, 0]
    assert choose(group_scores(torch.zeros_like(edges)), own_only=True) == [0, 0, 0]
    assert (original[:, 1, :4] > 0).all()
    stats = EdgeStats()
    stats.add(edges, [16, 24, 32], [0, 1, 2])
    receipt = stats.report()
    assert sum(np.asarray(receipt["count"]).ravel()) == 36
    assert np.asarray(receipt["zero"])[0, :2].sum() == 12
    assert np.asarray(receipt["rows"])[2, 4:].sum() == 384
    return dict(derangements=len(DERANGEMENTS), before=original.tolist(), after=after.tolist(),
                tie_vat=True, same_multiset=True)


def check_direction_scoring():
    generator = torch.Generator().manual_seed(871)
    gradients = torch.randn((3, 6, 512), generator=generator)
    targets = torch.randn((6, 512), generator=generator)
    vectors = direction_vectors(gradients)
    result = immediate_scores(gradients, vectors, targets, "A")
    cosine = unit(gradients) @ unit(targets).T
    expected = cosine - cosine[0]
    wrong_order = vectors @ unit(targets).T
    assert torch.equal(result, expected) and not torch.equal(result, wrong_order)
    assert torch.equal(result[0], torch.zeros_like(result[0]))
    return dict(exact_cosine_then_subtract=True,
                max_fp32_order_difference=float((result-wrong_order).abs().max()))


def check_history():
    history = History(.5, 20)
    c = torch.ones((6, 512))
    q = c*2.
    n = [8, 8, 8]
    valid = [True]*6
    snapshot, reason = history.inspect(61)
    assert reason and snapshot["age"] == [None]*6
    assert history.q == [0]*6
    history.commit(c, n, valid, 61)
    assert history.inspect(65)[1]
    history.commit(q, n, valid, 65)
    assert not history.inspect(69)[1]
    expected_alpha = 2. ** (-4/10)
    assert torch.equal(history.values, expected_alpha*c + (1-expected_alpha)*q)
    history.commit(q*2, n, [False]*2 + [True]*4, 69)
    snapshot, reason = history.inspect(89)
    assert "history_age:0" in reason and "history_age:1" in reason
    assert snapshot["age"] == [24, 24, 20, 20, 20, 20]
    history.commit(c, n, valid, 89)
    assert history.q == [1, 1, 4, 4, 4, 4]
    assert torch.equal(history.values[:2], c[:2])
    fresh = History(.5, 20)
    assert not fresh.values.any() and fresh.q == [0]*6
    zero = History(.5, 20)
    zero.commit(c*0, n, [False]*6, 61)
    assert zero.inspect(65)[0]["q"] == [0]*6
    return dict(first_ready_step=69, stale_reset_q=history.q, no_invalid_write=True, fresh_empty=True)


def check_radius(device, config):
    width = config["non_domain_width"]
    generator = torch.Generator(device=device).manual_seed(1842)
    embedding = torch.randn((13, width + (17 if width == 96 else 16)),
                            generator=generator, device=device)
    embedding[0, :width].zero_()
    raw = embedding[:, :width].norm(dim=1)
    scale = raw[:, None].clamp_min(1e-6)
    g = torch.randn((13, width), generator=generator, device=device)
    g[1].zero_()
    g[2].mul_(1e-12)
    direction = V.Direction(raw, scale, g/g.norm(dim=1, keepdim=True).clamp_min(1e-8), g)
    perturbed, r0 = V.perturb(embedding, width, config["eps_rel"], direction)
    u = torch.randn(g.shape, generator=generator, device=device)
    u = u/u.norm(dim=1, keepdim=True)
    u[3].zero_()
    plus, minus, degeneracy = alternatives(r0, u)
    scales = candidate_scales(r0, u)
    radius = r0.norm(dim=1)
    residual = 0.
    for r in (plus, minus):
        error = (r.norm(dim=1)-radius).abs()
        assert (error <= 1e-6*radius+1e-8).all(), (
            f"width={width} max radius error={float(error.max())}, "
            f"max tolerance excess={float((error-1e-6*radius-1e-8).max())}")
        check_exact(r[1], r0[1], f"width={width} zero radius")
        check_exact(r[3], r0[3], f"width={width} zero axis")
        residual = max(residual, float(error.max()))
    assert torch.equal(perturbed[:, width:], embedding[:, width:])
    assert torch.equal(plus[4:], -minus[4:])
    assert degeneracy.sum() == 1
    masks = V.membership(torch.arange(13, device=device)%3)
    selected, changed = apply_actions(r0, u, masks, [0, 1, 2])
    for d, candidate in enumerate((r0, plus, minus)):
        check_exact(selected[masks[d]], candidate[masks[d]], f"width={width} mixed action domain={d}")
    assert changed[0] == 0 and changed[1] > 0 and changed[2] > 0
    # Diagnose the old subset-recomputed norm path on the original seed-1842
    # fixture. The amount of disagreement is device dependent.
    legacy = []
    for d, mask in enumerate(masks):
        subset_r0, subset_u = r0[mask], u[mask]
        subset_radius, subset_u_norm = candidate_scales(subset_r0, subset_u)
        old_plus, old_minus, _ = alternatives(subset_r0, subset_u)
        legacy.append(dict(domain=d,
                           radius=exact_residual(subset_radius, scales[0][mask]),
                           u_norm=exact_residual(subset_u_norm, scales[1][mask]),
                           plus=exact_residual(old_plus, plus[mask]),
                           minus=exact_residual(old_minus, minus[mask])))

    # A strict subset of each domain, including the zero-radius and zero-axis
    # rows. Rotate mixed actions so both special rows receive every candidate.
    index = torch.tensor([0, 3, 6, 1, 4, 7, 2, 5, 8], device=device)
    panel_masks = masks[:, index]
    panel_plus, panel_minus, panel_degenerate = alternatives(
        r0[index], u[index], scales=(scales[0][index], scales[1][index]))
    check_exact(panel_plus, plus[index], f"width={width} panel plus")
    check_exact(panel_minus, minus[index], f"width={width} panel minus")
    assert torch.equal(panel_degenerate, degeneracy[index])
    panel_candidates = (r0[index], panel_plus, panel_minus)
    for actions in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        mixed, _ = apply_actions(r0, u, masks, actions, scales=scales)
        panel_mixed = mixed[index]
        for d, choice in enumerate(actions):
            mask = panel_masks[d]
            check_exact(panel_mixed[mask], panel_candidates[choice][mask],
                        f"width={width} panel/mixed actions={actions} domain={d}")
        check_exact(mixed[1], r0[1], f"width={width} mixed zero radius")
        check_exact(mixed[3], r0[3], f"width={width} mixed zero axis")
    dose = V.dose_values(r0, config["eps_rel"], direction)
    assert dose.clamped[2] and dose.zero[1] and scale[0] == 1e-6
    return dict(width=width, max_radius_error=residual, zero_rows=int(dose.zero.sum()),
                clamped_rows=int(dose.clamped.sum()), degenerate_rows=int(degeneracy.sum()),
                protected_exact=True, mixed_vat_rows_exact=True,
                panel_mixed_candidates_exact=True, legacy_subset_recomputed=legacy)


def native_change(model, optimizer, gradient):
    """A true single Adam step of only the two copied biases on a fixture."""
    copied = copy.deepcopy(model)
    local = torch.optim.Adam(copied.parameters(), **optimizer.defaults)
    local.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    biases = [layer.bias for layer in bias_layers(copied)]
    before = torch.cat([bias.detach().cpu().clone() for bias in biases])
    for bias, grad in zip(biases, gradient.split(256), strict=True):
        bias.grad = grad.to(bias.device).clone()
    local.step()
    after = torch.cat([bias.detach().cpu() for bias in biases])
    return after-before


def check_adam(device, config):
    # The two bias names, dimensions and optimizer are the same as in the
    # selector, while the small fixture leaves all other model parameters out.
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.star_mlp = torch.nn.Module()
            self.skip_conn = torch.nn.Module()
            for module in (self.star_mlp, self.skip_conn):
                module.domain_specific = torch.nn.Sequential(torch.nn.Linear(1, 256))
    generator = torch.Generator(device=device).manual_seed(6918)
    model = Small().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"], betas=config["betas"],
                                 eps=config["eps"], **config["adam_backend"])
    model_copy = copy.deepcopy(model.state_dict())
    gradients = torch.randn((2, 512), generator=torch.Generator().manual_seed(1865))*.02
    max_residual = 0.
    zero_state = adam_state(model, optimizer)
    for gradient in gradients:
        max_residual = max(max_residual, check_close(adam_change(gradient, zero_state),
                                                      native_change(model, optimizer, gradient)))
    for layer in bias_layers(model):
        optimizer.state[layer.bias] = dict(step=torch.tensor(7.),
                                           exp_avg=torch.randn(layer.bias.shape, generator=generator, device=device)*.02,
                                           exp_avg_sq=torch.rand(layer.bias.shape, generator=generator, device=device)*.002)
    old_optimizer = copy.deepcopy(optimizer.state_dict())
    state = adam_state(model, optimizer)
    for gradient in gradients:
        max_residual = max(max_residual, check_close(adam_change(gradient, state),
                                                      native_change(model, optimizer, gradient)))
    # Check each shadow replacement against independent native Adam copies,
    # including both source tasks and their signed sum.
    rng = torch.Generator().manual_seed(712)
    clean = torch.randn((6, 512), generator=rng)*.01
    candidates = torch.randn((3, 6, 512), generator=rng)*.002
    counts = [10, 30, 12]
    weight = V.consistency_weight(config, 9)
    vectors = shadow_vectors(clean, candidates, counts, weight, state)
    assert torch.equal(vectors[0], torch.zeros_like(vectors[0]))
    w = torch.tensor(counts).repeat_interleave(2)/(2*sum(counts))
    f0 = (w[:, None]*(clean+weight*candidates[0])).sum(dim=0)
    base = native_change(model, optimizer, f0)
    max_shapley = 0.
    for k in (1, 2):
        for d in range(3):
            v0, v1 = (weight*w[a]*(candidates[k, a]-candidates[0, a]) for a in (2*d, 2*d+1))
            one = native_change(model, optimizer, f0+v0)
            two = native_change(model, optimizer, f0+v1)
            joint = native_change(model, optimizer, f0+v0+v1)
            expected = torch.stack((-.5*(one-base+joint-two), -.5*(two-base+joint-one)))
            max_shapley = max(max_shapley, check_close(vectors[k, 2*d:2*d+2], expected),
                              check_close(vectors[k, 2*d:2*d+2].sum(0), base-joint))
    assert equal_tree(model.state_dict(), model_copy)
    assert equal_tree(optimizer.state_dict(), old_optimizer)
    signed = adam_change(torch.tensor([.2, -.2]).repeat(256), zero_state)
    assert signed[0] < 0 and signed[1] > 0
    return dict(native_adam_max_residual=max_residual, task_allocation_max_residual=max_shapley,
                zero_state=True, nonzero_state=True, coupled_wd=True, bias_corrected=True,
                exact_state_unchanged=True)


def model_fixture(config, model, device, counts, generator):
    width = config["non_domain_width"]
    protected_width = 17 if width == 96 else 16
    embedding = torch.randn((sum(counts), width+protected_width), generator=generator,
                            device=device)*.2
    embedding.requires_grad_(True)
    domains = torch.repeat_interleave(torch.arange(3, device=device),
                                      torch.tensor(counts, device=device))
    masks = V.membership(domains)
    y = torch.randint(2, (len(domains), 2), generator=generator, device=device).float()
    target = V.clean_student_target(model, config["dataset"], embedding, masks)
    return embedding, masks, y, target


def check_model(device, profile):
    config = prov.config(profile, 2022)
    bundle = p.load_inputs(config["dataset"])
    model = V.initialize(bundle, config, device)
    shadows = V.Shadows(model, config)
    optimizer = V.baseline.make_optimizer(model, config)
    generator = torch.Generator(device=device).manual_seed(1142)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, .123)
    for layer in bias_layers(model):
        optimizer.state[layer.bias] = dict(step=torch.tensor(5.),
                                          exp_avg=torch.full_like(layer.bias, -.001),
                                          exp_avg_sq=torch.full_like(layer.bias, .0001))
    model.train()
    embedding, masks, y, target = model_fixture(config, model, device, [39, 37, 34], generator)
    state_before = copy.deepcopy(model.state_dict())
    grads_before = [parameter.grad.detach().clone() for parameter in model.parameters()]
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    shadows_before = [copy.deepcopy(shadow.state_dict()) for shadow in (shadows.fast.model, shadows.teacher.model)]
    random_before = rng_state(device)
    mode_before = [module.training for module in model.modules()]
    step = 3*config["steps_per_epoch"] + 1
    epoch = 4
    native = V.probe_direction(model, None, config, embedding, masks, target, None, epoch, step)
    _, native_radius = V.perturb(embedding, config["non_domain_width"], config["eps_rel"], native)
    radius, direction, probe = vat_probe(model, config, embedding, masks, target, epoch, step)
    assert torch.equal(radius, native_radius)
    assert equal_tree(direction, native)
    index, counts, support, full_indices = select_panel(config, masks, epoch, step,
                                                       include_full_indices=True)
    repeat, _, _ = select_panel(config, masks, epoch, step)
    assert torch.equal(index, repeat) and support == [32, 32, 32]
    assert torch.equal(index.sort().values, index)
    panel = embedding.detach()[index]
    panel_masks = masks[:, index]
    panel_r0 = radius[index]
    scales = candidate_scales(radius, probe)
    plus, minus, _ = alternatives(panel_r0, probe[index],
                                  scales=(scales[0][index], scales[1][index]))
    selected, _ = apply_actions(radius, probe, masks, [0, 1, 2], full_indices, scales=scales)
    selected_panel = selected[index]
    for d, candidate in enumerate((panel_r0, plus, minus)):
        check_exact(selected_panel[panel_masks[d]], candidate[panel_masks[d]],
                    f"{profile} sampled panel/mixed action domain={d}")
    width = config["non_domain_width"]
    residuals = []
    with eval_mode(model):
        clean, direct = panel_vjp(model, config["dataset"], panel, panel_masks, y[index],
                                  support, direct_check=True)
        residuals.append(check_close(clean, direct))
        for r in (panel_r0, plus, minus):
            perturbed = torch.cat((panel[:, :width]+r, panel[:, width:]), dim=1)
            assert torch.equal(perturbed[:, width:], panel[:, width:])
            g, direct = panel_vjp(model, config["dataset"], perturbed, panel_masks,
                                  target[index], support, direct_check=True)
            residuals.append(check_close(g, direct))
    assert torch.equal(target, V.clean_student_target(model, config["dataset"], embedding, masks))
    selector = Selector(config, "HIST", "A0.5", force_vat=True)
    # The mock commit represents an acknowledged successful real update.
    # No model training occurs in these fixtures.
    event_supports = []
    for offset in (0, 4, 8, 12):
        chosen, native_dir = selector.select(model, optimizer, embedding, masks, y, target,
                                             epoch, step+offset)
        assert not chosen.requires_grad
        assert torch.equal(chosen, vat_probe(model, config, embedding, masks, target, epoch, step+offset)[0])
        event = selector.decisions[-1]
        event_supports.append([event["variants"][v]["eligible"] for v in VARIANTS])
        assert all(selector.histories[v].q == [offset//4]*6 for v in VARIANTS)
        selector.commit()
    assert event_supports == [[False]*4, [False]*4, [True]*4, [True]*4]
    report = selector.end_epoch()
    assert report["panel_forwards"] == 16 and report["panel_vjps"] == 32
    for variant in VARIANTS:
        lag = report["variants"][variant]["lag"]
        assert lag["eligible_pairs"] == 1 and lag["possible_pairs"] == 3
        assert lag["events"][0]["source_step"] == step+8
        assert lag["events"][0]["target_step"] == step+12
        assert lag["events"][0]["scores"]["ACTUAL"] == [[0.]*5]*3
        assert lag["summary"]["arms"]["ACTUAL"]["all"]["decision"]["zero"] == [[1]*5]*3
        assert selector.histories[variant].q == [4]*6
    # Noneligible prior observation cannot be skipped over for a later lag pair.
    short_embedding, short_masks, short_y, short_target = model_fixture(
        config, model, device, [8, 0, 7], generator)
    with eval_mode(model):
        short_grad, short_direct, short_sum = panel_vjp(model, config["dataset"],
            short_embedding, short_masks, short_y, [8, 0, 7],
            direct_check=True, direct_sum_check=True)
    residuals.append(check_close(short_grad[:2], short_direct[:2]))
    assert torch.equal(short_grad[2:4], torch.zeros_like(short_grad[2:4]))
    excluded = short_grad[4:]
    excluded_direct = short_direct[4:]
    diff = (excluded-excluded_direct).abs()
    excluded_receipt = dict(
        support=7, elements=excluded.numel(), max_abs=float(diff.max()),
        max_relative=float((diff/excluded_direct.abs().clamp_min(1e-30)).max()),
        mean_mismatched_elements=int((diff > ATOL + RTOL*excluded_direct.abs()).sum()),
        sum_then_divide_max_abs=check_close(excluded, short_sum[4:]))
    partial_receipt = None
    if profile == "KR_R5":
        partial_index = torch.cat((index[:64], index[64:84]))
        with eval_mode(model):
            partial, partial_direct = panel_vjp(model, config["dataset"],
                embedding.detach()[partial_index], masks[:, partial_index], y[partial_index],
                [32, 32, 20], direct_check=True)
        partial_receipt = dict(support=[32, 32, 20],
                               max_abs=check_close(partial, partial_direct))
    fallback, _ = selector.select(model, optimizer, short_embedding, short_masks,
                                  short_y, short_target, epoch, step+16)
    expected, _, _ = vat_probe(model, config, short_embedding, short_masks,
                               short_target, epoch, step+16)
    assert torch.equal(fallback, expected)
    assert all(not selector.decisions[-1]["variants"][v]["eligible"] for v in VARIANTS)
    assert all(selector.histories[v].q == [4]*6 for v in VARIANTS)
    selector.commit()
    assert all(selector.histories[v].q == [5, 5, 4, 4, 4, 4] for v in VARIANTS)
    assert all(selector.previous[v] is None for v in VARIANTS)
    absent_report = selector.end_epoch()
    assert absent_report["variants"]["A0.5"]["lag"]["missing_pairs"] == 1
    assert not absent_report["variants"]["A0.5"]["lag"]["events"]
    # E4 non-scheduled batch is native VAT and does not generate panel/commit history.
    fresh = Selector(config, "RANDOM", "B0.25")
    assert fresh.histories["B0.25"].q == [0]*6
    off_radius, _ = fresh.select(model, optimizer, short_embedding, short_masks,
                                  short_y, short_target, epoch, step+1)
    assert torch.equal(off_radius, vat_probe(model, config, short_embedding, short_masks,
                                           short_target, epoch, step+1)[0])
    fresh.commit()
    assert fresh.end_epoch()["panel_forwards"] == 0
    # The whole selector is observational, including existing .grad fields.
    assert equal_tree(state_before, model.state_dict())
    assert equal_tree(grads_before, [parameter.grad for parameter in model.parameters()])
    assert equal_tree(optimizer_before, optimizer.state_dict())
    assert all(equal_tree(a, b.state_dict()) for a, b in zip(shadows_before,
                           (shadows.fast.model, shadows.teacher.model), strict=True))
    assert equal_tree(random_before, rng_state(device))
    assert [module.training for module in model.modules()] == mode_before
    # Validate schema serialization without NaNs or persisted tensor vectors.
    json.dumps(report, allow_nan=False)
    json.dumps(absent_report, allow_nan=False)
    return dict(width=width, vjp_max_abs_residual=residuals,
                exact_native_radius=True, exact_mode_and_rng=True,
                sampled_panel_mixed_candidates_exact=True,
                exact_parameters_grad_buffers_optimizer_ema=True,
                supported_counts=counts, panel_counts=support, missing_counts=[8, 0, 7],
                excluded_cell_vjp=excluded_receipt, valid_partial_vjp=partial_receipt,
                eligible_sequence=event_supports, lag_exact_four_steps=True,
                history_uncommitted_until_commit=True, natural_fallback_exact=True)


def run(device):
    device = torch.device(device)
    if device.type == "cuda":
        prov.require_lease()
    try:
        finite(torch.tensor([float("nan")]))
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Nonfinite observation was accepted")
    result = dict(shuffle=check_shuffle(), history=check_history(),
                  direction=check_direction_scoring(), nonfinite_rejected=True, profiles={})
    for profile in ("ML_A00", "KR_R5"):
        config = prov.config(profile, 2022)
        result["profiles"][profile] = dict(radius=check_radius(device, config),
                                           model=check_model(device, profile),
                                           adam=check_adam(device, config))
    return result
