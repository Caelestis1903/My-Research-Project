import math

import pytest
import torch

from experiments.mdmt_t1_selective_history.policy import Policy, rank_correct_totals


def example(domains, single_class=False):
    d = torch.tensor(domains, dtype=torch.long)
    masks = torch.arange(3)[:, None] == d
    labels = (torch.arange(len(d))[:, None].expand(-1, 2) % 2).float()
    if single_class:
        labels.zero_()
    student = (1. - 2. * labels) * 2.
    teacher = -student
    return d, masks, labels, student, teacher


def observe(policy, step, values):
    d, masks, y, student, teacher = values
    return policy.observe_clean(student, teacher, y, masks, d, step)


def test_prequential_support_and_transactional_decay():
    policy = Policy(4, .5, .5, "bce", "cpu")
    previous = policy.read_previous(4, 13)
    assert not policy.decide(previous).any()
    values = example([0] * 128 + [1] * 128)
    obs = observe(policy, 13, values)
    assert torch.count_nonzero(policy.state) == 0
    assert not policy.decide(previous).any()
    with pytest.raises(ValueError):
        policy.read_previous(4, 14)
    policy.discard()
    assert policy.last_step == 12 and torch.count_nonzero(policy.state) == 0
    observe(policy, 13, values)
    policy.commit()
    prior = policy.read_previous(4, 14)
    assert policy.decide(prior)[:2].all() and not policy.decide(prior)[2].any()
    assert torch.equal(prior.W, obs.n)
    assert torch.equal(prior.Q, obs.n)
    assert torch.equal(prior.n_eff, obs.n)
    assert torch.equal(prior.positive[:2], torch.full((2, 2), 64., dtype=torch.float64))
    # A new single-domain batch must decay every unseen cell, including Q.
    before = policy.state.clone()
    new_obs = observe(policy, 14, example([2] * 128))
    assert torch.equal(policy.state, before)
    policy.commit()
    assert torch.allclose(policy.state[:2, :, 0], before[:2, :, 0] * policy.alpha)
    assert torch.allclose(policy.state[:2, :, 1], before[:2, :, 1] * policy.alpha**2)
    assert torch.equal(policy.state[2, :, 0], new_obs.n[2])
    assert torch.equal(policy.j[:2], torch.full((2, 2), 13))
    # Crossing an epoch boundary must preserve evidence; old age is rejected.
    observe(policy, 15, example([2] * 128))
    policy.commit()
    previous = policy.read_previous(4, 16)
    assert previous.reasons[:2, :, 4].all()
    observe(policy, 16, example([2] * 128))
    policy.commit()
    next_epoch = policy.read_previous(5, 17)
    assert next_epoch.age[2].eq(1).all()
    assert next_epoch.W[2].gt(128).all()


def test_tie_classes_initial_mass_and_lag():
    policy = Policy(2, 1., .99, "bce", "cpu")
    d, masks, y, student, _ = example([0] * 512)
    policy.observe_clean(student, student, y, masks, d, 7)
    policy.commit()
    previous = policy.read_previous(4, 8)
    assert previous.R[0].eq(0).all() and previous.H[0].eq(0).all()
    assert previous.reasons[0, :, 5].all()
    assert not policy.decide(previous).any()
    # Supply changed current labels and logits after reading the previous gate.
    old_action = policy.decide(previous).clone()
    policy.observe_clean(student, -student, 1. - y, masks, d, 8)
    assert torch.equal(policy.decide(previous), old_action)
    policy.discard()
    # Exact half-mass boundary is eligible; a tie still closes the gate.
    boundary = Policy(1, 1., math.nextafter(2. ** (-1. / 4.), 0.), "bce", "cpu")
    boundary.last_step = 4
    boundary.state[..., 0:2] = 128.
    boundary.state[..., 4:6] = 64.
    boundary.j[:] = 4
    prior = boundary.read_previous(5, 5)
    assert math.isclose(prior.initial_mass, .5, rel_tol=1e-15)
    assert prior.available.all()
    assert not boundary.decide(prior).any()


def test_exact_rank_ties_and_rank_missing_class_decay():
    logits = torch.tensor([[0., 1.], [0., 0.], [1., 0.], [2., -1.], [-1., 2.], [5., 5.]])
    labels = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [1., 0.], [0., 0.]])
    domains = torch.tensor([0, 0, 0, 0, 1, 2])
    masks = torch.arange(3)[:, None] == domains
    actual = rank_correct_totals(logits, labels, masks, domains)
    expected = torch.zeros((3, 2), dtype=torch.float64)
    for d in range(3):
        for t in range(2):
            positives = [float(logits[i, t]) for i in range(len(logits)) if domains[i] == d and labels[i, t] == 1.]
            negatives = [float(logits[i, t]) for i in range(len(logits)) if domains[i] == d and labels[i, t] == 0.]
            expected[d, t] = sum(float(a > b) + .5 * float(a == b) for a in positives for b in negatives)
    assert torch.equal(actual, expected)
    policy = Policy(4, 1., .5, "rank", "cpu")
    obs = observe(policy, 13, example([0] * 128))
    policy.commit()
    prior = policy.read_previous(4, 14)
    assert torch.equal(prior.C[0], obs.pairs[0])
    assert prior.rank[0].eq(1.).all() and policy.decide(prior)[0].all()
    before = policy.state.clone()
    before_j = policy.j.clone()
    observe(policy, 14, example([0] * 200, single_class=True))
    policy.commit()
    decay = torch.tensor([policy.alpha, policy.alpha**2] + [policy.alpha] * 6, dtype=torch.float64)
    assert torch.allclose(policy.state, before * decay)
    assert torch.equal(policy.j, before_j)


def test_nonfinite_observation_is_rejected():
    policy = Policy(2, .25, .5, "bce", "cpu")
    d, masks, y, student, teacher = example([0, 1, 2])
    student[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Nonfinite"):
        policy.observe_clean(student, teacher, y, masks, d, 7)
    assert policy.pending is None and policy.last_step == 6
