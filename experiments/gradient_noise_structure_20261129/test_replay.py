"""Focused CPU checks. Real inputs are authenticated Train-only arrays."""
import copy
import math
from collections import OrderedDict

import numpy as np
import pytest
import torch

import diagnostics
from diagnostics import Audit, Layout, gradients, shadow_step, signs
from replay import (live_hashes, optimizer_schema, same_anchor, save, stop_controls, train_batch, verify_batch,
                    verify_epoch, verify_eval_omission)
from rv_stats import Ensemble, Moments, criterion, noise_gate, rng_key, s1_gate, seed64
from source import ANCHORS, BATCH, DATASETS, DIAGNOSED, LOSSES, SEEDS, IdentityError, Source


@pytest.fixture(scope='module')
def src():
    return Source()


@pytest.fixture(scope='module')
def natural(src):
    bundle, _ = src.train_bundle('movielens')
    p = src.protocol
    p.setup(2022, 'cpu')
    config = p.config('movielens', 'AXIS-IID2')
    m = p.make_model(bundle, p.load_protocol()['datasets']['movielens']['source'])
    ema = copy.deepcopy(m).requires_grad_(False)
    adam = p.optimizer(m, config)
    loader = torch.Generator().manual_seed(2022+11000)
    order = torch.randperm(len(bundle.train_y), generator=loader).numpy()
    x, y = train_batch(bundle, order[:48], 'cpu')
    return bundle, m, ema, adam, loader, order, x, y


def test_pinned_data_and_receipts(src):
    assert len(src.files) == 79
    assert len(src.modules) >= 30
    assert all(v['absolute_path'].startswith(str(src.root)) for v in src.modules.values())
    for d in DATASETS:
        bundle, data = src.train_bundle(d)
        assert all('features.json' in path or '/train_' in path for path in data['data_opened'])
        assert all(not a.flags.writeable for a in (bundle.train_x, bundle.train_y, bundle.train_row_ids))
        for arm in ('AXIS-IID2', 'AXIS-EVEN'):
            for seed in SEEDS:
                j, result, epochs = src.trajectory(d, arm, seed)
                for epoch in (1, *ANCHORS, *result['selected_epochs'].values()):
                    b = src.batches(epochs[epoch])
                    assert len(b) == j['config']['steps_per_epoch']
                    assert b[-1]['ledger']['B'] == data['tail']
                    assert b[-1]['global_step'] == epochs[epoch]['global_step']
    assert 'retired_cycle05' in stop_controls()


def test_natural_fixture_canonical_order_and_eval_omission(src, natural):
    bundle, m, ema, adam, loader, order, x, y = natural
    p = src.protocol
    j, result, epochs = src.trajectory('movielens', 'AXIS-IID2', 2022)
    b = src.batches(epochs[1])
    assert p.state_digest(m.state_dict()) == result['initial_hash']
    assert p.state_digest(bundle.train_row_ids[order]) == epochs[1]['epoch_order_hash']
    assert p.state_digest(loader.get_state()) == epochs[1]['loader_hash']
    for i in (0, 1):
        assert p.state_digest(bundle.train_row_ids[order[i*BATCH:(i+1)*BATCH]]) == b[i]['row_order_hash']
    before = live_hashes(p, m, ema, adam, loader, 'cpu')
    assert set(verify_eval_omission(src, m, ema, x, 'cpu')) == {'online', 'fixed_ema'}
    assert live_hashes(p, m, ema, adam, loader, 'cpu') == before


def test_clock_support_and_numerical_gates(src):
    job, _, a = src.trajectory('movielens', 'AXIS-IID2', 2022)
    epoch = 10
    expected = a[epoch]
    step = expected['global_step']
    batches = src.batches(expected)
    context = dict(dataset='movielens', seed=2022, epoch=epoch, batch=1, global_step=batches[0]['global_step'],
                   diagnose=epoch in DIAGNOSED)
    verify_batch(batches[0], batches[0], context)
    hashes = {k: v for k, v in expected.items() if k.endswith('_hash')}
    assert verify_epoch(epoch, step, job['config'], expected, hashes, batches, batches)['identity'] == 'EXACT_FINGERPRINT_REPLAY'
    hashes['optimizer_hash'] = 'different'
    report = verify_epoch(epoch, step, job['config'], expected, hashes, batches, batches)
    assert report['identity'] == 'SAME_PROTOCOL_NON_BITWISE_REPLAY'
    assert report['differences'] == ['optimizer']
    with pytest.raises(IdentityError, match='epoch clock'):
        verify_epoch(epoch, step-1, job['config'], expected, hashes, batches, batches)
    bad = [{**r, 'loss': r['loss']+.01} for r in batches]
    with pytest.raises(IdentityError, match='epoch Train BCE'):
        verify_epoch(epoch, step, job['config'], expected, hashes, bad, batches)


def test_source_clean_and_task_additivity(src, natural):
    _, model, ema, opt, loader, _, x, y = natural
    p, core = src.protocol, src.core
    before = live_hashes(p, model, ema, opt, loader, 'cpu')
    counts = dict(audit_forward_calls=0, audit_backward_calls=0)
    zero, *_ = core.make_views(model, x, y, .03, force_zero=True)
    assert all(not d.count_nonzero() for d in zero)
    fallback, clean_grad, _ = gradients(core, model, x, y, None, True, counts)
    ordinary = torch.nn.functional.binary_cross_entropy(model(x), y)
    plain = torch.autograd.grad(ordinary, tuple(model.parameters()), allow_unused=True)
    assert all(loss == ordinary.item() for loss in fallback.values())
    assert all(a is None and b is None or a is not None and b is not None and torch.equal(a, b)
               for a, b in zip(clean_grad, plain, strict=True))
    deltas, *_ = core.make_views(model, x, y, .03)
    even = core.make_replicas(deltas, 'AXIS-EVEN', {})[0]
    identity = ('movielens', 2022, 'AXIS-IID2', 10, 200, 'row-hash')
    iid, _ = signs(deltas, identity, 'fit', 0)
    _, ref_grad, ref_parts = gradients(core, model, x, y, even, False, counts, True)
    _, iid_grad, iid_parts = gradients(core, model, x, y, iid, False, counts, True)
    layout = Layout(model.named_parameters(), ref_grad)
    layout.check_mask(iid_grad)
    target = layout.pack(iid_grad)-layout.pack(ref_grad)
    from_parts = sum(layout.pack(a, task=True)-layout.pack(b, task=True)
                     for a, b in zip(iid_parts, ref_parts, strict=True))
    assert np.linalg.norm(target-from_parts) < 5e-7
    for t, parts in enumerate(iid_parts):
        opposite = [(g, name) for (name, _), g in zip(model.named_parameters(), parts, strict=True)
                    if name.startswith(('tower.', 'gate.')) and (int(name.split('.')[1])//3 != t)]
        assert opposite and all(g is None or torch.count_nonzero(g) == 0 for g, _ in opposite)
    # A final tower bias changes only logits, so detached gates and ReLU masks are frozen.
    name, bias = next((name, p) for name, p in model.named_parameters() if name == 'tower.0.3.bias')
    g = dict(zip(dict(model.named_parameters()), iid_grad, strict=True))[name].item()
    original, eps = bias.item(), .005
    try:
        with torch.no_grad():
            bias.fill_(original+eps)
            plus = core.losses(model, x, y, iid)[0].item()
            bias.fill_(original-eps)
            minus = core.losses(model, x, y, iid)[0].item()
    finally:
        with torch.no_grad():
            bias.fill_(original)
    assert math.isclose((plus-minus)/(2*eps), g, rel_tol=.002, abs_tol=1e-5)
    assert live_hashes(p, model, ema, opt, loader, 'cpu') == before
    assert all(p.grad is None for p in model.parameters())


def test_shadow_adam_existing_zero_and_naturally_absent(src):
    model = torch.nn.ParameterDict(OrderedDict((name, torch.nn.Parameter(torch.tensor([value])))
                       for name, value in zip(('active', 'zero', 'absent', 'lazy', 'new'), (1., 2., 3., 4., 5.))))
    config = src.protocol.config('movielens', 'AXIS-IID2')
    opt = src.protocol.optimizer(model, config)
    for name in ('active', 'zero', 'absent'):
        model[name].grad = torch.ones_like(model[name])
    opt.step()
    opt.zero_grad(set_to_none=True)
    optimizer_schema(model, opt, config, dict(active=1, zero=1, absent=1, lazy=0, new=0), finite=True)
    expected, expected_opt = copy.deepcopy((model, opt))
    grads = tuple(torch.tensor([v]) if v is not None else None for v in (.1, 0., None, None, 0.))
    for p, g in zip(expected.parameters(), grads, strict=True):
        p.grad = g
    expected_opt.step()
    sh, sopt = shadow_step(model, opt, grads)
    digest = src.protocol.state_digest
    assert digest(sh.state_dict()) == digest(expected.state_dict())
    assert digest(sopt.state_dict()) == digest(expected_opt.state_dict())
    assert sh['zero'].item() != model['zero'].item()
    assert sh['new'].item() != model['new'].item()
    assert sh['absent'].item() == model['absent'].item()
    assert sh['lazy'] not in sopt.state


def test_stream_separation_and_statistical_gates():
    identity = ('movielens', 2022, 'AXIS-IID2', 10, 200, 'row-hash')
    keys = {rng_key(identity, purpose, None, 0, task, replica)
            for purpose in ('fit', 'iid-reference', 'candidate-control')
            for task in range(2) for replica in range(2)}
    assert len({seed64(key) for key in keys}) == len(keys) == 12
    state = torch.get_rng_state()
    delta = [torch.ones((128, 1)), torch.ones((128, 1))]
    a, _ = signs(delta, identity, 'fit', 0)
    b, _ = signs(delta, identity, 'fit', 0)
    c, _ = signs(delta, identity, 'iid-reference', 0)
    assert all(torch.equal(v, w) for p, q in zip(a, b) for v, w in zip(p, q))
    assert all(not torch.equal(v, w) for p, q in zip(a, c) for v, w in zip(p, q))
    assert torch.equal(torch.get_rng_state(), state)
    groups = {'g': np.arange(2)}
    moments, bad_loss, zero_loss = Moments(2), Moments(1), Moments(1)
    for draw in range(64):
        moments.add(np.array([1e-5, -1e-5])*(-1)**(draw//16))
        zero_loss.add([0.])
        bad_loss.add([.01])
    gen = np.random.default_rng(4)
    assert s1_gate(moments, zero_loss, 1., groups, gen)['status'] == 'S1_PASS'
    assert s1_gate(moments, bad_loss, 1., groups, gen)['status'] == 'S1_MEAN_MISMATCH'
    for level in ('global', 'group', 'coordinate'):
        assert noise_gate(moments, moments, moments, groups, level)['passed']
    other = Moments(2)
    for draw in range(64):
        other.add(np.array([1e-3, -1e-3])*(-1)**(draw//16))
    assert not noise_gate(moments, moments, other, groups, 'global')['passed']
    ref, equal, different = (Ensemble(2) for _ in range(3))
    for j in range(64):
        for e, scale in ((ref, 1.), (equal, 1.), (different, 2.)):
            e.add(np.array([scale, -scale]), {'global/D_square': scale**2, 'g/D_square': scale**2,
                                              'global/D_cosine': 0., 'm_square': 1., 'v_square': 1.})
    floors = dict.fromkeys(('global', 'g', 'm_square', 'v_square'), 1e-12)
    assert criterion(ref, equal, groups, floors, [], gen)['status'] == 'SUFFICIENT'
    assert criterion(ref, different, groups, floors, [], gen)['status'] == 'REJECTED'


def test_s2_reference_split_failure_withholds_rejection():
    ref, candidate = Ensemble(2), Ensemble(2)
    for draw in range(64):
        for ensemble, scale in ((ref, 1. if draw < 32 else 2.), (candidate, 4.)):
            ensemble.add(np.array([scale, -scale]), {'global/D_square': scale**2, 'global/D_cosine': 0.,
                                                     'm_square': 1., 'v_square': 1.})
    floors = dict.fromkeys(('global', 'm_square', 'v_square'), 1e-12)
    result = criterion(ref, candidate, {}, floors, [], np.random.default_rng(4))
    assert result['metrics']['global/D_square']['lower'] > 1
    assert not result['split_pass']
    assert result['status'] == 'UNRESOLVED'


def test_s1_early_zero_exclusion_withholds_s2(monkeypatch):
    model = torch.nn.Linear(1, 1, bias=False)
    reports = {}
    guard = lambda: None

    class FixtureAudit(Audit):
        def __init__(self, *_):
            self.layout = Layout(model.named_parameters(), (torch.ones_like(model.weight),))
            self.fit, self.fit_loss = Moments(1), Moments(1)
            self.base = np.ones(1)
            self.even_loss = {'loss': 1.}
            self.zero = False
            self.identity = ('movielens', 2022, 'AXIS-IID2', 10, 200, 'row-hash')
            self.s1_looks, self.task_records, self.key_fields = [], [], []
            self.sample_idx, self.probe, self.counts = {}, {}, {}
            self.y = [0.]
            self.guard = guard

        def paired_gradients(self, purpose, draw, tasks=False):
            gap = 2**-17 if draw < 64 else -2**-17 if draw < 128 else 0.
            grad = torch.full_like(model.weight, 1+2**-17*(-1)**(draw//16))
            return {'loss': 1+gap}, (grad,), (), {}

        def s2(self, n):
            pytest.fail('S2 ran after a bounded zero-excluding S1 look')

    monkeypatch.setattr(diagnostics, 'Audit', FixtureAudit)
    diagnostics.audit(None, model, None, None, None, None, None, dict(identity='fixture', epoch=10),
                      dict(key='fixture'), reports.__setitem__, guard, lambda _: None,
                      dict, {}, False, RuntimeError)
    s1 = reports['S1']
    first, second = s1['fit_looks'][:2]
    assert first['K'] == 64 and first['zero_excluding_within_tolerance']
    assert second['K'] == 128 and second['relative_loss_interval999'] == [0., 0.]
    assert second['precision_gate'] and second['zero_compatible'] and second['within_material_tolerances']
    assert second['pending_direct_source_investigation'] and second['status'] == 'S1_UNRESOLVED'
    assert s1['requires_h5_audit'] and s1['status'] == 'S1_UNRESOLVED'
    assert reports['S2']['status'] == 'S2_GATED_S1'


def test_restart_reuses_only_matching_anchor(src, tmp_path):
    p = src.protocol
    config = p.config('movielens', 'AXIS-IID2')
    model = torch.nn.Linear(1, 1, bias=False)
    opt = p.optimizer(model, config)
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    schema = optimizer_schema(model, opt, config, {'weight': 1}, finite=True)
    ema = copy.deepcopy(model)
    loader = torch.Generator()
    hashes = live_hashes(p, model, ema, opt, loader, 'cpu')
    identity = dict(identity='EXACT_FINGERPRINT_REPLAY', epoch=10, step=200, current=hashes, historical=hashes,
                    batches={'gradient': 'fixed1', 'readout': 'fixed2'}, adam_schema=schema)
    manifest = dict(job={'key': 'fixture'}, source_hash='source', design_sha256='design',
                    implementation_sha256='implementation', data={}, smoke=False)
    anchor = tmp_path/'E10'
    save(tmp_path/'REPLAY_MANIFEST.json', manifest, immutable=True)
    save(anchor/'IDENTITY.json', identity, immutable=True)
    bound = dict(anchor_epoch=10, formal_key='fixture', live_hashes_before=hashes, live_hashes_after=hashes)
    s1, s2 = (dict(status=status, **bound) for status in ('S1_PASS', 'S2_SUFFICIENT'))
    for name, report in (('S1', s1), ('S2', s2)):
        save(anchor/f'{name}.json', report, immutable=True)

    assert same_anchor(anchor, identity, manifest) == (s1, s2)
    with torch.no_grad():
        opt.state[model.weight]['exp_avg'].add_(1.)
    changed = {**identity, 'current': live_hashes(p, model, ema, opt, loader, 'cpu')}
    assert changed['current']['optimizer_hash'] != hashes['optimizer_hash']
    assert same_anchor(anchor, changed, manifest) is None


def test_smoke_callback_on_cpu_natural_fixture(src, natural):
    _, m, ema, opt, loader, _, x, y = natural
    p = src.protocol
    job, *_ = src.trajectory('movielens', 'AXIS-IID2', 2022)
    count = dict(audit_forward_calls=0, audit_backward_calls=0)
    identity = dict(epoch=10, step=200, batches=dict(gradient=dict(row_digest='fixture')))
    before = live_hashes(p, m, ema, opt, loader, 'cpu')
    a = Audit(src.core, m, opt, x, y, x, y, identity, job, lambda: None, lambda _: None, count)
    _, g, _, _ = a.paired_gradients('fit', 0)
    a.s2_setup()
    contrast, values = a.measure_shadow(g)
    assert contrast.shape == (a.layout.dimension,)
    assert np.isfinite(contrast).all()
    assert values['global/D_square'] >= 0.
    assert live_hashes(p, m, ema, opt, loader, 'cpu') == before


def test_higher_trigger_masks_and_block_uncertainty():
    from higher import bound_absolute, implicated, tails

    groups = {'groups_a': np.arange(3), 'groups_b': np.arange(3, 6)}
    assert implicated({'groups_a/D_mean_distance': {'lower': 2.}}, groups)[0] == ['groups_a']
    assert implicated({'global/D_mean_distance': {'lower': 2.}}, groups)[0] == list(groups)
    assert implicated({'d0t1/logit_square': {'lower': 2.}}, groups)[0] == []
    assert bound_absolute(.25, [.25]*16, 8)['simultaneous95_absolute_lower'] == .25
    data = np.tile([[-4., 4.], [0., 0.], [0., 0.], [4., -4.]], (16, 1))
    assert np.array_equal(tails(data, [1., 1.]), [.5, .25, .25])
