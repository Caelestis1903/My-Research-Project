"""Live fixed-state loss, gradient and shadow-Adam diagnostics."""
import copy
import math
import time

import numpy as np
import torch

from rv_stats import (BLOCKS, LEVELS, LOOKS, RNG_VERSION, Ensemble, Moments, criterion, generator,
                      ensemble_summary, noise_gate, rng_key, s1_gate, seed64, target_variance, t_interval)
from source import require


def parameter_group(name):
    prefix = name.split('.')[0]
    return {
        'embedding': 'embeddings',
        'shared_weight': 'shared_star_skip', 'shared_bias': 'shared_star_skip',
        'slot_weight': 'shared_star_skip', 'slot_bias': 'shared_star_skip',
        'star_mlp': 'shared_star_skip', 'skip_conn': 'shared_star_skip',
        'expert': 'shared_experts', 'domain_expert': 'domain_task_experts',
        'task_expert': 'domain_task_experts', 'gate': 'gates', 'tower': 'towers',
    }.get(prefix, 'other')


class Layout:
    def __init__(self, named, gradient):
        self.named = list(named)
        self.active = tuple(g is not None for g in gradient)
        self.records = []
        ranges = {}
        offset = 0
        for (name, param), g in zip(self.named, gradient, strict=True):
            group = parameter_group(name)
            last = offset+(param.numel() if g is not None else 0)
            self.records.append(dict(name=name, group=group, shape=list(param.shape), dtype=str(param.dtype),
                                     none=g is None, explicit_zeros=int((g == 0).sum()) if g is not None else None,
                                     first_coordinate=offset, last_coordinate_exclusive=last))
            if g is not None:
                ranges.setdefault(group, []).append(np.arange(offset, last))
            offset = last
        self.dimension = offset
        self.groups = {k: np.concatenate(v) for k, v in ranges.items()}
        require(sum(map(len, self.groups.values())) == offset, 'gradient group coverage')

    def check_mask(self, gradient):
        require(tuple(g is not None for g in gradient) == self.active, 'IID2/EVEN None-mask mismatch')

    def pack(self, tensors, *, task=False):
        parts = []
        for (_, p), on, val in zip(self.named, self.active, tensors, strict=True):
            if on and val is None:
                require(task, 'missing active gradient in flattening')
                val = torch.zeros_like(p)
            if on:
                parts.append(val.detach().flatten())
        if not parts:
            return np.empty(0)
        return torch.cat(parts).to(device='cpu', dtype=torch.float64).numpy()

    def unpack(self, vector):
        out = []
        for (_, p), rec in zip(self.named, self.records):
            lo, hi = rec['first_coordinate'], rec['last_coordinate_exclusive']
            out.append(torch.as_tensor(vector[lo:hi], device=p.device, dtype=p.dtype).reshape_as(p) if hi > lo else None)
        return tuple(out)


def signs(deltas, identity, purpose, draw, keep_signs=False, level=None):
    pairs = []
    diagnostics = []
    for t, delta in enumerate(deltas):
        task = []
        raw = []
        for replica in range(2):
            key = rng_key(identity, purpose, level, draw, t, replica)
            gen = torch.Generator(device=delta.device).manual_seed(seed64(key))
            sign = torch.randint(0, 2, (len(delta), 1), dtype=torch.int64, device=delta.device,
                                 generator=gen).to(torch.float32).mul_(2).sub_(1)
            task.append(delta*sign)
            raw.append(sign)
        pairs.append(tuple(task))
        if keep_signs:
            diagnostics.append(dict(positive_fraction=[float((r > 0).float().mean()) for r in raw],
                                    replica_sign_agreement=float((raw[0] == raw[1]).float().mean())))
    return pairs, diagnostics


def gradients(core, model, x, y, replicas, zero, counts, tasks=False):
    params = tuple(model.parameters())
    total, clean, view, _, task_losses = core.losses(model, x, y, replicas, zero)
    counts['audit_forward_calls'] += 1 if zero else 5
    g = torch.autograd.grad(total, params, allow_unused=True, retain_graph=tasks and not zero)
    counts['audit_backward_calls'] += 1
    out_tasks = []
    if tasks and not zero:
        for i, pair in enumerate(task_losses):
            out_tasks.append(torch.autograd.grad(.0625*(pair[0]+pair[1]), params,
                                                 retain_graph=i == 0, allow_unused=True))
            counts['audit_backward_calls'] += 1
    values = dict(loss=float(total.detach()), clean_loss=float(clean.detach()), view_loss=float(view.detach()))
    require(all(math.isfinite(v) for v in values.values()) and
            all(gv is None or bool(gv.isfinite().all()) for gv in g), 'nonfinite fixed-state loss or gradient')
    return values, g, out_tasks


def shadow_step(model, optimizer, grad):
    """Use real Adam on cloned tensors with the actual live per-parameter state."""
    shadow, adam = copy.deepcopy((model, optimizer))
    original = list(model.named_parameters())
    named = list(shadow.named_parameters())
    require([name for name, _ in original] == [name for name, _ in named], 'shadow named parameter order')
    cloned = {id(p): dest for (_, p), (_, dest) in zip(original, named, strict=True)}
    for source, target in zip(optimizer.param_groups, adam.param_groups, strict=True):
        require(all(cloned[id(p)] is q for p, q in zip(source['params'], target['params'], strict=True)),
                'shadow optimizer name mapping')
    for ((name, old), (_, new), g) in zip(original, named, grad, strict=True):
        require((old in optimizer.state) == (new in adam.state), name, 'shadow lazy state')
        new.grad = None if g is None else g.detach().clone()
    adam.step()
    for (_, old), (name, new), g in zip(original, named, grad, strict=True):
        state, fresh = optimizer.state.get(old), adam.state.get(new)
        if g is None:
            require((state is None and fresh is None) or
                    (state is not None and fresh is not None and
                     torch.equal(fresh['step'], state['step']) and torch.equal(new, old)),
                    name, 'absent gradient updated state')
        else:
            require(fresh['step'].item() == (0 if state is None else state['step'].item())+1,
                    name, 'shadow step counter')
    return shadow, adam


class Audit:
    def __init__(self, core, model, optimizer, x, y, rx, ry, identity, job, guard, allocation, counts):
        self.core = core
        self.model = model
        self.optimizer = optimizer
        self.x, self.y, self.rx, self.ry = x, y, rx, ry
        self.guard, self.allocation, self.counts = guard, allocation, counts
        self.named = list(model.named_parameters())
        self.identity = (job['dataset'], job['seed'], job['arm'], identity['epoch'], identity['step'],
                         identity['batches']['gradient']['row_digest'])
        self.key_fields = ['version', 'dataset', 'seed', 'source_arm', 'anchor_epoch', 'global_step', 'row_digest',
                           'purpose', 'level', 'draw', 'task', 'replica']
        self.deltas, _, self.probe, *_ = core.make_views(model, x, y, .03)
        counts['audit_forward_calls'] += 1
        counts['audit_backward_calls'] += 2
        self.zero = all(not torch.count_nonzero(delta) for delta in self.deltas)
        self.replicas = None if self.zero else core.make_replicas(self.deltas, 'AXIS-EVEN', {})[0]
        self.even_loss, self.even, tasks = gradients(core, model, x, y, self.replicas, self.zero, counts, tasks=True)
        self.layout = Layout(self.named, self.even)
        self.base = self.layout.pack(self.even)
        self.tasks = [self.layout.pack(g, task=True) for g in tasks]
        self.fit = Moments(self.layout.dimension)
        self.fit_loss = Moments(1)
        self.task_records = []
        self.sample_idx = {
            key: np.sort(generator(self.identity, 'coordinate-sample', key).choice(idx, size=min(256, len(idx)), replace=False))
            for key, idx in self.layout.groups.items()
        }
        self.sample_rows = {key: [] for key in self.sample_idx}
        self.s1_looks = []
        self.reference_samples = {key: [] for key in self.sample_idx}
        self.readout = 'online Train next-step shadow Adam'

    def paired_gradients(self, purpose, draw, tasks=False, level=None):
        replicas, sign_info = signs(self.deltas, self.identity, purpose, draw, keep_signs=tasks, level=level)
        losses, g, parts = gradients(self.core, self.model, self.x, self.y, replicas, False, self.counts, tasks)
        self.layout.check_mask(g)
        return losses, g, parts, sign_info

    def fit_to(self, n):
        before = time.perf_counter()
        while self.fit.n < n:
            self.guard()
            draw = self.fit.n
            values, g, parts, signs_info = self.paired_gradients('fit', draw, tasks=draw < 16)
            e = self.layout.pack(g)-self.base
            self.fit.add(e)
            self.fit_loss.add([(values['loss']-self.even_loss['loss'])/max(abs(self.even_loss['loss']), 1e-12)])
            for key, idx in self.sample_idx.items():
                self.sample_rows[key].append(e[idx])
            if parts:
                task = [self.layout.pack(v, task=True)-d for v, d in zip(parts, self.tasks, strict=True)]
                self.task_records.append(dict(draw=draw, signs=signs_info, tasks=[
                    dict(total_l2=float(np.linalg.norm(v)), group_rms={k: float(np.sqrt(np.mean(v[idx]**2)))
                         for k, idx in self.layout.groups.items()},
                         none_parameters=[name for (name, _), g in zip(self.named, part) if g is None])
                    for v, part in zip(task, parts)], additivity_error_l2=float(np.linalg.norm(task[0]+task[1]-e))))
            self.counts['fit_draws'] = self.counts.get('fit_draws', 0)+1
            self.guard()
        result = s1_gate(self.fit, self.fit_loss, float(np.linalg.norm(self.base)), self.layout.groups,
                         generator(self.identity, 'mean-multiplier', None, n))
        result['seconds'] = time.perf_counter()-before
        self.s1_looks.append(result)
        result['pending_direct_source_investigation'] = any(
            look['zero_excluding_within_tolerance'] for look in self.s1_looks)
        if result['pending_direct_source_investigation'] and result['status'] == 'S1_PASS':
            result['status'] = 'S1_UNRESOLVED'
        return result

    def sample_summary(self):
        v = self.fit.variance()
        summaries = {}
        for name, idx in self.sample_idx.items():
            e = np.asarray(self.sample_rows[name])
            group = self.layout.groups[name]
            positive_variance = v[group][v[group] > 0]
            cuts = np.quantile(positive_variance, [.25, .5, .75]).tolist() if positive_variance.size else []
            positive = v[idx] > 0
            row = dict(flat_coordinates=idx.tolist(), variance=v[idx].tolist(), group_variance_quartiles=cuts,
                       variance_band=np.where(positive, np.searchsorted(cuts, v[idx])+1, 0).tolist())
            if positive.any():
                centered = e[:, positive]-e[:, positive].mean(axis=0)
                z = centered/np.sqrt(v[idx][positive])
                sin = np.sign(z)
                agreements = (sin[:-1:2] == sin[1::2]).mean()
                row.update(mean_coordinate_skew=float((z**3).mean()), mean_coordinate_excess_kurtosis=float((z**4).mean()-3),
                           standardized_quantiles=np.quantile(z, [.01, .05, .5, .95, .99]).tolist(),
                           centered_independent_draw_sign_agreement=float(agreements),
                           absolute_tail_gt2=float((np.abs(z) > 2).mean()),
                           positive_tail_gt2=float((z > 2).mean()), negative_tail_lt_minus2=float((z < -2).mean()))
            summaries[name] = row
        return summaries

    def report_s1(self, status):
        return dict(status=status, readout='online Train fixed-state source gradient', identity_fields=self.identity,
                    rng_key_fields=self.key_fields, rng_version=RNG_VERSION, empty_field='~',
                    rng_seed='SHA-256 first eight bytes, little-endian unsigned',
                    rng_purposes=['fit', 'iid-reference', 'candidate-control', 'coordinate-sample',
                                  'mean-multiplier', 'output-bootstrap', 'l4-fit-sketch', 'iid-confirmation'],
                    B=len(self.y), loss=self.even_loss, even_gradient_l2=float(np.linalg.norm(self.base)),
                    probe=self.probe, zero_branch=self.zero, layout=self.layout.records,
                    fit_looks=self.s1_looks, task_descriptives=self.task_records,
                    requires_h5_audit=(status == 'S1_MEAN_MISMATCH' or bool(
                        self.s1_looks and self.s1_looks[-1]['pending_direct_source_investigation'])),
                    sampled_coordinates=self.sample_summary() if self.fit.n else {})

    @torch.no_grad()
    def response(self, model):
        model.eval()
        probability, logits, _ = self.core.forward(model, self.rx)
        self.counts['audit_forward_calls'] += 1
        return probability.double(), logits.double()

    def shadow(self, grad):
        sh, adam = shadow_step(self.model, self.optimizer, grad)
        update = []
        first = []
        second = []
        for old, new, active in zip(self.model.parameters(), sh.parameters(), self.layout.active, strict=True):
            state = adam.state.get(new)
            update.append(new.detach()-old.detach() if active else None)
            first.append(state['exp_avg'] if active else None)
            second.append(state['exp_avg_sq'] if active else None)
        values = tuple(self.layout.pack(v) for v in (update, first, second))
        probabilities, logits = self.response(sh)
        return values, probabilities, logits

    def s2_setup(self):
        self.even_shadow, self.even_probability, self.even_logits = self.shadow(self.even)
        repeat = self.shadow(self.even)
        self.cell_indices, self.pairs, self.cell_support = {}, {}, {}
        for d in range(3):
            for t in range(2):
                cell = f'd{d}t{t}'
                rows = torch.nonzero(self.rx[-1] == d).flatten()
                pos, neg = (rows[self.ry[rows, t] == label][:1024] for label in (1, 0))
                n = min(len(neg), len(pos))
                item = dict(rows=len(rows), positive=int((self.ry[rows, t] == 1).sum()),
                            negative=int((self.ry[rows, t] == 0).sum()), pair_count=n)
                if n:
                    l, r = pos[:n], neg[:n]
                    margins = self.even_logits[l, t]-self.even_logits[r, t]
                    self.cell_indices[cell] = (rows, t)
                    self.pairs[cell] = (l, r, margins.sign())
                    item['baseline_margins'] = margins.tolist()
                else:
                    item['status'] = 'UNRESOLVED_SUPPORT'
                self.cell_support[cell] = item
        self.every_group = {'global': slice(None), **self.layout.groups}
        self.floors = {k: max(100*rms((repeat[0][0]-self.even_shadow[0])[idx]), 1e-12)
                       for k, idx in self.every_group.items()}
        self.floors.update({k: max(100*rms(repeat[0][i]-self.even_shadow[i]), 1e-12)
                            for i, k in enumerate(('m_square', 'v_square'), 1)})
        self.repeat_function = dict(probability_rms=float((repeat[1]-self.even_probability).square().mean().sqrt()),
                                    logit_rms=float((repeat[2]-self.even_logits).square().mean().sqrt()))
        group = self.optimizer.param_groups[0]
        theta = self.layout.pack(tuple(p for _, p in self.named))
        self.h_even = self.base+group['weight_decay']*theta
        self.adam_beta2 = group['betas'][1]
        self.allocation('S2_SHADOW_ALLOCATED')

    def measure_shadow(self, grad):
        (u, m, v), pr, logits = self.shadow(grad)
        ue, me, ve = self.even_shadow
        du, dm, dv = u-ue, m-me, v-ve
        data = {}
        for name, idx in self.every_group.items():
            a, b, d = u[idx], ue[idx], du[idx]
            data.update({name+'/U_square': float(np.mean(a*a)), name+'/D_square': float(np.mean(d*d)),
                         name+'/U_cosine': cosine(a, b), name+'/D_cosine': cosine(d, b),
                         name+'/D_zero': float(not np.any(d)),
                         name+'/relative_l2_to_even': float(rms(d)/max(rms(b), self.floors[name])),
                         name+'/m_square': rms(dm[idx])**2, name+'/v_square': rms(dv[idx])**2,
                         name+'/v_excess_mean': float(dv[idx].mean())})
        data.update(m_square=data['global/m_square'], v_square=data['global/v_square'])
        for cell, (rows, t) in self.cell_indices.items():
            l, r, base = self.pairs[cell]
            sign = (logits[l, t]-logits[r, t]).sign()
            rate = ((sign*base < 0).double()+.5*((sign == 0) ^ (base == 0))).mean()
            data.update({cell+'/logit_square': float((logits[rows, t]-self.even_logits[rows, t]).square().mean()),
                         cell+'/probability_square': float((pr[rows, t]-self.even_probability[rows, t]).square().mean()),
                         cell+'/flip_rate': float(rate)})
        return du, data

    def ref_to(self, n, noise, ensemble, confirmation=None, project=None):
        while noise.n < n:
            self.guard()
            purpose = 'iid-reference' if confirmation is None else 'iid-confirmation'
            _, g, _, _ = self.paired_gradients(purpose, noise.n, level=confirmation)
            residual = self.layout.pack(g)-self.base
            if project is not None:
                project(residual)
            if confirmation is None:
                for name, idx in self.sample_idx.items():
                    self.reference_samples[name].append(residual[idx])
            noise.add(residual)
            ensemble.add(*self.measure_shadow(g))
            self.counts['iid_reference_draws'] = self.counts.get('iid_reference_draws', 0)+1
            if noise.n == 1:
                stage = 'S2_IID_REFERENCE_ALLOCATED' if confirmation is None else f'S2_{confirmation.upper()}_REFERENCE_ALLOCATED'
                self.allocation(stage)
            self.guard()

    def spend_control(self, n, level, variance, draw_noise=None, project=None, previous=None):
        dim = self.layout.dimension
        if previous is None:
            noise, ensemble = Moments(dim), Ensemble(dim)
            rounding, max_rounding = 0., 0.
        else:
            noise, ensemble, summary = previous
            rounding = summary['rms']**2*noise.n
            max_rounding = summary['max_absolute']
        std = np.sqrt(variance)
        for j in range(noise.n, n):
            self.guard()
            gen = generator(self.identity, 'candidate-control', level, j)
            proposed = std*gen.standard_normal(dim) if draw_noise is None else draw_noise(gen)
            deltas = self.layout.unpack(proposed)
            g = tuple(a+b if a is not None else None for a, b in zip(self.even, deltas, strict=True))
            actual = self.layout.pack(g)-self.base
            diff = actual-proposed
            rounding += np.mean(diff*diff)
            max_rounding = max(max_rounding, float(np.abs(diff).max()))
            if project is not None:
                project(actual)
            noise.add(actual)
            ensemble.add(*self.measure_shadow(g))
            self.counts['control_draws'] = self.counts.get('control_draws', 0)+1
            if j == 0:
                self.allocation(f'S2_{level.upper()}_ALLOCATED')
            self.guard()
        return noise, ensemble, dict(rms=float(np.sqrt(rounding/n)), max_absolute=max_rounding)

    def moment_excess(self, noise, ensemble, target=None):
        mean, ms = noise.first_second()
        zero_mean_var = noise.variance() if target is None else target
        return {
            name: dict(empirical=float(np.mean([row[name+'/v_excess_mean'] for row in ensemble.scalars])),
                       analytic_from_measured_inputs=float((1-self.adam_beta2)*
                           np.mean(ms[idx]+2*self.h_even[idx]*mean[idx])),
                       analytic_zero_mean_var=float((1-self.adam_beta2)*np.mean(zero_mean_var[idx])))
            for name, idx in self.every_group.items()
        }

    def baseline_resolution(self, ref):
        even_rms = rms(self.even_shadow[0])
        iid_rms = np.sqrt(np.mean([row['global/D_square'] for row in ref.scalars]))
        resolution = {}
        for cell in self.cell_indices:
            for key, floor in (('logit_square', 1e-5), ('probability_square', 2.5e-6)):
                lo, hi = (math.sqrt(max(0, v)) for v in t_interval(ref.blocks(cell+'/'+key), .95))
                resolution[cell+'/'+key] = dict(interval95=[lo, hi], floor=floor, resolved=lo > floor,
                                                 negligible=hi <= floor)
        return dict(even_update_rms=even_rms, iid2_contrast_rms=float(iid_rms),
                    rms_fraction_of_even=float(iid_rms/max(even_rms, self.floors['global'])),
                    meets_update_minimum=bool(iid_rms >= .001*even_rms),
                    update_negligible=bool(iid_rms <= self.floors['global']), function=resolution)

    def s2(self, n):
        self.s2_setup()
        look_records = []
        iid = Moments(self.layout.dimension)
        reference = Ensemble(self.layout.dimension)
        outcomes = {}
        for level in LEVELS:
            for k in (value for value in LOOKS if value >= n):
                tick = time.perf_counter()
                n = k
                if self.fit.n < k:
                    fitted = self.fit_to(k)
                    if fitted['status'] != 'S1_PASS':
                        return self.report_s2('S2_S1_EXTENSION_GATED', look_records, outcomes)
                self.ref_to(k, iid, reference)
                var = target_variance(self.fit.variance(), self.layout.groups, level)
                self.coordinate_samples = {name: [] for name in self.sample_idx} if level == 'coordinate' else None

                def sample(residual):
                    for name, idx in self.sample_idx.items():
                        self.coordinate_samples[name].append(residual[idx])

                noise, candidate, rounding = self.spend_control(k, level, var, project=sample if self.coordinate_samples is not None else None)
                input_gate = noise_gate(self.fit, iid, noise, self.layout.groups, level)
                output_gate = criterion(reference, candidate, self.layout.groups, self.floors, self.cell_indices,
                                        generator(self.identity, 'output-bootstrap', level, k))
                decision = output_gate['status'] if input_gate['passed'] else 'INPUT_UNRESOLVED'
                if decision == 'SUFFICIENT' and len(self.cell_indices) != 6:
                    decision = 'UNRESOLVED_SUPPORT'
                look_records.append(dict(level=level, K=k, status=decision, seconds=time.perf_counter()-tick,
                                         candidate_recomputed_from_keys=True, input_gate=input_gate, output_gate=output_gate,
                                         rounding=rounding, iid2=ensemble_summary(reference, self.layout.groups),
                                         candidate=ensemble_summary(candidate, self.layout.groups), baseline=self.baseline_resolution(reference),
                                         v_excess=dict(iid2=self.moment_excess(iid, reference),
                                                       candidate=self.moment_excess(noise, candidate, var))))
                del noise, candidate
                outcomes[level] = decision
                if decision == 'SUFFICIENT':
                    return self.report_s2('S2_SUFFICIENT', look_records, outcomes, level)
                if decision == 'REJECTED':
                    break
            if outcomes[level] != 'REJECTED':
                return self.report_s2('S2_UNRESOLVED', look_records, outcomes)
        from higher import higher

        del iid, reference
        return higher(self, n, look_records, outcomes)

    def report_s2(self, status, looks, outcomes, lowest=None, **fields):
        return dict(status=status, readout=self.readout, lowest_sufficient_tier=lowest, looks=looks,
                    outcomes=outcomes, cells=self.cell_support, identical_fp32_repeat_floors=self.floors,
                    identical_fp32_repeat_function=self.repeat_function, **fields)


def rms(vector):
    return float(np.sqrt(np.mean(vector*vector)))


def cosine(a, b):
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom else 0.


def audit(core, model, opt, x, y, rx, ry, identity, job, publish, guard, allocation, snapshot, meter, smoke, stop_exception):

    before = snapshot()
    mode_before = [m.training for m in model.modules()]
    existing_grad = [(p.grad, None if p.grad is None else p.grad._version) for p in model.parameters()]
    staged = {}
    a = None
    try:
        guard()
        a = Audit(core, model, opt, x, y, rx, ry, identity, job, guard, allocation, meter)
        allocation('S1_SOURCE_GRADIENT_ALLOCATED')
        guard()
        if a.zero:
            losses, g, _ = gradients(core, model, x, y, None, True, meter)
            require(losses == a.even_loss and all(a is None and b is None or
                    a is not None and b is not None and torch.equal(a, b) for a, b in zip(g, a.even, strict=True)),
                    'all-zero CLEAN repeat identity')
            staged['S1'] = a.report_s1('S1_DEGENERATE_ZERO')
            staged['S2'] = dict(status='S2_GATED_ZERO')
        elif smoke:
            _, g, _, _ = a.paired_gradients('fit', 0, tasks=True)
            a.s2_setup()
            _ = a.measure_shadow(g)
            allocation('S2_IID_REFERENCE_ALLOCATED')
            staged['S1'] = a.report_s1('SMOKE_CALLBACK_COMPLETE')
            staged['S2'] = dict(status='SMOKE_SHADOW_COMPLETE', readout=a.readout, cells=a.cell_support,
                                floors=a.floors, repeat_function=a.repeat_function)
        else:
            for n in LOOKS:
                s1 = a.fit_to(n)
                if s1['status'] != 'S1_UNRESOLVED':
                    break
            staged['S1'] = a.report_s1(s1['status'])
            if s1['status'] == 'S1_PASS':
                staged['S2'] = a.s2(n)
                staged['S1'] = a.report_s1(a.s1_looks[-1]['status'])
            else:
                staged['S2'] = dict(status='S2_GATED_S1', s1_status=s1['status'])
        guard()
    except BaseException as exc:
        if 'S1' not in staged:
            status = 'S1_INTERRUPTED' if isinstance(exc, stop_exception) else 'S1_TECHNICAL_FAILURE'
            staged['S1'] = dict(status=status, completed_fit_draws=a.fit.n if a is not None else 0)
        if 'S2' not in staged:
            status = 'S2_INTERRUPTED' if isinstance(exc, stop_exception) else 'S2_TECHNICAL_FAILURE'
            staged['S2'] = dict(status=status)
        raise
    finally:
        after = snapshot()
        require(after == before and mode_before == [m.training for m in model.modules()] and
                all(p.grad is g and (g is None or g._version == v)
                    for p, (g, v) in zip(model.parameters(), existing_grad, strict=True)), 'audit mutated live replay state')
        for stage, value in staged.items():
            publish(stage, {**value, 'live_hashes_before': before, 'live_hashes_after': after,
                            'replay_identity': identity['identity'], 'formal_key': job['key'],
                            'anchor_epoch': identity['epoch'], 'test_accessed': False})
