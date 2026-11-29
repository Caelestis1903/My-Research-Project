"""Whole-draw Monte Carlo reductions for the frozen S1 and S2 gates."""
import hashlib
import math

import numpy as np
from scipy import stats


BLOCKS = 16
LOOKS = (64, 128, 256)
RNG_VERSION = 'rv-gnsa-v1'
LEVELS = ('global', 'group', 'coordinate')


def rng_key(identity, purpose, level=None, draw=None, task=None, replica=None):
    fields = (RNG_VERSION, *identity, purpose, level, draw, task, replica)
    return '|'.join('~' if value is None else str(value) for value in fields)


def seed64(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little')


def generator(identity, purpose, level=None, draw=None, task=None, replica=None):
    return np.random.default_rng(seed64(rng_key(identity, purpose, level, draw, task, replica)))


class Moments:
    """Interleaved block summaries retain sufficient statistics for deletes."""

    def __init__(self, dimension):
        self.sums = np.zeros((BLOCKS, dimension), dtype=np.float64)
        self.squares = np.zeros_like(self.sums)
        self.counts = np.zeros(BLOCKS, dtype=np.int64)
        self.n = 0

    def add(self, value):
        block = self.n % BLOCKS
        self.sums[block] += value
        self.squares[block] += np.square(value)
        self.counts[block] += 1
        self.n += 1

    def first_second(self, omit=None):
        n = self.n
        s = self.sums.sum(axis=0)
        q = self.squares.sum(axis=0)
        if omit is not None:
            s -= self.sums[omit]
            q -= self.squares[omit]
            n -= self.counts[omit]
        return s/n, q/n

    def variance(self, omit=None):
        mean, second = self.first_second(omit)
        n = self.n if omit is None else self.n-self.counts[omit]
        return np.maximum(second-np.square(mean), 0)*n/(n-1)

    def block_means(self):
        return self.sums/self.counts[:, None]


def jackknife(point, deletes):
    deletes = np.asarray(deletes)
    se = float(np.sqrt((BLOCKS-1)/BLOCKS*np.square(deletes-deletes.mean()).sum()))
    radius = stats.t.ppf(.975, BLOCKS-1)*se
    return dict(point=float(point), se=se, ci95=[float(point-radius), float(point+radius)])


def relative_se(summary):
    if summary['point']:
        return summary['se']/abs(summary['point'])
    return 0. if summary['se'] == 0. else None


def within_se(summary, limit):
    r = relative_se(summary)
    return r is not None and r <= limit


def t_interval(block_means, coverage):
    center = block_means.mean()
    radius = stats.t.ppf((1+coverage)/2, BLOCKS-1)*block_means.std(ddof=1)/math.sqrt(BLOCKS)
    return [float(center-radius), float(center+radius)]


def s1_gate(moments, loss, g_norm, groups, gen):
    mean, second = moments.first_second()
    var = moments.variance()
    energy = second.sum()
    rms = jackknife(np.sqrt(second.mean()), [np.sqrt(moments.first_second(i)[1].mean()) for i in range(BLOCKS)])
    group_info = {}
    group_deletes = {name: [] for name in groups}
    for i in range(BLOCKS):
        deleted_var = moments.variance(i)
        for name, idx in groups.items():
            group_deletes[name].append(deleted_var[idx].mean())
    for name, idx in groups.items():
        group_info[name] = dict(
            fraction_residual_energy=float(second[idx].sum()/energy) if energy else 0.,
            rms=float(np.sqrt(second[idx].mean())), mean_l2=float(np.linalg.norm(mean[idx])),
            exact_zero_variance_fraction=float(np.count_nonzero(var[idx] == 0)/len(idx)),
            centered_variance=jackknife(var[idx].mean(), group_deletes[name]))
    means = moments.block_means()
    means -= mean
    gram = means@means.T
    z = gen.standard_normal((32768, BLOCKS))
    radii = np.sqrt(np.maximum(((z@gram)*z).sum(axis=1), 0)/(BLOCKS*(BLOCKS-1)))
    denom = max(g_norm, 1e-12)
    center = float(np.linalg.norm(mean)/denom)
    radius = float(np.quantile(radii, .999)/denom)
    loss_blocks = loss.block_means()[:, 0]
    loss_ci = t_interval(loss_blocks, .999)
    precise = within_se(rms, .05) and all(
        within_se(g['centered_variance'], .10) for g in group_info.values() if g['fraction_residual_energy'] >= .01)
    contains_zero = center <= radius and loss_ci[0] <= 0 <= loss_ci[1]
    bounded = center+radius <= .01 and loss_ci[0] >= -1e-4 and loss_ci[1] <= 1e-4
    material = center-radius > .01 or loss_ci[0] > 1e-4 or loss_ci[1] < -1e-4
    if material:
        status = 'S1_MEAN_MISMATCH'
    elif precise and contains_zero and bounded:
        status = 'S1_PASS'
    else:
        status = 'S1_UNRESOLVED'
    return dict(K=moments.n, status=status, relative_mean_gradient_l2=center, relative_mean_gradient_radius999=radius,
                relative_mean_gradient_radius95=float(np.quantile(radii, .95)/denom),
                relative_mean_loss_gap=float(loss_blocks.mean()), relative_loss_interval999=loss_ci,
                relative_loss_interval95=t_interval(loss_blocks, .95), precision_gate=precise,
                zero_compatible=contains_zero, within_material_tolerances=bounded,
                zero_excluding_within_tolerance=bounded and not contains_zero, global_residual_rms=rms,
                global_exact_zero_variance_fraction=float(np.count_nonzero(var == 0)/len(var)), groups=group_info)


def target_variance(variance, groups, level):
    if level == 'global':
        return np.full_like(variance, variance.mean())
    if level == 'group':
        target = np.empty_like(variance)
        for idx in groups.values():
            target[idx] = variance[idx].mean()
        return target
    return variance


def relative_error(value, reference):
    if reference > 0:
        return abs(value-reference)/reference
    return 0. if value == 0 else None


def variance_errors(value, reference, groups):
    l1 = float(np.abs(value-reference).sum())
    total = reference.sum()
    errors = {'global_rms': relative_error(np.sqrt(value.mean()), np.sqrt(reference.mean())),
              'coordinate_l1': l1/total if total else (0. if l1 == 0. else None)}
    errors.update({f'group/{name}': relative_error(value[idx].mean(), reference[idx].mean())
                   for name, idx in groups.items()})
    return errors


def noise_gate(fit, reference, candidate, groups, level):
    fit_var, ref_var, cand_var = (stream.variance() for stream in (fit, reference, candidate))
    target = target_variance(fit_var, groups, level)
    refs = [ref_var.mean(), *[ref_var[idx].mean() for idx in groups.values()]]
    streams = [[], []]
    precision_deletes = np.zeros((3, BLOCKS, 1+len(groups)))
    for i in range(BLOCKS):
        fv, rv, cv = (s.variance(i) for s in (fit, reference, candidate))
        tv = target_variance(fv, groups, level)
        streams[0].append(variance_errors(tv, rv, groups))
        streams[1].append(variance_errors(cv, target, groups))
        for j, a in enumerate((tv, rv, cv)):
            precision_deletes[j, i] = [np.sqrt(a.mean()), *[a[idx].mean() for idx in groups.values()]]
    point_errors = (variance_errors(target, ref_var, groups), variance_errors(cand_var, target, groups))
    energy = ref_var.sum()
    keys = [name for name, idx in groups.items() if energy and ref_var[idx].sum()/energy >= .01]
    tolerances = {'global_rms': .10}
    if level != 'global':
        tolerances.update({f'group/{name}': .15 for name in keys})
    if level not in ('global', 'group'):
        tolerances['coordinate_l1'] = .20
    comparisons = {}
    passed = True
    for name, point, deletes in zip(('analytic_vs_iid2', 'generated_vs_analytic'), point_errors, streams):
        block = {}
        for k, v in point.items():
            values = [d[k] for d in deletes]
            estimate = None if v is None or any(d is None for d in values) else jackknife(v, values)
            block[k] = estimate
            if k in tolerances:
                passed &= estimate is not None and v <= tolerances[k] and (k != 'coordinate_l1' or estimate['se'] <= .025)
        comparisons[name] = block
    precision = {}
    for j, (name, a) in enumerate(zip(('analytic', 'iid2', 'generated'), (target, ref_var, cand_var))):
        point = [np.sqrt(a.mean()), *[a[idx].mean() for idx in groups.values()]]
        labels = ['global_rms', *groups]
        summaries = {k: jackknife(v, precision_deletes[j, :, i]) for i, (k, v) in enumerate(zip(labels, point))}
        passed &= within_se(summaries['global_rms'], .05)
        if level != 'global':
            passed &= all(within_se(summaries[k], .10) for k in keys)
        precision[name] = summaries
    zeros = target == 0
    zero_violation = int(np.count_nonzero(candidate.sums[:, zeros]) + np.count_nonzero(candidate.squares[:, zeros]))
    passed &= zero_violation == 0
    return dict(passed=bool(passed), comparisons=comparisons, precision=precision, key_groups=keys,
                tolerances=tolerances, analytic_zero_coordinates=int(zeros.sum()),
                analytic_variance_vector_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                analytic_variance_coordinate_quantiles=np.quantile(target, [0, .25, .50, .75, 1]).tolist(),
                generated_nonzero_block_entries_on_model_zeros=zero_violation,
                reference_group_variances=[float(a) for a in refs])


class Ensemble:
    """Store block vectors and per-draw scalars for paired units of resampling."""

    def __init__(self, dimension):
        self.sums = np.zeros((BLOCKS, dimension), dtype=np.float64)
        self.segments = np.zeros((4, dimension), dtype=np.float64)
        self.scalars = []

    @property
    def n(self):
        return len(self.scalars)

    def add(self, contrast, scalar):
        n = self.n
        self.sums[n % BLOCKS] += contrast
        segment = int(n >= 32)+int(n >= 64)+int(n >= 128)
        self.segments[segment] += contrast
        self.scalars.append(scalar)

    def blocks(self, key):
        return np.array([row[key] for row in self.scalars], dtype=np.float64).reshape(-1, BLOCKS).mean(axis=0)

    def half_means(self):
        split = {64: 1, 128: 2, 256: 3}[self.n]
        return self.segments[:split].sum(axis=0)/(self.n//2), self.segments[split:].sum(axis=0)/(self.n//2)


def criterion(reference, candidate, groups, floors, cells, gen):
    """Build point, split and simultaneous bootstrap bounds on tolerance ratios."""
    n = reference.n
    assert n == candidate.n and n in LOOKS
    bc = n//BLOCKS
    weights = gen.multinomial(BLOCKS, [1/BLOCKS]*BLOCKS, size=(2, 4096))/BLOCKS
    refs, controls = (np.vstack((np.full(BLOCKS, 1/BLOCKS), w)) for w in weights)
    joint = np.concatenate((-refs, controls), axis=1)
    results, distribution, split = {}, {}, {}
    informative = {}
    ref_left, ref_right = reference.half_means()

    def register(name, point, boot, split_point, reference_value=None, candidate_value=None, denominator_floor=None):
        results[name] = dict(T=float(point), reference=reference_value, candidate=candidate_value,
                             denominator_floor=denominator_floor, deviation=None)
        distribution[name] = boot
        split[name] = float(split_point)

    def values(ensemble, key, w, rms):
        data = np.asarray([r[key] for r in ensemble.scalars])
        a = w@ensemble.blocks(key)
        halves = np.array((data[:n//2].mean(), data[n//2:].mean()))
        return (np.sqrt(a), np.sqrt(halves)) if rms else (a, halves)

    def scalar(key, relative, floor=0., rms=False, numerical_floor=False):
        rv, halves = values(reference, key, refs, rms)
        cv, _ = values(candidate, key, controls, rms)
        tolerance = relative*np.maximum(rv, floor) if numerical_floor else np.maximum(relative*rv, floor)
        split_tolerance = tolerance[0]
        ratios = np.abs(rv-cv)/tolerance
        register(key, ratios[0], ratios[1:], abs(halves[0]-halves[1])/split_tolerance,
                 float(rv[0]), float(cv[0]), floor if numerical_floor else None)
        results[key].update(deviation=float(abs(rv[0]-cv[0])), tolerance=float(tolerance[0]))

    def vector(key, idx, tolerance, floor):
        r, c = reference.sums[:, idx]/bc, candidate.sums[:, idx]/bc
        block = np.concatenate((r, c), axis=0)
        gram = block@block.T/len(idx)
        distance = np.sqrt(np.maximum(((joint@gram)*joint).sum(axis=1), 0))
        rms, _ = values(reference, key+'/D_square', refs, True)
        ratios = distance/(tolerance*np.maximum(rms, floor))
        sd = np.linalg.norm(ref_left[idx]-ref_right[idx])/math.sqrt(len(idx))
        name = key+'/D_mean_distance'
        register(name, ratios[0], ratios[1:], sd/(tolerance*max(rms[0], floor)), float(rms[0]), None, floor)
        results[name].update(deviation=float(distance[0]), tolerance=float(tolerance*max(rms[0], floor)))

    total = np.mean([row['global/D_square'] for row in reference.scalars])
    for name, idx in [('global', None), *groups.items()]:
        energy = 1. if name == 'global' else (
            np.mean([row[name+'/D_square'] for row in reference.scalars])*len(idx)/(total*reference.sums.shape[1])
            if total else 0.)
        informative[name] = float(energy)
        if name == 'global' or energy >= .01:
            index = np.arange(reference.sums.shape[1]) if name == 'global' else idx
            scalar(name+'/D_square', .10 if name == 'global' else .15, floors[name], rms=True, numerical_floor=True)
            vector(name, index, .20 if name == 'global' else .25, floors[name])
    scalar('global/D_cosine', 0., .05)
    scalar('m_square', .15, floors['m_square'], rms=True, numerical_floor=True)
    scalar('v_square', .15, floors['v_square'], rms=True, numerical_floor=True)
    for cell in cells:
        for suffix, floor in (('logit_square', 1e-5), ('probability_square', 2.5e-6), ('flip_rate', .002)):
            scalar(cell+'/'+suffix, .20, floor, rms=suffix.endswith('_square'))
    points = np.array([v['T'] for v in results.values()])
    boot = np.stack(list(distribution.values()), axis=1)
    delta = boot-points
    upper = max(float(np.quantile(delta.max(axis=1), 1-.05/3)), 0.)
    lower = max(float(np.quantile((-delta).max(axis=1), 1-.05/3)), 0.)
    for i, (name, v) in enumerate(results.items()):
        v.update(upper=v['T']+upper, lower=max(v['T']-lower, 0.),
                 interval95=np.quantile(boot[:, i], [.025, .975]).tolist(), reference_halves_T=split[name],
                 floor_used=(v['denominator_floor'] is not None and v['reference'] < v['denominator_floor']))
    split_pass = all(v <= 1 for v in split.values())
    sufficient = split_pass and max(points)+upper <= 1
    rejected = split_pass and any(p-lower > 1 for p in points)
    status = 'SUFFICIENT' if sufficient else 'REJECTED' if rejected else 'UNRESOLVED'
    return dict(status=status, K=n, metrics=results, informative_groups=informative, split_pass=split_pass,
                one_sided_quantile=1-.05/3, resamples=4096)


def summarize_ensemble(ensemble):
    data = {key: np.array([row[key] for row in ensemble.scalars], dtype=float) for key in ensemble.scalars[0]}
    return {key.replace('_square', '_rms'): float(np.sqrt(values.mean()) if key.endswith('_square') else values.mean())
            for key, values in data.items()}


def ensemble_summary(ensemble, groups):
    result = summarize_ensemble(ensemble)
    mean = ensemble.sums.sum(axis=0)/ensemble.n
    for name, idx in [('global', slice(None)), *groups.items()]:
        bias_square = np.mean(np.square(mean[idx]))
        second = result[name+'/D_rms']**2
        result[name+'/D_mean_rms'] = float(np.sqrt(bias_square))
        result[name+'/D_centered_rms'] = float(np.sqrt(max(second-bias_square, 0.)))
    return result
