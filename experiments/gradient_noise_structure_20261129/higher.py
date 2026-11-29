"""Conditional direction and marginal-shape tests after diagonal rejection."""
import math

import numpy as np
from scipy.stats import t

from rv_stats import (BLOCKS, LOOKS, Ensemble, Moments, criterion, ensemble_summary, generator, jackknife,
                      noise_gate)


FIT_CACHE_BYTES = 64*1024**2


def implicated(metrics, groups):
    failed = [name for name, result in metrics.items() if result['lower'] > 1]
    if any(name.startswith('global/') or name in ('m_square', 'v_square') for name in failed):
        return list(groups), failed
    return [name for name in groups if any(m.startswith(name+'/') for m in failed)], failed


def fit_residuals(a, n):
    for draw in range(n):
        a.guard()
        _, g, _, _ = a.paired_gradients('fit', draw)
        residue = a.layout.pack(g)-a.base
        a.counts['higher_recomputed_fit_draws'] = a.counts.get('higher_recomputed_fit_draws', 0)+1
        yield residue


def independent_residuals(a, n):
    for draw in range(n):
        a.guard()
        _, g, _, _ = a.paired_gradients('iid-reference', draw)
        a.counts['higher_recomputed_reference_draws'] = a.counts.get('higher_recomputed_reference_draws', 0)+1
        yield a.layout.pack(g)-a.base


def sketch_directions(a, n, idx, v):
    weights = generator(a.identity, 'l4-fit-sketch').standard_normal((n, min(8, len(idx))))
    weights -= weights.mean(axis=0)
    sketch = np.zeros((weights.shape[1], len(idx)))
    for i, vector in enumerate(fit_residuals(a, n)):
        sketch += weights[i, :, None]*vector[idx]
    eigenvalues, eigenvectors = np.linalg.eigh(sketch@sketch.T)
    selected = np.flatnonzero(eigenvalues > max(eigenvalues[-1], 0.)*1e-12)[::-1]
    if not len(selected):
        return None
    directions = (eigenvectors[:, selected].T@sketch)/np.sqrt(eigenvalues[selected])[:, None]
    predicted = np.square(directions)@v[idx]
    viable = predicted > 0.
    return directions[viable], predicted[viable]


def bound_absolute(point, deletes, comparisons):
    summary = jackknife(point, deletes)
    radius = t.ppf(1-.05/(2*comparisons), BLOCKS-1)*summary['se']
    summary['simultaneous95_absolute_lower'] = float(max(abs(point)-radius, 0.))
    return summary


def l4_setup(a, n, idx, variance):
    projection = sketch_directions(a, n, idx, variance)
    if projection is None or not len(projection[0]):
        return dict(status='UNTESTABLE_NO_DIRECTION'), None
    directions, diagonal = projection
    fit = Moments(len(directions))
    holdout = Moments(len(directions))
    for residual in fit_residuals(a, n):
        fit.add(directions@residual[idx])
    for residual in independent_residuals(a, n):
        holdout.add(directions@residual[idx])
    point = holdout.variance()/diagonal-1
    deletes = [holdout.variance(i)/diagonal-1 for i in range(BLOCKS)]
    tests = [bound_absolute(p, np.asarray(deletes)[:, i], len(point)) for i, p in enumerate(point)]
    active = [i for i, x in enumerate(tests) if x['simultaneous95_absolute_lower'] > .20]
    result = dict(status='TRIGGER_ABSENT', projection_tests=tests, qualifying_directions=active,
                  diag_prediction=diagonal.tolist(), predeclared_rank_cap=8)
    if not active:
        return result, None
    factor = directions.T*np.sqrt(fit.variance())
    factor[variance[idx] == 0, :] = 0.
    row_var = np.square(factor).sum(axis=1)
    positive = row_var > 0.
    if not positive.any():
        result['status'] = 'UNTESTABLE_ZERO_FACTOR'
        return result, None
    scale = min(1., float(np.sqrt(np.min(variance[idx][positive]/row_var[positive]))))
    factor *= scale
    remainder = variance.copy()
    remainder[idx] = np.maximum(variance[idx]-np.square(factor).sum(axis=1), 0.)
    std = np.sqrt(remainder)

    def draw(gen):
        r = std*gen.standard_normal(len(std))
        r[idx] += factor@gen.standard_normal(factor.shape[1])
        return r

    result.update(status='TRIGGER_PASSED', rank=factor.shape[1], scale=scale,
                  marginal_variance_max_abs_error=float(np.abs(remainder[idx]+np.square(factor).sum(axis=1)-variance[idx]).max()))
    return result, (draw, directions, diagonal, active)


def tails(array, standard_deviation, omit=None):
    if omit is not None:
        array = array[np.arange(len(array)) % BLOCKS != omit]
    z = (array-array.mean(axis=0))/standard_deviation
    return np.array([(np.abs(z) > 2).mean(), (z > 2).mean(), (z < -2).mean()])


def l5_setup(a, n, groups, variance):
    points = []
    for group in groups:
        std = np.sqrt(variance[a.sample_idx[group]])
        positive = std > 0.
        if not positive.any():
            continue
        ref = np.asarray(a.reference_samples[group])[:, positive]
        control = np.asarray(a.coordinate_samples[group])[:, positive]
        std = std[positive]
        delta = tails(ref, std)-tails(control, std)
        deletes = np.array([tails(ref, std, j)-tails(control, std, j) for j in range(BLOCKS)])
        points.extend((group, name, v, deletes[:, j], int(positive.sum()))
                      for j, (name, v) in enumerate(zip(('absolute', 'positive', 'negative'), delta)))
    tests = []
    for group, name, point, deletes, coverage in points:
        item = bound_absolute(point, deletes, len(points))
        tests.append(dict(group=group, tail=name, sampled_nonzero_coordinates=coverage, **item))
    targeted = sorted({x['group'] for x in tests if x['simultaneous95_absolute_lower'] > .02})
    result = dict(status='TRIGGER_ABSENT', tails=tests, targeted_groups=targeted)
    if not targeted:
        return result, None
    idx = np.concatenate([a.layout.groups[g] for g in targeted])
    bytes_needed = n*len(idx)*8
    result.update(target_coordinates=len(idx), required_fit_bytes=bytes_needed, fit_cache_limit_bytes=FIT_CACHE_BYTES)
    if bytes_needed > FIT_CACHE_BYTES:
        result.update(status='UNRESOLVED_FIT_CAPACITY', resampler_covered_coordinates=0)
        return result, None
    samples = np.empty((n, len(idx)), dtype=np.float64)
    for j, residual in enumerate(fit_residuals(a, n)):
        samples[j] = residual[idx]
    samples -= samples.mean(axis=0)
    # The discrete draw uses population variance while the fit target uses sample variance.
    samples *= math.sqrt(n/(n-1))
    slots = np.arange(len(idx))
    std = np.sqrt(variance)

    def draw(gen):
        noise = std*gen.standard_normal(len(std))
        noise[idx] = samples[gen.integers(n, size=len(idx)), slots]
        return noise

    result.update(status='TRIGGER_PASSED', resampler_covered_coordinates=len(idx), fit_cache_bytes=samples.nbytes)
    return result, draw


def confirm(a, n, level, variance, draw, projection=None):
    iid, reference = Moments(a.layout.dimension), Ensemble(a.layout.dimension)
    ref_project = control_project = None
    if projection is not None:
        directions, diag, active, idx = projection
        ref_p, control_p = (Moments(len(diag)) for _ in range(2))

        def ref_project(e):
            ref_p.add(directions@e[idx])

        def control_project(e):
            control_p.add(directions@e[idx])

    looks = []
    previous = None
    for k in (look for look in LOOKS if look >= n):
        a.ref_to(k, iid, reference, confirmation=level, project=ref_project)
        previous = a.spend_control(k, level, variance, draw, control_project, previous)
        noise, control, rounding = previous
        inputs = noise_gate(a.fit, iid, noise, a.layout.groups, level)
        outputs = criterion(reference, control, a.layout.groups, a.floors, a.cell_indices,
                            generator(a.identity, 'output-bootstrap', level, k))
        status = outputs['status'] if inputs['passed'] else 'INPUT_UNRESOLVED'
        if status == 'SUFFICIENT' and len(a.cell_indices) != 6:
            status = 'UNRESOLVED_SUPPORT'
        result = dict(status=status, K=k, fit_K=a.fit.n, input_gate=inputs, output_gate=outputs,
                      readout=a.readout, rounding=rounding, baseline=a.baseline_resolution(reference),
                      iid2=ensemble_summary(reference, a.layout.groups), candidate=ensemble_summary(control, a.layout.groups),
                      v_excess=dict(iid2=a.moment_excess(iid, reference), candidate=a.moment_excess(noise, control, variance)))
        if projection is not None:
            def improvement(rv, cv):
                return (np.abs(diag-rv)-np.abs(cv-rv))/diag

            point = improvement(ref_p.variance(), control_p.variance())
            deletes = np.array([improvement(ref_p.variance(i), control_p.variance(i)) for i in range(BLOCKS)])
            stats = []
            for i in active:
                estimate = jackknife(point[i], deletes[:, i])
                lower = point[i]-t.ppf(1-.05/(3*len(active)), BLOCKS-1)*estimate['se']
                stats.append(dict(direction=i, lower_sequential=float(lower), **estimate))
            result.update(projected_variance_improvement=stats, projected_iid2=ref_p.variance().tolist(),
                          projected_candidate=control_p.variance().tolist())
            if status == 'SUFFICIENT' and not any(s['lower_sequential'] > 0 for s in stats):
                result['status'] = 'PROJECTED_VARIANCE_NOT_RESOLVED'
        looks.append(result)
        a.guard()
        if result['status'] in ('SUFFICIENT', 'REJECTED'):
            break
    return dict(status=looks[-1]['status'], looks=looks, frozen_fit_K=a.fit.n)


def higher(a, n, looks, outcomes):
    groups, failed = implicated(looks[-1]['output_gate']['metrics'], a.layout.groups)
    results = dict(implicated_groups=groups, failing_metrics=failed)
    if not groups:
        return a.report_s2('S2_DIAGONAL_REJECTED', looks, outcomes,
                           higher={**results, 'status': 'TARGET_REQUIRES_REGISTERED_GROUP_MAPPING'})
    idx = np.concatenate([a.layout.groups[g] for g in groups])
    variance = a.fit.variance()
    l4, payload = l4_setup(a, n, idx, variance)
    results['L4'] = l4
    if payload is not None:
        draw, directions, diagonal, active = payload
        l4['confirmation'] = confirm(a, n, 'joint_directions', variance, draw, (directions, diagonal, active, idx))
        if l4['confirmation']['status'] == 'SUFFICIENT':
            return a.report_s2('S2_SUFFICIENT', looks, outcomes, 'joint_directions', higher=results)
    l5, draw = l5_setup(a, n, groups, variance)
    results['L5'] = l5
    if draw is not None:
        l5['confirmation'] = confirm(a, n, 'marginal_shape', variance, draw)
        if l5['confirmation']['status'] == 'SUFFICIENT':
            return a.report_s2('S2_SUFFICIENT', looks, outcomes, 'marginal_shape', higher=results)
    return a.report_s2('S2_DIAGONAL_REJECTED', looks, outcomes, higher=results)
