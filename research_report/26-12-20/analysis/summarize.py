"""Descriptive post-run summaries of the verified scalar tables."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
T = HERE.parent / 'tables'
KEY = ['profile', 'arm_variant', 'seed']
TIME = ['epoch', 'absolute_stage', 'selected_stage', 'relative_epoch']
MANIFEST = json.loads((T / 'TABLE_MANIFEST.json').read_text())
FILES = {x['filename']: x for x in MANIFEST['tables']}
CELLS = [f'd{d}t{t}' for d in range(3) for t in range(2)]


def fetch(name, cols):
    pieces = []
    for filename, spec in FILES.items():
        if filename.split('.')[0] != name:
            continue
        path = T / filename
        assert sha256(path.read_bytes()).hexdigest() == spec['sha256']
        x = pd.read_csv(path, usecols=cols, float_precision='round_trip', low_memory=False)
        assert len(x) == spec['rows']
        pieces.append(x)
    return pd.concat(pieces, ignore_index=True)


def save(df, name):
    df.to_csv(HERE / f'{name}.csv.gz', index=False, compression={'method':'gzip', 'mtime':0})


def stages(x, dimensions, metrics, name):
    # Give each domain (or domain/task cell) the same weight at an epoch.
    by = KEY + dimensions
    cols = by + TIME
    y = x.groupby(cols, as_index=False, observed=True)[metrics].mean()
    frames = []
    for window, part in list(y.groupby('absolute_stage')) + list(y.groupby('selected_stage')) + [
            ('active_E4_50', y[y.epoch.ge(4)]), ('E50', y[y.epoch.eq(50)]),
            ('at_minus_1', y[y.relative_epoch.eq(-1)]), ('at_plus_1', y[y.relative_epoch.eq(1)])]:
        if len(part) == 0:
            continue
        grouped = part.groupby(by, observed=True)
        z = grouped[metrics].mean()
        z.insert(0, 'epoch_count', grouped.size())
        z.insert(0, 'window', window)
        frames.append(z.reset_index())
    # One mean per available seed. Missing relative epochs are absent.
    out = pd.concat(frames, ignore_index=True)
    assert not out.duplicated(by + ['window']).any()
    save(out, name + '_by_seed')
    group = out.groupby([k for k in by if k != 'seed'] + ['window'], observed=True)
    a = group[metrics].mean()
    a.insert(0, 'seeds_available', group.size())
    a.insert(1, 'seed_epochs', group.epoch_count.sum())
    save(a.reset_index(), name + '_mean')


def selected_stages():
    metrics = ['macro_auc','macro_logloss','sample_weighted_cell_auc','pooled_task_mean_auc',
               'sample_weighted_cell_logloss','pooled_logloss','train_supervised_loss',
               'train_consistency_loss','train_total_loss'] + [
        c + '_' + m for c in CELLS for m in ['auc', 'logloss']]
    v = fetch('epoch_stage', KEY + TIME + metrics + ['readout','fast_selected_epoch'])
    v = v[(v.readout == 'ema_fast') & v.arm_variant.str.endswith('_BASE')].copy()
    assert (v.epoch - v.fast_selected_epoch == v.relative_epoch).all() and len(v) == 5750
    stages(v, [], metrics, 'validation')
    # Within each pair, both candidates are evaluated at the same epoch
    # on either the full clock, the reference clock or the candidate clock.
    pairs = fetch('paired_summary', ['profile','arm_variant','reference_arm_variant','comparison_kind'])
    pairs = pairs[pairs.comparison_kind == 'fixed_BASE'].drop_duplicates()
    out = []
    for row in pairs.itertuples():
        a = v[v.profile.eq(row.profile)].set_index(['seed','epoch']).sort_index()
        cand = a[a.arm_variant.eq(row.arm_variant)]
        ref = a[a.arm_variant.eq(row.reference_arm_variant)]
        assert len(cand) == 250 and cand.index.equals(ref.index)
        delta = (cand[metrics] - ref[metrics]).reset_index()
        for clock, anchor in [('candidate', cand), ('reference', ref)]:
            part = delta.assign(**{k:anchor[k].to_numpy() for k in TIME[1:]})
            for window, g in list(part.groupby('selected_stage')) + [
                    ('at_minus_1',part[part.relative_epoch.eq(-1)]),
                    ('at_plus_1',part[part.relative_epoch.eq(1)])] + (
                    list(part.groupby('absolute_stage')) + [('E50',part[part.epoch.eq(50)])]
                    if clock == 'candidate' else []):
                if g.empty:
                    continue
                grouped = g.groupby('seed')
                agg = grouped[metrics].mean()
                agg['epoch_count'] = grouped.size()
                common = window == 'E50' or window in part.absolute_stage.values
                out.append(agg.reset_index().assign(profile=row.profile, arm_variant=row.arm_variant,
                    reference_arm_variant=row.reference_arm_variant,
                    clock='common' if common else clock, window=window))
    save(pd.concat(out, ignore_index=True), 'validation_same_epoch_delta')


def diagnostic_stages():
    dose_metrics = ['relative_radius_mean','radius_mean','clamped_frac','zero_frac','raw_grad_norm_mean',
                    'mean_abs_adv_difference']
    dose = fetch('train_dose', KEY + TIME + ['d'] + dose_metrics)
    stages(dose[dose.d.eq('all')], [], dose_metrics, 'dose')
    for source, dimensions in [
        ('direction_components',['scope']), ('task_direction',['component']),
        ('direction_pairwise',['dose_kind','direction','reference_direction']),
        ('direction_quality',['dose_kind','direction'])]:
        names = next(v['columns'] for k,v in FILES.items() if k.startswith(source+'.'))
        metrics = [c for c in names if c.startswith('metrics_') and c.endswith('_mean')]
        metrics += ['common_support_n','n']
        if 'residual_relative_l2' in names:
            metrics += ['residual_relative_l2']
        raw = fetch(source, KEY + TIME + dimensions + ['d','t'] + metrics)
        x = raw.rename(columns={c:c.removeprefix('metrics_').removesuffix('_mean') for c in metrics})
        clean = [c.removeprefix('metrics_').removesuffix('_mean') for c in metrics]
        stages(x, dimensions, clean, source)
        # Each t is a real task. For joint components shared between tasks,
        # both identical entries get the same weight in the across-cell mean.
        x = x[x.epoch.ge(4)]
        specific = x.groupby(KEY + dimensions + ['d','t'], as_index=False)[clean].mean()
        save(specific, source + '_cell_active')


if __name__ == '__main__':
    selected_stages()
    diagnostic_stages()

