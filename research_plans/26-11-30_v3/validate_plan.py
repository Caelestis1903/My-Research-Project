#!/usr/bin/env python3
"""Validate this planning bundle. No model/data imports, training or Test access."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-source-snapshot', action='store_true',
                        help='Also compare the explicitly allowlisted project source hashes.')
    args = parser.parse_args()
    plan = Path(__file__).resolve().parent
    root = plan.parents[1]
    errors: list[str] = []
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            errors.append(message)

    def read_json(name: str) -> dict:
        return json.loads((plan / name).read_text(encoding='utf-8'))

    p = read_json('protocol.json')
    m = read_json('experiment_matrix.json')
    t = read_json('task_checklist.json')
    s = read_json('source_manifest.json')
    seeds = list(range(2022, 2027))
    datasets = ['movielens', 'kuairand']
    for name, obj in [('protocol', p), ('matrix', m), ('checklist', t), ('sources', s)]:
        require(obj['schema_version'] == 'cct-plan-v1', f'{name}: schema mismatch')
        require(obj['study_id'] == 'cct_20261130_v3', f'{name}: study mismatch')
    require(p['seeds']['formal'] == seeds, 'Formal seeds must be 2022..2026.')
    require(p['seeds']['development'] == [2022, 2023], 'Development seeds differ.')
    require(p['evaluation']['selection_epochs'] == list(range(1, 51)),
            'Every epoch 1..50 must be eligible, not only endpoints.')
    require(p['evaluation']['tie'] == 'exact_equal_earliest', 'Selection tie rule differs.')
    require(p['evaluation']['logloss_checkpoint'] == 'same_as_auc', 'LL selection differs.')
    require(p['evaluation']['probability_epsilon_clip'] is False, 'Unexpected LL clipping.')
    require(p['evaluation']['test']['train_or_hpo_access'] is False, 'Test exposed to HPO.')
    require('explicit_user_authorization' in p['evaluation']['test']['requires'],
            'Missing explicit final Test authorization gate.')
    require(p['storage']['model_checkpoint_disk'] is False, 'Disk model state enabled.')
    require(p['storage']['track'] is False, 'Named shared-memory lifetime differs.')
    require(p['storage']['writer_exit_implies_loss'] is False, 'Wrong RAM lifetime assumption.')
    hg = p['baseline_profiles']['B01']['fallback']
    require(all(hg[k] for k in ['enable_embedding_gate', 'enable_biasing_gate', 'enable_fusion_gate']),
            'HyperGate reconstruction must preserve all three native gates.')
    require(hg['internal_domain_ids'] == [1, 2, 3] and hg['padding_id'] == 0,
            'HyperGate d0 must not become the padding row.')
    require(hg['requires_baseline_16config_hpo'], 'Unspecified HyperGate fallback bypasses HPO.')
    ai = p['baseline_profiles']['B02']['fallback']
    require(ai['rewind_timing'] == 'before_search_epoch10_after9_completed',
            'AutoIFS default rewind timing differs from pinned source.')
    require(not ai['automatic_test'] and not ai['early_stop'] and not ai['disk_pth'],
            'Upstream AutoIFS execution shortcuts must not bypass this study protocol.')
    for d in datasets:
        ds = p['datasets'][d]
        require(sum(ds['train_domain_counts']) == ds['train_rows'], f'{d}: population sum.')
        steps = math.ceil(ds['train_rows'] / p['training']['batch_size'])
        require(steps == ds['steps_per_epoch'], f'{d}: wrong steps per epoch.')
        require(steps * 50 == ds['formal_updates'], f'{d}: wrong total updates.')

    expected_core = ({f'C{i:02}' for i in range(8)} | {'B01', 'B02'}
                     | {f'M{i:02}' for i in range(11)}
                     | {'H01', 'H02', 'H03', 'H10', 'H11', 'H12', 'H13'}
                     | {f'P{i:02}' for i in range(1, 6)} | {'G00', 'G01'}
                     | {f'S{i:02}' for i in range(1, 8)})
    core = m['core']
    conditional = m['conditional']
    by_id = {a['id']: a for a in core + conditional}
    aliases = {a['id'] for a in m['aliases']}
    known_ids = set(by_id) | aliases
    require(len(by_id) == len(core) + len(conditional), 'Duplicate method IDs.')
    require({a['id'] for a in core} == expected_core, 'Core membership differs from 04.')
    roles = {'matched', 'published', 'sensitivity', 'conditional', 'refinement', 'cross_backbone'}
    for a in core + conditional:
        require(a['seeds'] == seeds, f"{a['id']}: missing formal seeds.")
        require(a['datasets'] == datasets, f"{a['id']}: wrong dataset eligibility.")
        require(a['epochs'] == 50, f"{a['id']}: final training must be 50 epochs.")
        require(a['role'] in roles, f"{a['id']}: unknown role.")
        require(a['config_selector'] in p['selectors'], f"{a['id']}: unknown selector.")
        for ref in a['matched_references']:
            require(ref in known_ids, f"{a['id']}: dangling comparison {ref}.")
    for a in conditional:
        require(a['trigger_gate'] in m['gates'], f"{a['id']}: missing conditional gate.")
    require(by_id['C05']['settings']['sign'] == 1, 'Original CCT sign was changed.')
    require(by_id['C05']['settings']['scope'] == 'all', 'Original CCT scope was changed.')
    require(by_id['C02']['settings']['lambda_cct'] == 0, 'PAIR comparator includes CCT.')
    require(by_id['C06']['settings']['alpha_pair'] == 0, 'No-PAIR arm still includes PAIR.')
    require(by_id['M06']['settings']['gamma'] == 1, 'Matched NONNEG gamma differs.')
    require(set(by_id['P05']['settings']['cct_gradient_scope']) == {'T0', 'T1', 'ALL_DT'},
            'Task-private group omitted from P05.')
    for key in ['H10', 'H11', 'H12', 'H13']:
        cfg = by_id[key]['settings']
        require(cfg['state_count'] == 6 and cfg['source_bank_each'] == 252, key + ': capacity.')
        require(cfg['sources_per_predictor'] * cfg['positions_per_source'] == 252,
                key + ': source support mismatch.')
        require(cfg['clock'] == 'all_six_valid_common_event', key + ': clock mismatch.')
    require(p['cct']['balanced_history']['zero_before_first_common_event'] is True,
            'Balanced history used before first shared event.')
    require(by_id['H20']['settings']['inherit_arm'] == 'H11', 'H20 comparator differs.')

    counts = Counter(a['stage'] for a in core)
    require(dict(counts) == {2: 10, 3: 11, 4: 12, 5: 2, 6: 7}, 'Stage counts differ.')
    a = m['accounting']
    require(len(core) == a['mandatory_variants'] == 42, 'Wrong core variant total.')
    require(len(core) * 10 == a['mandatory_formal_slots'] == 420, 'Wrong core slots.')
    cp = m['competitive']
    require(len(cp) == a['competitive_variants'] == 13, 'Wrong competitive count.')
    require(len({x['method_id'] for x in cp}) == 13, 'Duplicate competitive family.')
    dev_comp = sum(x['max_dev_configs_per_dataset'] for x in cp) * 2 * 2
    require(dev_comp == a['development_competitive_max_slots'] == 752, 'Competitive budget.')
    require(len(cp) * 10 == a['competitive_formal_max_slots'] == 130, 'Competitive slots.')
    require(sum(x['max_formal_slots'] for x in conditional) == a['conditional_formal_max_slots'] == 150,
            'Conditional formal slot total differs.')
    require(420 + 130 + 150 == a['core_plus_competitive_plus_conditional_max_slots_before_alias'],
            'Combined formal ceiling differs.')
    require(sum(x['backbone'] == 'M3oE_fixed1_vendor' for x in core) == a['m3oe_variants'] == 40,
            'Wrong M3oE variant count.')
    require(40 * 5 * sum(p['datasets'][d]['formal_updates'] for d in datasets)
            == a['m3oe_total_updates'] == 690000, 'M3oE cost arithmetic differs.')

    tasks = {x['id']: x for x in t['tasks']}
    require(len(tasks) == len(t['tasks']), 'Duplicate task IDs.')
    complete: set[str] = set()
    while True:
        ready = {k for k, v in tasks.items() if k not in complete
                 and set(v['dependencies']).issubset(complete)}
        if not ready:
            break
        complete.update(ready)
    require(complete == set(tasks), 'Task DAG has a cycle or missing dependency.')
    covered = {x for task in tasks.values() for x in task.get('method_ids', [])}
    require(covered == expected_core, 'Checklist does not cover all mandatory variants.')
    require(tasks['T13']['may_remain_pending_without_blocking_validation_delivery'],
            'Test gate incorrectly blocks authorized Validation delivery.')

    require(p['source_commit'] == s['project']['commit'], 'Source commit identity differs.')
    for row in s['uploaded_sources']:
        data = (plan / row['path']).read_bytes()
        require(hashlib.sha256(data).hexdigest() == row['sha256'], 'Uploaded source changed: ' + row['path'])
        require(len(data) == row['bytes'], 'Uploaded source size differs: ' + row['path'])
    for row in s['full_read_coverage']:
        covered_lines = {i for lo, hi in row['segments'] for i in range(lo, hi + 1)}
        require(covered_lines == set(range(1, row['total_lines'] + 1)),
                'Incomplete reading coverage: ' + row['path'])
    forbidden = set(s['excluded_from_reading'])
    for row in s['project_source_files']:
        require(row['path'] not in forbidden, 'Forbidden context included in source manifest.')
        if args.check_source_snapshot and row['path'] not in forbidden:
            source = root / row['path']
            require(source.is_file(), 'Missing pinned source: ' + row['path'])
            if source.is_file():
                require(hashlib.sha256(source.read_bytes()).hexdigest() == row['sha256'],
                        'Pinned source changed: ' + row['path'])
    for u in s['upstream']:
        require(bool(re.fullmatch(r'[0-9a-f]{40}', u['commit'])), 'Incomplete upstream commit.')
        for row in u.get('files', []):
            require(bool(re.fullmatch(r'[0-9a-f]{40}', row['git_blob_sha'])), 'Invalid upstream blob SHA.')

    for name in p['normative_documents']:
        path = plan / name
        require(path.is_file(), 'Missing normative document: ' + name)
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8')
        require(len(re.findall(r'^```', text, re.M)) % 2 == 0, 'Unclosed code fence: ' + name)
        for link in re.findall(r'\]\(([^\s)]+)\)', text):
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', link) or link.startswith('#'):
                continue
            target = (path.parent / link.split('#')[0]).resolve()
            # Main repository references are audited separately; only check bundle-local links.
            if target.is_relative_to(plan):
                require(target.exists(), f'{name}: missing local link {link}')
    summary = dict(status='PASS' if not errors else 'FAIL', checks=checks,
                   core_variants=len(core), core_formal_slots=420,
                   competitive_dev_max_slots=dev_comp, competitive_formal_max_slots=130,
                   conditional_formal_max_slots=150, source_files=len(s['project_source_files']),
                   training_executed=False, test_accessed=False, errors=errors)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
