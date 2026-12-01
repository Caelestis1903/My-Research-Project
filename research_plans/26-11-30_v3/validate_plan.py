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
    execution = p['execution_identity']
    require(execution['source_hash_scope'] == 'runtime_imports_content_sha256_plus_git_head_provenance',
            'Execution source hash must cover imported local content and keep HEAD as provenance.')
    require(execution['runtime_dependency_roots'] == [
        'experiments/conditional_history_shared_update_20261122',
        'experiments/conditional_information_momentum_20261102_v3',
        'experiments/three_directions_20261128'], 'Runtime dependency roots differ.')
    require(execution['runtime_dependency_extensions'] == ['.py', '.json', '.yaml', '.yml'],
            'Runtime dependency extension scope differs.')
    require(execution['each_root_must_exist_and_contain_supported_file'] is False
            and execution['hash_existing_dependency_roots_only'] is True,
            'Dependency root hashing should include existing roots without failing on standalone checkouts.')
    require(execution['selection_hash_scope'] == {
        'protocol_json_paths': ['hpo', 'cct', 'datasets', 'training', 'gaussian', 'seeds'],
        'experiment_matrix_json_paths': ['core', 'competitive', 'conditional']},
        'Selection hash scope must record registered plan selection parameters without locking raw code bytes.')
    require(execution['selection_hash_role'] == 'plan_parameter_provenance_only_no_code_byte_stale_lock',
            'Selection hash should act as provenance without blocking on code edits.')
    require(execution['selection_hash_binds'] == [
        'HPO_SELECTION.json', 'MATCHED_CONFIG_FREEZE.json', 'COMPETITIVE_CONFIG_FREEZE.json',
        'REFINEMENT_FREEZE.json', 'FINAL_TRANSFER_FREEZE.json',
        'development_and_formal_rosters'], 'Selection hash freeze and roster bindings differ.')
    require(execution['selection_hash_change_invalidates_freezes_but_does_not_change_training_source_hash'] is False,
            'Selection hash provenance must not hard-invalidate existing freezes.')
    require(p['stage_execution']['command'] == 'run --advance --through-stage N --supervised'
            and p['stage_execution']['default_through_stage'] == 2
            and p['stage_execution']['stage_min'] == 2
            and p['stage_execution']['stage_max'] == 6
            and p['stage_execution']['requires_supervised'], 'Stage execution contract differs.')
    require(p['hpo']['competitive_family_ids'] == ['C05', 'C06', 'M03', 'M04', 'M06'],
            'Competitive family registry differs.')
    require(p['hpo']['selection_round_policy'] ==
            'complete_all_candidates_for_both_development_seeds_and_50_epochs_before_ranking_and_freezing_each_round',
            'HPO rounds may be selected before all candidates/seeds complete.')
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
    require(p['baseline_profiles']['B01']['technical_hpo'] is False and
            p['baseline_profiles']['B01']['configuration_policy'] == 'fixed_complete_fallback_no_technical_hpo',
            'HyperGate fallback must use its fixed reconstruction without a nonexistent HPO gate.')
    require('requires_baseline_16config_hpo' not in hg and 'BASELINE_TECHNICAL_HPO' not in m['gates'],
            'Obsolete HyperGate technical-HPO trigger remains.')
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
                     | {'H01', 'H02', 'H03'} | {'G00', 'G01'}
                     | {f'S{i:02}' for i in range(1, 6)})
    core = m['core']
    conditional = m['conditional']
    by_id = {a['id']: a for a in core + conditional}
    aliases = {a['id'] for a in m['aliases']}
    known_ids = set(by_id) | aliases
    require(len(by_id) == len(core) + len(conditional), 'Duplicate method IDs.')
    require({a['id'] for a in core} == expected_core, 'Core membership differs from streamlined 04.')
    roles = {'matched', 'published', 'sensitivity', 'conditional', 'refinement', 'cross_backbone', 'competitive'}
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
    probe = p['diagnostics']['history_gradient_probe']
    require(probe['method_id'] == 'M02' and probe['max_anchors_per_trajectory'] == 5,
            'M02 gradient probe scope differs.')
    require(probe['lambda_weighted_channels'] and probe['lambda_zero_probe'] is False,
            'M02 gradient probe must use matched lambda-weighted channels only.')
    require(probe['record_fields'] == ['status', 'anchor_kind', 'actual_loss', 'reference_loss',
            'actual_l2', 'reference_l2', 'actual_over_reference_l2', 'cosine', 'active_cells', 'pair_hashes'],
            'M02 gradient probe fields differ from the implementation contract.')
    require(probe['anchors'] == [
        {'anchor_kind': 'global_step', 'value': 2},
        {'anchor_kind': 'epoch_last_batch', 'value': 1},
        {'anchor_kind': 'epoch_last_batch', 'value': 10},
        {'anchor_kind': 'epoch_last_batch', 'value': 25},
        {'anchor_kind': 'epoch_last_batch', 'value': 50}],
        'M02 gradient probe anchors differ.')
    require(probe['status_values'] == ['ACTUAL_ONLY', 'COMPLETE', 'NO_ACTIVE_HISTORY',
            'NO_GRADIENT_GRAPH', 'REFERENCE_NO_GRADIENT_GRAPH'],
            'M02 gradient probe status values differ.')
    require(probe['actual'] == 'M02_shuffled_coefficient_or_C05_actual_signed'
            and probe['reference'] == 'C05_unshuffled_coefficient_same_state_on_M02',
            'M02 gradient probe actual/reference semantics must match objectives.py.')
    require(p['evaluation']['test']['default_comparison_families'] ==
            ['C05_MAIN', 'C05_ONLINE', 'FINAL_METHOD'] and
            p['evaluation']['test']['competitive_test_families_require_predeclaration'],
            'Test comparison-family defaults differ.')

    counts = Counter(a['stage'] for a in core)
    require(dict(counts) == {2: 10, 3: 11, 4: 3, 5: 2, 6: 5}, 'Stage counts differ.')
    a = m['accounting']
    require(len(core) == a['mandatory_variants'] == 31, 'Wrong core variant total.')
    require(len(core) * 10 == a['mandatory_formal_slots'] == 310, 'Wrong core slots.')
    cp = m['competitive']
    require(len(cp) == a['competitive_variants'] == 5, 'Wrong competitive count.')
    require({x['method_id'] for x in cp} == {'C05', 'C06', 'M03', 'M04', 'M06'}, 'Unexpected competitive family.')
    require(all(x['family_id'] == x['method_id'] and x['stage'] == 3 for x in cp),
            'Competitive families must use distinct Stage 3 logical identities.')
    expected_competitive_grids = {
        'C05': {'lambda_cct': [0, 0.01, 0.05, 0.2, 1, 5]},
        'C06': {'lambda_cct': [0, 0.01, 0.05, 0.2, 1, 5]},
        'M03': {'lambda_cct': [0, 0.01, 0.05, 0.2, 1, 5]},
        'M04': {'lambda_cct': [0, 0.01, 0.05, 0.2, 1, 5]},
        'M06': {'gamma': [0, 0.1, 0.25, 0.5, 1, 2]},
    }
    for row in cp:
        dimension = row['search_dimensions'][0]
        require(row['grid'] == expected_competitive_grids[row['method_id']],
                f"{row['method_id']}: competitive six-point grid differs from the registered design.")
        require(set(row['grid']) == {dimension} and len(row['grid'][dimension]) == 6,
                f"{row['method_id']}: competitive grid must be six points on its registered dimension.")
        require(dimension == ('gamma' if row['method_id'] == 'M06' else 'lambda_cct'),
                f"{row['method_id']}: competitive strength dimension differs.")
        require(row['alpha_rule'] in {'zero', 'inherit_positive'},
                f"{row['method_id']}: competitive alpha inheritance is ambiguous.")
    dev_comp = sum(x['max_dev_configs_per_dataset'] for x in cp) * 2 * 2
    require(dev_comp == a['development_competitive_max_slots'] == 120, 'Competitive budget.')
    require(sum(x['max_formal_slots'] for x in cp) == a['competitive_formal_max_slots'] == 50,
            'Competitive formal slots.')
    require(a['competitive_stages']['S3'] == 50 and a['stage3_formal_slots_total'] == 160,
            'Stage 3 matched plus competitive formal total differs.')
    require(sum(x['max_formal_slots'] for x in conditional) == a['conditional_formal_max_slots'] == 140,
            'Conditional formal slot total differs.')
    require(310 + 50 + 140 == a['core_plus_competitive_plus_conditional_max_slots_before_alias'],
            'Combined formal ceiling differs.')
    require(310 + 84 + 120 + 50 == a['base_total_max_slots_including_development'] == 564,
            'Base total slot arithmetic differs.')
    require(a['baseline_technical_hpo_max_slots'] == 0, 'Unexpected optional baseline HPO budget.')
    require(sum(x['backbone'] == 'M3oE_fixed1_vendor' for x in core) == a['m3oe_variants'] == 29,
            'Wrong M3oE variant count.')
    require(29 * 5 * sum(p['datasets'][d]['formal_updates'] for d in datasets)
            == a['m3oe_total_updates'] == 500250, 'M3oE cost arithmetic differs.')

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
    require(tasks['T07']['competitive_method_ids'] == p['hpo']['competitive_family_ids']
            and tasks['T07']['competitive_dev_max_slots'] == 120
            and tasks['T07']['competitive_formal_max_slots'] == 50
            and tasks['T07']['nominal_formal_slots'] == 160,
            'Checklist Stage 3 competitive slots differ from the protocol/matrix.')
    require('T07' in tasks['T08']['dependencies'] and 'T08' in tasks['T09']['dependencies']
            and 'T10' in tasks['T11']['dependencies'],
            'Stage advancement dependencies are not sequential.')
    require('FINAL_TRANSFER_FREEZE.json' in tasks['T11']['outputs'],
            'Conditional cross-backbone selection freeze is missing from the Stage 6 checklist.')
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
            if target.is_relative_to(plan):
                require(target.exists(), f'{name}: missing local link {link}')
    summary = dict(status='PASS' if not errors else 'FAIL', checks=checks,
                   core_variants=len(core), core_formal_slots=len(core) * 10,
                   competitive_dev_max_slots=dev_comp, competitive_formal_max_slots=a['competitive_formal_max_slots'],
                   conditional_formal_max_slots=sum(x['max_formal_slots'] for x in conditional),
                   base_total_max_slots=a['base_total_max_slots_including_development'],
                   source_files=len(s['project_source_files']),
                   training_executed=False, test_accessed=False, errors=errors)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
