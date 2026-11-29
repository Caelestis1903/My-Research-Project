"""Foreground Train-only worker for a single authenticated EXP075 trajectory."""
import argparse
import copy
import json
import os
import resource
import signal
import subprocess
import tempfile
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

from source import (ANCHORS, BATCH, CONTROL, DATASETS, DESIGN_HASH, DIAGNOSED, HERE, HISTORICAL,
                    IdentityError, LOSSES, OLD_STUDY, REPORT, ROOT, SEEDS, SOURCE_HASH, STATE, STUDY,
                    Source, digest, read, require, sha)

SIGNAL = None
FINGERPRINTS = (*STATE, 'epoch_order')
FLOATING = ('model', 'ema', 'optimizer')


class Stopped(RuntimeError):
    pass


def save(path, value, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            if immutable:
                os.link(temporary, path)
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def stop_controls():
    current = []
    retired = {}
    for root in (ROOT, CONTROL):
        historical = root/OLD_STUDY/'AUTONOMOUS_STATE.json'
        if historical.is_file():
            a = read(historical)
            retired[str(historical)] = {k: a.get(k) for k in ('status', 'termination_reason', 'manual_stop_requested')}
        for directory in (root, root/STUDY, root/REPORT.relative_to(ROOT)):
            for flag in ('STOP_AUTONOMOUS', 'STOP_TRAINING', 'STOP_REPLAY', 'PAUSE_TRAINING', 'PAUSE_REPLAY'):
                if (directory/flag).exists():
                    current.append(str(directory/flag))
            for name in ('AUTONOMOUS_STATE.json', 'STOP_CONTROLS.json', 'REPLAY_CONTROL.json'):
                path = directory/name
                if not path.is_file():
                    continue
                state = read(path)
                if (state.get('manual_stop_requested') or state.get('manual_stop') or
                        state.get('pause_requested') or state.get('termination_reason') == 'USER_STOPPED' or
                        state.get('status') in ('PAUSED', 'USER_STOPPED')):
                    current.append(str(path))
    return dict(active=current, retired_cycle05=retired)


def interrupted(signum, _frame):
    global SIGNAL
    SIGNAL = signal.Signals(signum).name


def guard():
    active = stop_controls()['active']
    if SIGNAL or active:
        raise Stopped(', '.join((*([SIGNAL] if SIGNAL else []), *active)))


def resources(device, process_sample=False):
    mem = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
           if line.startswith(('MemTotal:', 'MemAvailable:'))}
    result = dict(cpu_seconds=time.process_time(), host_ram_fraction=1-mem['MemAvailable']/mem['MemTotal'],
                  process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    if device.type == 'cuda':
        result.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      cuda_usable_bytes=torch.cuda.get_device_properties(device).total_memory)
        if process_sample:
            output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                                              '--format=csv,noheader,nounits'], text=True)
            rows = [line.split(', ') for line in output.splitlines()]
            result['process_gpu_mib'] = {gpu: int(mib) for pid, gpu, mib in rows
                                         if pid == str(os.getpid()) and mib.isdigit()}
    return result


def live_hashes(protocol, model, ema, optimizer, loader, device):
    states = (model.state_dict(), ema.state_dict(), optimizer.state_dict(),
              protocol.rng_state(device), loader.get_state())
    return {f'{key}_hash': protocol.state_digest(state) for key, state in zip(STATE, states)}


def optimizer_schema(model, opt, config, counters, finite=False):
    named = list(model.named_parameters())
    require(len(opt.param_groups) == 1, 'source Adam group count')
    group = opt.param_groups[0]
    require([id(v) for v in group['params']] == [id(v) for _, v in named], 'source Adam parameter order')
    options = {k: v for k, v in group.items() if k != 'params'}
    options['betas'] = list(options['betas'])
    for key in ('lr', 'eps', 'weight_decay', 'amsgrad', 'foreach', 'fused', 'decoupled_weight_decay'):
        require(options[key] == config[key], 'source Adam option', key)
    require(options['betas'] == config['betas'] and
            all(options[k] is False for k in ('maximize', 'capturable', 'differentiable')), 'source Adam flags')
    for name, param in named:
        if counters[name] == 0:
            require(param not in opt.state, name, 'unexpected lazy Adam state')
            continue
        state = opt.state[param]
        require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'} and
                state['step'].item() == counters[name], name, 'actual per-parameter Adam clock')
        for field in ('exp_avg', 'exp_avg_sq'):
            moment = state[field]
            require(moment.shape == param.shape and moment.dtype == param.dtype and moment.device == param.device,
                    name, field, 'Adam moment schema')
            if finite:
                require(bool(moment.isfinite().all()), name, field, 'finite Adam moments')
    return dict(options=options, counters=counters.copy(),
                parameters={name: dict(shape=list(p.shape), dtype=str(p.dtype)) for name, p in named})


def train_batch(bundle, ids, device):
    return (torch.as_tensor(bundle.train_x[ids], device=device).T,
            torch.as_tensor(bundle.train_y[ids], device=device))


def verify_batch(value, archived, context):
    require(all(context[k] == archived[k] for k in ('dataset', 'seed', 'epoch', 'batch', 'global_step')) and
            value['ledger'] == archived['ledger'] and
            value['row_order_hash'] == archived['row_order_hash'], 'batch order/support/clock', context)
    for k in ('optimizer_updates', 'ema_updates', 'zero_delta_canonical'):
        require(value[k] == archived[k], k, context)
    for k in ('rng_key_version', 'rng_streams', 'view_rng_draws_skipped'):
        require(value['diagnostics'][k] == archived['diagnostics'][k], k, context)
    if context['diagnose']:
        actual = value['diagnostics']['gradient']
        expected = archived['diagnostics']['gradient']
        for k in ('none_parameters', 'parameter_step_min', 'parameter_step_max'):
            require(actual[k] == expected[k], k, context)
        for k in ('total_data_gradient_norm', 'actual_update_l2_norm'):
            require(abs(actual[k]-expected[k]) <= .01*max(abs(expected[k]), 1e-8), k, context, actual[k], expected[k])
    if context['global_step'] == 1:
        for k in LOSSES:
            require(abs(value[k]-archived[k]) <= 2e-5, 'first step BCE', k, value[k], archived[k])


def verify_epoch(epoch, step, c, archived, hashes, current_batches, historical_batches):
    require(step == epoch*c['steps_per_epoch'] == archived['global_step'], 'epoch clock', epoch, step)
    for name in ('rng', 'loader', 'epoch_order'):
        require(hashes[f'{name}_hash'] == archived[f'{name}_hash'], 'epoch discrete digest', epoch, name)
    weights = [v['ledger']['B'] for v in historical_batches]
    summaries = {}
    for loss in LOSSES:
        current = sum(n*v[loss] for n, v in zip(weights, current_batches))/sum(weights)
        expected = archived[loss]
        error95 = float(np.quantile([abs(v[loss]-a[loss])
                                    for v, a in zip(current_batches, historical_batches)], .95))
        require(abs(current-expected) <= max(5e-4, .001*abs(expected)), 'epoch Train BCE', epoch, loss, current, expected)
        require(error95 <= max(.002, .005*abs(expected)), 'epoch Train batch BCE p95', epoch, loss, error95)
        summaries[loss] = dict(actual=current, historical=expected, batch_absolute_error_p95=error95)
    differences = [name for name in FLOATING if hashes[f'{name}_hash'] != archived[f'{name}_hash']]
    return dict(epoch=epoch, step=step, current=hashes,
                historical={f'{k}_hash': archived[f'{k}_hash'] for k in FINGERPRINTS},
                differences=differences, losses=summaries,
                historical_batch_receipt=dict(path=archived['support_log'], sha256=archived['support_log_sha256']),
                identity=('SAME_PROTOCOL_NON_BITWISE_REPLAY' if differences else 'EXACT_FINGERPRINT_REPLAY'))


def verify_eval_omission(source, model, ema, x, device):
    p = source.protocol
    checks = {}
    for name, m in (('online', model), ('fixed_ema', ema)):
        modes = [child.training for child in m.modules()]
        require(all(v == modes[0] for v in modes), 'source mode consistency', name)
        rng = p.state_digest(p.rng_state(device))
        before = p.state_digest(m.state_dict())
        with torch.no_grad():
            a = m(x)
            try:
                m.eval()
                b = m(x)
            finally:
                m.train(modes[0])
            c = m(x)
        require(torch.equal(a, b) and torch.equal(a, c) and
                before == p.state_digest(m.state_dict()) and rng == p.state_digest(p.rng_state(device)) and
                modes == [child.training for child in m.modules()], 'eval omission invariants', name)
        checks[name] = dict(rows=x.shape[1], forward_calls=3, predictions_state_rng_mode='EXACT_MATCH')
    return checks


def same_anchor(parent, identity, manifest):
    old_manifest = read(parent.parent/'REPLAY_MANIFEST.json')
    compatibility = ('job', 'source_hash', 'design_sha256', 'implementation_sha256', 'data', 'smoke')
    require(all(manifest[k] == old_manifest[k] for k in compatibility), 'resume parent incompatibility', parent)
    old = read(parent/'IDENTITY.json')
    required = ('identity', 'epoch', 'step', 'current', 'historical', 'batches', 'adam_schema')
    if any(old[k] != identity[k] for k in required):
        return None
    s1, s2 = read(parent/'S1.json'), read(parent/'S2.json')
    completed = ('S1_PASS', 'S1_UNRESOLVED', 'S1_DEGENERATE_ZERO', 'S1_MEAN_MISMATCH')
    if s1['status'] not in completed or s2['status'] in ('S2_INTERRUPTED', 'S2_TECHNICAL_FAILURE'):
        return None
    checks = {f'{k}_hash': old['current'][f'{k}_hash'] for k in STATE}
    require(all(value['formal_key'] == manifest['job']['key'] and value['anchor_epoch'] == old['epoch'] and
                value['live_hashes_before'] == value['live_hashes_after'] == checks for value in (s1, s2)),
            'resume diagnostic state binding', parent)
    return s1, s2


def run(args, out, meter):
    from diagnostics import audit

    guard()
    device = torch.device(args.device)
    require(device.type == 'cuda' and device.index is not None, 'provide an explicit CUDA worker device')
    source = Source(args.historical_source)
    p = source.protocol
    c_environment = p.environment_identity()
    require(torch.cuda.is_available(), 'CUDA is unavailable')
    job, result, epochs = source.trajectory(args.dataset, 'AXIS-IID2', args.seed)
    c = job['config']
    bundle, data = source.train_bundle(args.dataset)
    p.setup(args.seed, device)
    model = p.make_model(bundle, p.load_protocol()['datasets'][args.dataset]['source']).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = p.optimizer(model, c)
    loader = torch.Generator().manual_seed(args.seed+11000)
    initial_hash = p.state_digest(model.state_dict())
    require(initial_hash == result['initial_hash'], 'initial source model hash')
    files = {path.name: sha(path) for path in sorted(HERE.glob('*.py'))}
    manifest = dict(schema_version=1, attempt=out.name, execution_id=meter['execution_id'],
                    smoke=args.smoke, job=job, source_hash=SOURCE_HASH,
                    design_sha256=DESIGN_HASH, implementation_sha256=digest(files), implementation_files=files,
                    historical_source=str(source.root), source_commits=source.commits, source_files=source.files,
                    imports=source.modules, data=data, environment=c_environment, pid=os.getpid(),
                    initial_hash=initial_hash, backend=dict(device=str(device),
                    device_name=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
                    selected_epochs=result['selected_epochs'], selected_hashes=result['selected_hashes'],
                    historical_worker_seconds=result['worker_seconds'], stop_controls=stop_controls(),
                    test_accessed=False, validation_arrays_opened=False)
    save(out/'REPLAY_MANIFEST.json', manifest, immutable=True)
    torch.cuda.reset_peak_memory_stats(device)
    counters = dict.fromkeys((name for name, _ in model.named_parameters()), 0)
    optimizer_schema(model, opt, c, counters)
    step, first_diff = 0, None
    fixed = None
    begin_gpu, end_gpu = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    epochs_out = {}
    selected = {}
    for epoch in range(1, 51):
        guard()
        model.train()
        order = torch.randperm(len(bundle.train_y), generator=loader).numpy()
        order_hash = p.state_digest(bundle.train_row_ids[order])
        expected = epochs[epoch]
        require(order_hash == expected['epoch_order_hash'], 'canonical epoch permutation', epoch)
        historical_batches = source.batches(expected)
        require(len(historical_batches) == c['steps_per_epoch'], 'historical batch count', epoch)
        if epoch == 1:
            fixed = (order[:BATCH].copy(), order[BATCH:2*BATCH].copy())
            for i, ids in enumerate(fixed):
                require(len(ids) == BATCH and
                        p.state_digest(bundle.train_row_ids[ids]) == historical_batches[i]['row_order_hash'],
                        'fixed Train batch order', i+1)
            x, y = train_batch(bundle, fixed[0][:128], device)
            check = verify_eval_omission(source, model, ema, x, device)
            save(out/'VALIDATION_OMISSION.json', check, immutable=True)
            del x, y
        current_batches = []
        for batch, offset in enumerate(range(0, len(order), BATCH), 1):
            guard()
            ids = order[offset:offset+BATCH]
            step += 1
            x, y = train_batch(bundle, ids, device)
            context = dict(dataset=args.dataset, seed=args.seed, epoch=epoch, batch=batch, global_step=step,
                           row_order_hash=p.state_digest(bundle.train_row_ids[ids]),
                           diagnose=batch == 1 and epoch in DIAGNOSED)
            begin_gpu.record()
            value = source.core.train_step(model, opt, ema, x, y, c, context)
            end_gpu.record()
            end_gpu.synchronize()
            meter['training_cuda_event_seconds'] = meter.get('training_cuda_event_seconds', 0.)+begin_gpu.elapsed_time(end_gpu)/1000
            for name in ('probe_seconds', 'construction_seconds', 'training_seconds'):
                field = f'source_reported_{name}'
                meter[field] = meter.get(field, 0.)+value[name]
            meter['canonical_train_steps'] = step
            meter['training_forward_calls'] += 2 if value['zero_delta_canonical'] else 6
            meter['training_backward_calls'] += 3
            verify_batch(value, historical_batches[batch-1], context)
            for name, param in model.named_parameters():
                counters[name] += int(param.grad is not None)
            current_batches.append(dict(batch=batch, row_digest=value['row_order_hash'], rows=len(ids),
                                        support={k: v['count'] for k, v in value['ledger']['cells'].items()},
                                        zero_delta_canonical=value['zero_delta_canonical'],
                                        **{k: value[k] for k in LOSSES}))
            if context['diagnose']:
                schema = optimizer_schema(model, opt, c, counters)
                active = {name: param.grad is not None for name, param in model.named_parameters()}
                save(out/f'train_first_batch_E{epoch:02}.json', dict(context=context, current=value,
                     historical=historical_batches[batch-1], adam_schema=schema, active=active), immutable=True)
            del x, y, value
            if batch == 1:
                save(out/'PROGRESS.json', dict(stage='TRAIN_ALLOCATED', step=step, epoch=epoch,
                     **resources(device, process_sample=True)))
                if args.smoke:
                    break
            guard()
        schema = optimizer_schema(model, opt, c, counters, finite=True)
        hashes = live_hashes(p, model, ema, opt, loader, device)
        if args.smoke:
            identity = dict(epoch=epoch, step=step, current=hashes, identity='SMOKE_FIRST_STEP_VERIFIED')
        else:
            hashes['epoch_order_hash'] = order_hash
            identity = verify_epoch(epoch, step, c, expected, hashes, current_batches, historical_batches)
            require(expected['counts'] == dict(optimizer_updates=step, ema_updates=step), 'source clocks', epoch)
            if identity['differences'] and first_diff is None:
                first_diff = dict(epoch=epoch, differences=identity['differences'],
                                  floating_divergence_cause='UNRESOLVED_FP32_NUMERICAL_SOURCE')
            identity['first_recorded_floating_difference'] = first_diff
            identity['train_batches'] = current_batches
            epochs_out[str(epoch)] = identity['identity']
            for kind, selected_epoch in result['selected_epochs'].items():
                if epoch == selected_epoch:
                    field = 'model_hash' if kind == 'online' else 'ema_hash'
                    selected[kind] = dict(epoch=epoch, actual=hashes[field], historical=result['selected_hashes'][kind],
                                          fingerprint_match=hashes[field] == result['selected_hashes'][kind],
                                          epoch_identity=identity['identity'])
            save(out/f'epoch_{epoch:02}.json', identity, immutable=True)
        if epoch not in ANCHORS and not args.smoke:
            continue
        require(args.smoke or step == epoch*c['steps_per_epoch'], 'post-tail anchor clock')
        require(all(bool(v.isfinite().all()) for m in (model, ema) for v in m.state_dict().values()), 'finite anchor weights')
        guard()
        x, y = train_batch(bundle, fixed[0], device)
        tx, ty = train_batch(bundle, fixed[1], device)
        identity.update(adam_schema=schema, batches={
            k: dict(row_digest=p.state_digest(bundle.train_row_ids[ids]), support=source.core.support_ledger(bx, by))
            for k, ids, bx, by in (('gradient', fixed[0], x, y), ('readout', fixed[1], tx, ty))})
        anchor = out/('SMOKE' if args.smoke else f'E{epoch:02}')
        save(anchor/'IDENTITY.json', identity, immutable=True)
        def publish(stage, data):
            save(anchor/f'{stage}.json', data, immutable=True)
            meter.setdefault('anchors', {}).setdefault(str(epoch), {})[stage] = data['status']

        reuse = None
        if args.reuse_from is not None and (args.reuse_from/anchor.name/'S2.json').exists():
            reuse = same_anchor(args.reuse_from/anchor.name, identity, manifest)
        if reuse is not None:
            for name, value in zip(('S1', 'S2'), reuse, strict=True):
                publish(name, {**value, 'reused_from': str(args.reuse_from/anchor.name)})
        else:
            def allocation(stage):
                sample = resources(device, process_sample=True)
                save(out/'PROGRESS.json', dict(stage=stage, step=step, epoch=epoch, **sample))
                stage_samples = meter.setdefault('diagnostic_stage_resources', {})
                stage_samples.setdefault(str(epoch), {})[stage] = sample

            def snapshot():
                return live_hashes(p, model, ema, opt, loader, device)

            begin_gpu.record()
            try:
                audit(source.core, model, opt, x, y, tx, ty, identity, job, publish, guard, allocation,
                      snapshot, meter, args.smoke, Stopped)
            finally:
                end_gpu.record()
                end_gpu.synchronize()
                meter['anchor_cuda_event_seconds'] = meter.get('anchor_cuda_event_seconds', 0.)+begin_gpu.elapsed_time(end_gpu)/1000
        del x, y, tx, ty
        torch.cuda.empty_cache()
        if args.smoke:
            return dict(status='SMOKE_COMPLETE', step=step)
    return dict(status='REPLAY_COMPLETE', step=step, epochs=epochs_out, selected=selected,
                anchor_pair=[epochs_out[str(e)] for e in ANCHORS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--historical-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New attempt directory under the RV artifact root')
    parser.add_argument('--reuse-from', type=Path, help='Earlier attempt directory with accepted anchors')
    parser.add_argument('--smoke', action='store_true', help='One canonical Train step and live callback checks')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT/STUDY):
        parser.error(f'--output must be under {ROOT/STUDY}')
    if args.reuse_from is not None:
        args.reuse_from = args.reuse_from.resolve()
        if args.smoke or not args.reuse_from.is_relative_to(ROOT/STUDY):
            parser.error('--reuse-from requires an earlier formal RV attempt')
    for name in ('SIGINT', 'SIGTERM', 'SIGHUP'):
        signal.signal(getattr(signal, name), interrupted)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    meter = dict(execution_id=uuid.uuid4().hex, planned_anchors=(1 if args.smoke else 2),
                 canonical_train_steps=0, training_forward_calls=0, training_backward_calls=0,
                 audit_forward_calls=0, audit_backward_calls=0)
    status, exit_code = {}, 0
    try:
        status = run(args, out, meter)
    except Stopped as exc:
        status, exit_code = dict(status='REPLAY_STOPPED_OR_PAUSED', cause=str(exc)), 10
    except IdentityError as exc:
        status, exit_code = dict(status='REPLAY_IDENTITY_MISMATCH', cause=str(exc), traceback=traceback.format_exc()), 20
    except Exception as exc:
        status, exit_code = dict(status='REPLAY_TECHNICAL_FAILURE', cause=repr(exc),
                                 cuda_oom=isinstance(exc, torch.OutOfMemoryError), traceback=traceback.format_exc()), 30
    finally:
        device = torch.device(args.device) if torch.cuda.is_initialized() else torch.device('cpu')
        stages = {}
        for anchor in meter.get('anchors', {}).values():
            for stage, outcome in anchor.items():
                stage_counts = stages.setdefault(stage, {})
                stage_counts[outcome] = stage_counts.get(outcome, 0)+1
        summary = {**status, **meter, **resources(device), 'stage_dispositions': stages,
                   'worker_seconds': time.perf_counter()-start, 'exit_code': exit_code, 'test_accessed': False}
        save(out/'COST_STAGE_LEDGER.json', summary, immutable=True)
        print(json.dumps(dict(output=str(out), status=status.get('status'), exit_code=exit_code)), flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
