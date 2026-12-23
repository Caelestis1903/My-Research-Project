"""Train registered Track-2 Validation trajectories and deterministically replay them in RAM."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.mdmt_t2_perturbation_response'

import torch

from . import models, provenance as p
from experiments.va_hat_20261220 import models as native_models, worker as native_worker
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_havat_r5_20261215 import worker as r5_worker


class Stopped(RuntimeError):
    """A stop was observed between successful atomic optimizer updates."""


class StopControl:
    def __init__(self, track_root):
        self.track_root = track_root
        self.signal = None
        self._last_poll = 0.
        self._marker = None

    def __call__(self, force=False):
        if self.signal:
            return self.signal
        now = time.monotonic()
        if force or now - self._last_poll >= .25:
            self._marker = p.stop_marker(self.track_root)
            self._last_poll = now
        return self._marker

    def check(self, force=False):
        reason = self(force)
        if reason:
            raise Stopped(str(reason))

    def install(self):
        previous = {}
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, self._handle)
        return previous

    def restore(self, previous):
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    def _handle(self, signum, _frame):
        self.signal = signal.Signals(signum).name


class ProcessMemory:
    """Sample this leased PID's full CUDA process residency, while it is live."""
    def __init__(self, lease):
        self.lease = lease
        self.gpu_uuid = lease['gpu_uuid']
        self.pid = os.getpid()
        self.peak_mib = None
        self.current_mib = None
        self.phase_peak_mib = None
        self.samples = 0
        self.errors = 0
        self.error_message = None
        self.fatal_error = None
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._thread = None

    def sample(self):
        with self._lock:
            try:
                lease = p.guard_lease(self.lease['profile'])
                p.require(lease == self.lease, 'Live lease identity changed during process execution')
            except Exception as exc:
                self.fatal_error = f'Live broker lease lost: {exc}'
                self.current_mib = None
                return
            try:
                # This query observes actual per-process residency, including
                # CUDA context and allocator-external memory, not torch peaks.
                result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                                         '--format=csv,noheader,nounits'], check=True, capture_output=True,
                                        text=True, timeout=5)
                current = 0.
                for line in result.stdout.splitlines():
                    fields = [item.strip() for item in line.split(',')]
                    if len(fields) != 3 or fields[0] != str(self.pid):
                        continue
                    if fields[1] != self.gpu_uuid:
                        self.fatal_error = 'Process residency on an unleased physical GPU'
                        raise RuntimeError(self.fatal_error)
                    current += float(fields[2])
                self.current_mib = current
                self.peak_mib = max(self.peak_mib or 0., current)
                self.phase_peak_mib = max(self.phase_peak_mib or 0., current)
                self.samples += 1
            except Exception as exc:
                self.errors += 1
                self.error_message = f'{type(exc).__name__}: {exc}'
                self.current_mib = None

    def _loop(self):
        while not self._finished.wait(2.):
            self.sample()

    def __enter__(self):
        # No detached process. This sampling thread is joined on context exit.
        self.sample()
        self._thread = threading.Thread(target=self._loop, name='t2-process-memory')
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._finished.set()
        self._thread.join()

    def check(self):
        p.require(self.fatal_error is None, self.fatal_error)

    def reset_phase(self):
        with self._lock:
            self.phase_peak_mib = None

    def records(self, *, require_live=True):
        with self._lock:
            if require_live:
                p.require(self.fatal_error is None, self.fatal_error)
            return dict(current_process_mib=self.current_mib, peak_process_mib=self.peak_mib,
                        phase_peak_process_mib=self.phase_peak_mib,
                        process_memory_samples=self.samples, process_memory_errors=self.errors,
                        process_memory_last_error=self.error_message, lease_error=self.fatal_error,
                        process_memory_sampling_interval_seconds=2.)


def resources(device, sampler):
    sampler.sample()
    sampler.check()
    return dict(native_worker.resources(device), **sampler.records())


def log_line(output, record):
    line = json.dumps(record, allow_nan=False, sort_keys=True)
    with (output / 'run.log').open('a') as stream:
        stream.write(line + '\n')
        stream.flush()
    print(line, flush=True)


@contextmanager
def locked_attempt_root(track_root, phase, profile, arm, seed):
    root = p._private_path(track_root / 'output' / phase / profile / arm / f's{seed}')
    root.mkdir(parents=True, exist_ok=True)
    with p._private_path(root / '.attempt.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield root


def attempt_paths(root):
    attempts = sorted(root.glob('attempt*'))
    for path in attempts:
        p.require(p._private_path(path).is_dir() and re.fullmatch(r'attempt[1-9][0-9]*', path.name),
                  f'Invalid attempt directory: {path}')
    return attempts


def new_attempt(root):
    numbers = [int(path.name.removeprefix('attempt')) for path in attempt_paths(root)]
    output = p._private_path(root / f'attempt{max(numbers, default=0) + 1}')
    output.mkdir(exist_ok=False)
    return output


@contextmanager
def attempt_directory(track_root, phase, profile, arm, seed):
    with locked_attempt_root(track_root, phase, profile, arm, seed) as root:
        for path in attempt_paths(root):
            p.require(not p._private_path(path / 'complete.json').exists(), 'Registered trajectory already complete')
        yield new_attempt(root)


def append_epoch(output, epoch_rows):
    # Entire JSONL is republished atomically. This is at most 50 epoch rows,
    # so an abrupt stop cannot leave a half-line eligible for aggregation.
    content = ''.join(json.dumps(row, sort_keys=True, allow_nan=False) + '\n' for row in epoch_rows)
    p.atomic_text(output / 'epochs.jsonl', content)


def validated_count(rows, progress):
    pending = bool(rows and rows[-1]['epoch'] == progress.get('epoch') and not progress.get('validated'))
    return len(rows) - int(pending)


def selected_endpoint(epoch_rows, role):
    peak = max(epoch_rows, key=lambda row: row['evaluations'][role]['macro_auc'])
    epoch = peak['epoch']
    metrics = dict(peak['evaluations'][role])
    model_hash = metrics.pop('model_hash')
    return dict(readout=role, selected_epoch=epoch, selected_model_hash=model_hash,
                metrics=metrics, component_roles=[role], component_hashes=[model_hash],
                evaluation_kernel=peak['evaluation_kernel'],
                selected_prefix_digest=p.digest([row['train']['row_order_hash'] for row in epoch_rows[:epoch]]))


def verify_epoch_history(row, expected, *, full_recovery):
    """Use the exact native A2 warmup identity, or complete E1–4 recovery."""
    for role, reference in expected.items():
        p.require(row['train']['row_order_hash'] == reference['row_order_hash'], 'Historical row order differs')
        if row['epoch'] <= 3 or full_recovery:
            actual = row['evaluations'][role]
            p.require(actual['model_hash'] == reference['model_hash'],
                      f'E{row["epoch"]} {role} historical state differs: {actual["model_hash"]} != {reference["model_hash"]}')
            p.require(row['evaluation_kernel'] == reference['evaluation_kernel'], 'Historical evaluation kernel differs')
            for name, value in actual.items():
                if name != 'model_hash':
                    p.require(value == float(reference[name]), f'E{row["epoch"]} {role} historical metric differs: {name}')
            for name in ('train_supervised_loss', 'train_consistency_loss', 'train_total_loss', 'optimizer_steps'):
                expected_value = float(reference[name]) if reference[name] else None
                p.require(row['train'][name] == expected_value, f'E{row["epoch"]} native loss/budget differs: {name}')


def verify_replay_epoch(actual, reference):
    p.require(actual['epoch'] == reference['epoch']
              and actual['evaluation_kernel'] == reference['evaluation_kernel']
              and actual['train']['row_order_hash'] == reference['train']['row_order_hash']
              and actual['train']['optimizer_steps'] == reference['train']['optimizer_steps']
              and actual['evaluations'] == reference['evaluations'],
              f'E{actual["epoch"]} deterministic Validation replay differs')


def finite_state(model, optimizer, shadows):
    """Check actual state before committing new history. No autograd graph."""
    with torch.no_grad():
        cuda_tensors = []
        cpu_tensors = []
        for estimator in (model, shadows.fast.model, shadows.teacher.model):
            for tensor in (*estimator.parameters(), *estimator.buffers()):
                if tensor.is_floating_point():
                    (cuda_tensors if tensor.is_cuda else cpu_tensors).append(tensor.detach())
        for state in optimizer.state.values():
            for tensor in state.values():
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                    (cuda_tensors if tensor.is_cuda else cpu_tensors).append(tensor.detach())
        # Infinity norms test NaN and infinities without accumulating the
        # potentially large squared norm. All CUDA values have native FP32.
        if cuda_tensors:
            p.require(bool(torch.isfinite(torch.stack(torch._foreach_norm(cuda_tensors, float('inf')))).all()),
                      'Nonfinite student, Adam or EMA state')
        if cpu_tensors:
            p.require(bool(torch.isfinite(torch.stack(torch._foreach_norm(cpu_tensors, float('inf')))).all()),
                      'Nonfinite CPU optimizer state')


def _native_clean_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device,
                        generator, expected_order, stopped, progress, sampler):
    # Keep the KR E1–3 probability-BCE loop, per-step reductions and exact
    # native reference summation. A stop check after both EMA updates does
    # not alter the successful native update sequence or RNG consumption.
    # KR's native PCG64 order is stateless; verify before the native loop.
    order = p.native.epoch_order(key, epoch, bundle, generator)
    p.require(p.native.r7.ordered_row_hash(config['dataset'], order, bundle) == expected_order,
              f'E{epoch} clean row order differs before training')
    del order
    original_update = shadows.update

    def observe_update():
        original_update()
        progress['updates'] += 1
        progress['optimizer_steps'] += 1
        progress['exposure_rows'] = min(progress['updates'] * config['batch_size'], config['train_rows'])
        if progress['updates'] == 1:
            sampler.sample()
        sampler.check()
        stopped.check()

    shadows.update = observe_update
    try:
        train = r5_worker.train_clean_fixed1(bundle, model, optimizer, shadows, config,
                                             key[2], epoch, step, device, expected_order)
    finally:
        shadows.update = original_update
    train.update(train_supervised_loss=train['train_sup_loss'], train_consistency_loss=None,
                 probe_target=None, consistency_target=None, dose=[], ema_teacher_updates=train['updates'],
                 **native_worker.count_forwards(config, train['updates'], train['exposure_rows'], False))
    return train


def training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device,
                   generator, response, expected_order, stopped, progress, sampler):
    """Match native row, loss, optimizer and EMA order; commit T2 history last."""
    response.begin_epoch()
    if config['dataset'] == p.KUAI and epoch <= 3:
        train = _native_clean_epoch(key, epoch, step, bundle, model, optimizer, shadows, config,
                                    device, generator, expected_order, stopped, progress, sampler)
        return train, response.end_epoch()

    model.train()
    started = time.perf_counter()
    order = p.native.epoch_order(key, epoch, bundle, generator)
    order_hash = p.native.r7.ordered_row_hash(config['dataset'], order, bundle)
    p.require(order_hash == expected_order, f'E{epoch} row order differs before training')
    weight = native_models.consistency_weight(config, epoch)
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    dose = native_worker.DoseAccumulator(device, True) if weight else None
    seen = 0
    for batch, offset in enumerate(range(0, len(order), config['batch_size']), 1):
        sampler.check()
        stopped.check()
        window = order[offset:offset + config['batch_size']]
        x = torch.as_tensor(bundle.train_x[window], device=device)
        y = torch.as_tensor(bundle.train_y[window], device=device)
        masks = native_models.membership(x[:, -1])
        step += 1
        optimizer.zero_grad(set_to_none=True)
        try:
            terms = models.loss_terms(model, shadows.teacher.model, config, x, y, masks, epoch, step, response)
            terms.total.backward()
            optimizer.step()
            shadows.update()
            if weight and config['t2_alpha']:
                finite_state(model, optimizer, shadows)
            response.commit()
        except BaseException:
            response.discard()
            raise
        if batch == 1:
            sampler.sample()
        with torch.no_grad():
            rows = len(window)
            sums[0].add_(terms.supervised, alpha=rows)
            sums[2].add_(terms.total, alpha=rows)
            sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
            if dose is not None:
                sums[1].add_(terms.consistency, alpha=rows)
                dose.add(terms.dose, masks, terms.difference)
        seen += rows
        progress.update(updates=batch, optimizer_steps=step, exposure_rows=seen)
        if stopped():
            progress['row_order_hash'] = order_hash
            progress['loss_sums'] = sums.cpu().tolist()
            stopped.check()

    values = sums.cpu().tolist()
    dose_rows = dose.records() if dose is not None else []
    p.require(seen == config['train_rows'] and len(window) == config['tail_rows']
              and batch == config['steps_per_epoch'] and step == epoch * batch
              and all(math.isfinite(value) for value in values)
              and (not dose_rows or dose_rows[0]['n'] == seen), f'Invalid training geometry/loss at E{epoch}')
    supervised, consistency, total, norm = (value / seen for value in values)
    counts = native_worker.count_forwards(config, batch, seen, bool(weight))
    if weight and config['t2_alpha']:
        counts.update(student_response_forwards=batch, student_response_rows=seen,
                      teacher_forwards=2 * batch, teacher_rows=2 * seen,
                      forward_calls=7 * batch)
    train = dict(train_seconds=time.perf_counter() - started, updates=batch, optimizer_steps=step,
                 backward_calls=batch, ema_updates=batch, ema_fast_updates=batch,
                 ema_teacher_updates=batch, exposure_rows=seen, covered_rows=seen if weight else 0,
                 row_order_hash=order_hash, train_supervised_loss=supervised,
                 train_consistency_loss=consistency if weight else None, train_total_loss=total,
                 lambda_max=config['lambda_max'], **{'lambda': weight}, train_sup_loss=supervised,
                 train_vat_loss=consistency if weight else None, emb_nd_norm_mean=norm,
                 probe_target='student' if weight else None, consistency_target='student' if weight else None,
                 dose=dose_rows, **counts)
    return train, response.end_epoch()


def _trajectory(config, device, sampler, stopped, epoch_limit, on_initialized, on_epoch,
                progress, *, calibration=None):
    """Shared train/replay loop. Return only the resident Fast model on CPU."""
    stopped.check()
    p.require(p.validate_config(config), 'Configuration differs from approved native A2 plus T2 settings')
    profile, seed = config['profile'], config['seed']
    key = p.native_key(profile, seed)
    historical = p.historical_epoch_rows(profile, seed)
    dataset = config['dataset']
    bundle = p.load_inputs(dataset)
    model = native_models.initialize(bundle, config, device)
    init_hash = baseline.state_digest(model.state_dict())
    p.require(init_hash == p.expected_init(profile, seed), f'Frozen initialization differs: {key}')
    p.require(sum(parameter.numel() for parameter in model.parameters()) == config['parameter_count'],
              'Model parameter count differs')
    optimizer = baseline.make_optimizer(model, config)
    shadows = native_models.Shadows(model, config)
    readouts = shadows.readouts(model)
    p.require(all(baseline.state_digest(estimator.state_dict()) == init_hash for estimator in readouts.values()),
              'Initial EMA state differs from model initialization')
    generator = p.native.order_generator(key)
    response = models.ResponseState(config, device)
    on_initialized(init_hash)
    step = 0
    order_hashes = []
    for epoch in range(1, epoch_limit + 1):
        sampler.check()
        stopped.check(force=True)
        progress.clear()
        progress.update(epoch=epoch, updates=0, optimizer_steps=step, exposure_rows=0)
        begun = time.perf_counter()
        expected = historical[epoch]
        train, diagnostics = training_epoch(key, epoch, step, bundle, model, optimizer, shadows, config, device,
                                            generator, response, expected[p.native.FAST]['row_order_hash'],
                                            stopped, progress, sampler)
        step = train['optimizer_steps']
        finite_state(model, optimizer, shadows)
        order_hashes.append(train['row_order_hash'])
        sampler.check()
        val_begun = time.perf_counter()
        evaluations = native_models.evaluate(readouts, dataset, epoch, bundle.val_x, bundle.val_y,
                                             config['eval_batch_size'], device)
        for name, metrics in evaluations.items():
            metrics['model_hash'] = baseline.state_digest(readouts[name].state_dict())
        row = dict(epoch=epoch, train=train, evaluations=evaluations,
                   evaluation_kernel=native_models.eval_kernel(dataset, epoch), diagnostics=diagnostics,
                   validation_seconds=time.perf_counter()-val_begun, resources=resources(device, sampler),
                   wall_seconds=time.perf_counter()-begun, test_access_count=0, saved_weights=0)
        # Publish before parity checks, so a failed epoch retains its raw
        # metrics and hashes for reviewer diagnosis. Completion is separate.
        on_epoch(row)
        verify_epoch_history(row, expected, full_recovery=config['t2_alpha'] == 0.)
        progress['validated'] = True
        stopped.check(force=True)
    p.require(step == epoch_limit * config['steps_per_epoch'], 'Trajectory update budget differs')
    if epoch_limit == 50:
        p.require(p.digest(order_hashes) == p.expected_order(profile, seed), 'Full row-order digest differs')
    if calibration is not None:
        calibration(bundle, model, optimizer, shadows, config, device, sampler, stopped)
    # Detach Fast in CPU RAM. The graph, optimizer, and two other models
    # leave scope. No selected weights ever enter a file or checkpoint.
    sampler.check()
    return shadows.fast.model.cpu()


def complete_screen_reference(track_root, profile, sign):
    arm = 'P_PLUS' if sign == 1 else 'P_MINUS'
    root = track_root / 'output/screen' / profile / arm / 's2022'
    receipts = sorted(root.glob('attempt*/complete.json'))
    p.require(len(receipts) == 1, 'Missing or duplicate selected screening trajectory')
    path = receipts[0]
    complete = p.read_json(path)
    manifest_path = path.parent / 'run_manifest.json'
    epochs_path = path.parent / 'epochs.jsonl'
    p.require(complete['complete'] and complete['manifest_sha256'] == p.sha_file(manifest_path)
              and complete['epochs_sha256'] == p.sha_file(epochs_path) and complete['epochs'] == 50,
              'Screen reference receipt differs')
    rows = [json.loads(line) for line in epochs_path.read_text().splitlines()]
    p.require(len(rows) == 50, 'Incomplete screen replay reference')
    return complete, rows


def verified_recovery_receipt(root, profile, sources):
    """Find and authenticate the unique current-source completion under the key lock."""
    from . import summarize

    source_hash = p.digest(sources)
    completed = []
    for attempt in attempt_paths(root):
        path = p._private_path(attempt / 'complete.json')
        if not path.exists():
            continue
        receipt = summarize.read_json(path)
        manifest_path = p._private_path(attempt / 'run_manifest.json')
        p.require(isinstance(receipt['sources'], dict) and receipt['source_hash'] == p.digest(receipt['sources'])
                  and receipt['manifest_sha256'] == p.sha_file(manifest_path), 'Malformed recovery source identity')
        manifest = summarize.read_json(manifest_path)
        p.require(manifest['source_hash'] == receipt['source_hash'] and manifest['sources'] == receipt['sources']
                  and manifest['attempt'] == receipt['attempt'] == str(attempt)
                  and manifest['profile'] == receipt['profile'] == profile
                  and manifest['seed'] == receipt['seed'] == 2022
                  and receipt['passed'] is True and receipt['complete'] is True
                  and not p._private_path(attempt / 'FAILED.json').exists(), 'Inconsistent completed recovery identity')
        if receipt['source_hash'] == source_hash:
            completed.append((attempt, receipt))
    p.require(len(completed) <= 1, 'Multiple same-source completed recovery attempts')
    if not completed:
        return None

    attempt, receipt = completed[0]
    p.require(not p._private_path(attempt / 'FAILED.json').exists(), 'Failed and complete recovery attempt')
    manifest_path = p._private_path(attempt / 'run_manifest.json')
    epochs_path = p._private_path(attempt / 'epochs.jsonl')
    p.require(receipt['manifest_sha256'] == p.sha_file(manifest_path)
              and receipt['epochs_sha256'] == p.sha_file(epochs_path), 'GPU recovery file hashes differ')
    manifest = summarize.read_json(manifest_path)
    config = p.make_config(profile, 2022, dict(t2_family='P', t2_variant='HIST', t2_sign=1, t2_alpha=0.))
    identity = dict(profile=profile, seed=2022, source_hash=source_hash, sources=sources,
                    config=config, config_hash=p.digest(config), attempt=str(attempt), runtime=p.runtime_identity(),
                    init_hash=p.expected_init(profile, 2022), split='validation', test_access_count=0, saved_weights=0)
    p.require(all(manifest[name] == value and receipt[name] == value for name, value in identity.items())
              and manifest['passed'] is False
              and all(receipt[name] == value for name, value in manifest.items() if name != 'passed'),
              'GPU recovery manifest identity differs')
    lease = receipt['lease']
    p.require(lease['track'] == p.TRACK_ID and lease['profile'] == profile
              and lease['lease_id'].startswith('l_T2_') and lease['gpu_idx'] in (0, 1)
              and lease['gpu_uuid'].startswith('GPU-') and 0 < lease['est_mib'] <= 9216
              and all(type(lease[name]) is int and lease[name] > 0 for name in
                      ('broker_pid', 'child_pid', 'broker_start_ticks', 'child_start_ticks')),
              'GPU recovery historical lease identity differs')
    p.require(receipt['passed'] is True and receipt['complete'] is True
              and receipt['epochs'] == 4 and receipt['e1_e4_exact'] is True
              and receipt['kernel']['passed'] is True and receipt['kernel']['profile'] == profile
              and receipt['kernel']['device'] == 'cuda:0'
              and receipt['calibration']['active_updates'] == 3
              and receipt['calibration']['batch_size'] == config['batch_size']
              and receipt['calibration']['evaluation_batch_size'] == config['eval_batch_size']
              and receipt['resources']['peak_process_mib'] > 0, 'GPU acceptance receipt differs')
    historical = p.historical_epoch_rows(profile, 2022)
    rows = [summarize.strict_json(line) for line in epochs_path.read_text().splitlines()]
    p.require([row['epoch'] for row in rows] == [1, 2, 3, 4], 'GPU A2 prefix geometry differs')
    for row in rows:
        geometry = row['train']
        p.require(row['test_access_count'] == row['saved_weights'] == 0
                  and set(row['evaluations']) == set(p.READOUTS)
                  and geometry['optimizer_steps'] == row['epoch'] * config['steps_per_epoch']
                  and geometry['updates'] == geometry['backward_calls'] == geometry['ema_fast_updates']
                  == geometry['ema_teacher_updates'] == config['steps_per_epoch']
                  and geometry['exposure_rows'] == config['train_rows'], 'GPU recovery epoch budget differs')
        for metrics in row['evaluations'].values():
            summarize.validate_metrics({name: value for name, value in metrics.items() if name != 'model_hash'})
        verify_epoch_history(row, historical[row['epoch']], full_recovery=True)
    anchor = p.preflight()['exp094_validation']['profiles'][profile][p.ANCHORS[profile]]
    p.require(receipt['e4_model_hash'] == rows[-1]['evaluations'][p.native.FAST]['model_hash']
              == anchor['e4_fast_seed2022']['model_hash']
              and receipt['row_order_prefix_digest'] == p.digest([row['train']['row_order_hash'] for row in rows])
              and receipt['selected'] == {role: selected_endpoint(rows, role) for role in p.READOUTS},
              'GPU recovery endpoint identity differs')
    return receipt


def check_parity_gate(track_root, sources):
    from . import summarize

    source_hash = p.digest(sources)
    for name in ('cpu', *p.PROFILES):
        receipt = summarize.read_json(p._private_path(track_root / 'output/checks' / f'{name}.json'))
        p.require(receipt['passed'] and receipt['profile'] == name and receipt['source_hash'] == source_hash
                  and receipt['test_access_count'] == 0 and receipt['saved_weights'] == 0,
                  f'Missing or stale passed {name} acceptance receipt')
        if name == 'cpu':
            p.require(receipt['operations']['passed'], 'CPU operation acceptance differs')
            for profile in p.PROFILES:
                for seed in p.SEEDS:
                    identity = receipt['identity'][profile][str(seed)]
                    p.require(identity['init_hash'] == p.expected_init(profile, seed)
                              and identity['row_order_digest'] == p.expected_order(profile, seed)
                              and identity['state_mode_rng_unchanged'], 'CPU identity acceptance differs')
            continue
        with locked_attempt_root(track_root, 'checks/recovery', name, 'A2_OFF', 2022) as root:
            verified = verified_recovery_receipt(root, name, sources)
            p.require(verified is not None and receipt == verified, 'GPU acceptance receipt differs')


def run_validation(args):
    from . import summarize

    track_root = p.validate_track_root(args.track_root)
    stopped = StopControl(track_root)
    stopped.install()
    stopped.check()
    p.require(not (track_root / 'FREEZE.json').exists(), 'Validation is already frozen')
    # All input/roster/receipt checks precede CUDA initialization.
    sources = p.verify_sources(track_root)
    source_hash = p.digest(sources)
    check_parity_gate(track_root, summarize.parity_sources(track_root, sources))
    settings = summarize.resolve_config(track_root, args.phase, args.profile, args.arm, args.seed, stage=args.stage)
    stage_approval_sha = p.APPROVAL_SHA if args.stage == '2A' else summarize.stage2b_approval(track_root)
    config = p.make_config(args.profile, args.seed, settings)
    p.require(config['t2_alpha'] == .5, 'Training arms require the registered nonzero alpha')
    lease = p.guard_lease(args.profile)
    screen = None
    if args.phase == 'formal' and args.arm == 'P' and args.seed == 2022:
        screen = complete_screen_reference(track_root, args.profile, config['t2_sign'])
        p.require(screen[0]['config_hash'] == p.digest(config) and screen[0]['source_hash'] == source_hash,
                  'Formal 2022 differs from selected screening configuration or source')
    with attempt_directory(track_root, args.phase, args.profile, args.arm, args.seed) as output:
        rows = []
        progress = {}
        started = time.perf_counter()
        sampler = None
        manifest = dict(study_id=p.STUDY_ID, track_id=p.TRACK_ID, protocol_version=p.PROTOCOL_VERSION,
                        phase=args.phase, stage=args.stage, stage_approval_sha256=stage_approval_sha,
                        profile=args.profile, arm=args.arm, seed=args.seed,
                        key=[args.profile, args.arm, args.seed], dataset=config['dataset'], config=config,
                        config_hash=p.digest(config), sources=sources, source_hash=source_hash,
                        data_hash=p.DATA_HASH[config['dataset']], data_receipt=p.preflight()['datasets'][config['dataset']],
                        git_head=p.HEAD, design_sha256=p.DESIGN_SHA, preflight_sha256=p.PREFLIGHT_SHA,
                        runtime=p.runtime_identity(), lease=lease, attempt=str(output), pid=os.getpid(),
                        split='validation', test_access_count=0, saved_weights=0)
        manifest['trajectory_id'] = p.digest({name: manifest[name] for name in
            ('key', 'phase', 'config_hash', 'source_hash', 'data_hash')})
        p.write_json(output / 'run_manifest.json', manifest)
        try:
            # Guard again immediately before touching CUDA, in case a stop
            # or broker state change occurred during manifest preparation.
            stopped.check()
            device = p.device_for_lease(args.profile)
            with ProcessMemory(lease) as sampler:
                torch.cuda.reset_peak_memory_stats(device)

                def initialized(init_hash):
                    manifest['init_hash'] = init_hash
                    manifest['data_root'] = str(p.INPUT_ROOT)
                    manifest['readouts'] = list(p.READOUTS)
                    p.write_json(output / 'run_manifest.json', manifest)
                    log_line(output, dict(event='initialized', key=manifest['key'], lease_id=lease['lease_id']))

                def record(row):
                    rows.append(row)
                    append_epoch(output, rows)
                    log_line(output, dict(event='epoch', epoch=row['epoch'], key=manifest['key'],
                                          optimizer_steps=row['train']['optimizer_steps'], resources=row['resources'],
                                          wall_seconds=row['wall_seconds']))
                    if screen is not None:
                        verify_replay_epoch(row, screen[1][row['epoch']-1])

                fast = _trajectory(config, device, sampler, stopped, 50, initialized, record, progress)
                del fast
                torch.cuda.synchronize(device)
                stopped.check(force=True)
                selected = {role: selected_endpoint(rows, role) for role in p.READOUTS}
                if screen is not None:
                    p.require(selected == screen[0]['selected'], 'Formal seed 2022 differs from screening selected states')
                memory = sampler.records()
                p.require(memory['peak_process_mib'] is not None and memory['peak_process_mib'] > 0,
                          'No successful full-process GPU memory observation')
                complete = dict(manifest, complete=True, epochs=len(rows), selected=selected,
                                row_order_digest=p.digest([row['train']['row_order_hash'] for row in rows]),
                                optimizer_steps=rows[-1]['train']['optimizer_steps'], wall_seconds=time.perf_counter()-started,
                                manifest_sha256=p.sha_file(output / 'run_manifest.json'),
                                epochs_sha256=p.sha_file(output / 'epochs.jsonl'), resources=memory,
                                screen_replay_verified=screen is not None)
            p.guard_lease(args.profile)
            memory = sampler.records()
            complete['resources'] = memory
            stopped.check(force=True)
            p.write_json(output / 'complete.json', complete)
            try:
                log_line(output, dict(event='complete', key=manifest['key'], epochs=len(rows), resources=memory))
            except OSError:
                # A committed receipt remains authoritative if the final
                # progress stream disappears after the atomic publication.
                pass
        except BaseException as exc:
            failure = dict(key=manifest['key'], phase=args.phase, stage=args.stage, complete=False,
                           exception=type(exc).__name__, reason=str(exc), signal=stopped.signal,
                           epochs_logged=len(rows), epochs_completed=validated_count(rows, progress),
                           partial=progress, wall_seconds=time.perf_counter()-started,
                           split='validation', test_access_count=0, saved_weights=0,
                           lease_id=lease['lease_id'], traceback=traceback.format_exc())
            if sampler is not None:
                failure['resources'] = sampler.records(require_live=False)
            p.write_json(output / 'FAILED.json', failure)
            log_line(output, dict(event='failed', **failure))
            raise
    return 0


def replay(track_root, config, expected_epochs, endpoint):
    """Replay the approved selected prefix and return its verified Fast CPU model.

    The caller authenticates the freeze/authorization and original receipt
    hashes before calling this function. This function opens only Train/Val.
    """
    track_root = p.validate_track_root(track_root)
    stopped = StopControl(track_root)
    previous_handlers = stopped.install()
    try:
        return _replay(track_root, config, expected_epochs, endpoint, stopped)
    finally:
        stopped.restore(previous_handlers)
        if stopped.signal is not None:
            raise Stopped(str(stopped.signal))


def _replay(track_root, config, expected_epochs, endpoint, stopped):
    stopped.check()
    p.verify_sources(track_root)
    p.require(p.validate_config(config) and config['t2_alpha'] == .5, 'Invalid replay configuration')
    epoch_limit = endpoint['selected_epoch']
    p.require(endpoint['readout'] == p.native.FAST and type(epoch_limit) is int and 1 <= epoch_limit <= 50
              and len(expected_epochs) >= epoch_limit, 'Invalid selected replay prefix')
    prefix = expected_epochs[:epoch_limit]
    p.require([row['epoch'] for row in prefix] == list(range(1, epoch_limit + 1))
              and p.digest([row['train']['row_order_hash'] for row in prefix]) == endpoint['selected_prefix_digest'],
              'Replay prefix identity differs')
    p.require(selected_endpoint(prefix, p.native.FAST) == endpoint, 'Selected point differs from expected prefix')
    lease = p.guard_lease('EVAL')
    device = p.device_for_lease('EVAL')
    progress = {}
    verified = []
    with ProcessMemory(lease) as sampler:
        def record(row):
            verify_replay_epoch(row, prefix[row['epoch'] - 1])
            verified.append(row['epoch'])
            print(json.dumps(dict(event='replay_epoch', profile=config['profile'], seed=config['seed'],
                                  epoch=row['epoch'], resources=row['resources'])), flush=True)
        fast = _trajectory(config, device, sampler, stopped, epoch_limit, lambda _: None, record, progress)
    p.require(len(verified) == epoch_limit and baseline.state_digest(fast.state_dict()) == endpoint['selected_model_hash'],
              'Replayed Fast state hash differs')
    p.guard_lease('EVAL')
    torch.cuda.empty_cache()
    stopped.check(force=True)
    return fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track-root', type=Path, required=True)
    parser.add_argument('--phase', choices=('screen', 'formal'), required=True)
    parser.add_argument('--profile', choices=p.PROFILES, required=True)
    parser.add_argument('--arm', choices=('P_PLUS', 'P_MINUS', 'P', 'C', 'CURRENT', 'SHUFFLE', 'POOL'), required=True)
    parser.add_argument('--seed', type=int, choices=p.SEEDS, required=True)
    parser.add_argument('--stage', choices=('2A', '2B'), default='2A')
    return run_validation(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
