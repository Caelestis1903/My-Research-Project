"""One brokered, Validation-only T4 trajectory or verified deterministic replay."""
import argparse
import csv
import fcntl
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time

import numpy as np
import torch

from . import provenance as q
from .provenance import p, native, worker, baseline


@cache
def historical_epochs():
    path = q.W / 'research_report/26-12-20/tables/validation_epochs.csv'
    pin = q.preflight()['exp094_validation']['historic_tables_sha256_checked'][path.name]
    q.require(q.sha_file(path) == pin['sha256'], 'Historical Validation curve differs')
    references = {}
    count = 0
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            count += 1
            if (row['profile'] not in q.PROFILES or row['arm_variant'] != q.REGISTRY['profiles'][row['profile']]
                    or row['readout'] != p.FAST or int(row['epoch']) > 3):
                continue
            key = row['profile'], int(row['seed']), int(row['epoch'])
            q.require(key not in references and row['split'] == 'validation' and row['test_access_count'] == '0',
                      f'Invalid historical warmup reference: {key}')
            references[key] = row
    q.require(count == pin['rows'] and len(references) == len(q.PROFILES) * len(q.SEEDS) * 3,
              'Incomplete warmup reference table')
    return references


def check_warmup(cfg, epoch, train, evaluations):
    expected = historical_epochs()[cfg['profile'], cfg['seed'], epoch]
    observed = evaluations[p.FAST]
    q.require(train['row_order_hash'] == expected['row_order_hash']
              and train['optimizer_steps'] == int(expected['optimizer_steps'])
              and train['train_supervised_loss'] == float(expected['train_supervised_loss'])
              and observed['model_hash'] == expected['model_hash']
              and native.eval_kernel(cfg['dataset'], epoch) == expected['evaluation_kernel']
              and all(value == float(expected[name]) for name, value in observed.items() if name != 'model_hash'),
              f'Native EXP094 A2 warmup parity differs at E{epoch}')
    result = {'passed': True, 'model_hash': expected['model_hash'], 'table_source': 'validation_epochs.csv'}
    if cfg['dataset'] == p.KUAI and epoch in (1, 3):
        wd = p.r10.wd_reference()['references'][p.r5.WD][str(cfg['seed'])]
        reference = p.r5.fixed1_epoch_reference(wd, epoch)
        init_hash = q.expected_identity(cfg)['init_hash']
        proof = worker.epoch_parity(reference, init_hash, train, evaluations, wd['row_order_hashes'][epoch - 1])
        p.r5.verify_fixed1_parity(wd, proof,
                                  {name: dict(metrics, init_hash=init_hash, row_order_hash=train['row_order_hash'])
                                   for name, metrics in evaluations.items()}, train, epoch)
        result['wd_parity'] = proof
    return result


def state_hash(model):
    return baseline.state_digest({name: value.detach().cpu().contiguous()
                                  for name, value in model.state_dict().items()})


def row_hash(rows):
    return hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()


def _write_length_epoch(attempt, cfg, epoch, lengths, windows):
    """One epoch's FP32 scalar stream, published before its authenticating receipt."""
    values = np.ascontiguousarray(lengths, dtype='<f4')
    q.require(values.shape == (cfg['train_rows'],) and np.isfinite(values).all() and (values >= 0).all(),
              'Invalid source perturbation length stream')
    filename = f'lengths_{epoch:03d}.f32'
    target = attempt / filename
    q.require(not target.exists(), 'Length epoch already exists')
    chunks = []
    whole = hashlib.sha256()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=attempt, prefix='.' + filename + '.', delete=False) as stream:
            tmp = Path(stream.name)
            for batch, (start, n, order_hash) in enumerate(windows, 1):
                raw = memoryview(values[start:start + n]).cast('B')
                whole.update(raw)
                stream.write(raw)
                chunks.append(dict(batch=batch, step=(epoch - 1) * cfg['steps_per_epoch'] + batch,
                                   offset_rows=start, rows=n, row_order_hash=order_hash,
                                   sha256=hashlib.sha256(raw).hexdigest()))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return dict(file=filename, dtype='float32-le', epoch=epoch, count=len(values),
                config_hash=q.digest(cfg), sha256=whole.hexdigest(), chunks=chunks)


def _check_length_metadata(attempt, cfg, epoch, meta):
    q.require(meta['file'] == f'lengths_{epoch:03d}.f32' and meta['dtype'] == 'float32-le'
              and meta['epoch'] == epoch and meta['count'] == cfg['train_rows']
              and meta['config_hash'] == q.digest(cfg), 'Length stream identity differs')
    path = attempt / meta['file']
    q.require(path.is_file() and not path.is_symlink() and path.stat().st_size == 4 * cfg['train_rows'],
              'Length stream path or size differs')
    chunks = meta['chunks']
    q.require(len(chunks) == cfg['steps_per_epoch'], 'Length stream step coverage differs')
    offset = 0
    for batch, chunk in enumerate(chunks, 1):
        n = min(cfg['batch_size'], cfg['train_rows'] - offset)
        q.require(chunk['batch'] == batch and chunk['step'] == (epoch - 1) * cfg['steps_per_epoch'] + batch
                  and chunk['offset_rows'] == offset and chunk['rows'] == n
                  and len(chunk['row_order_hash']) == len(chunk['sha256']) == 64,
                  'Length stream chunk geometry differs')
        offset += n
    q.require(offset == cfg['train_rows'], 'Length stream row coverage differs')
    return path


class LengthReader:
    """Authenticate and deliver only the current chronological chunk."""
    def __init__(self, attempt, cfg, epoch, meta):
        self.path = _check_length_metadata(attempt, cfg, epoch, meta)
        self.meta = meta
        self.stream = self.path.open('rb')
        self.index = 0
        self.whole = hashlib.sha256()

    def read(self, batch, step, order_hash, n):
        q.require(self.index < len(self.meta['chunks']), 'Length stream exhausted')
        chunk = self.meta['chunks'][self.index]
        q.require(chunk['batch'] == batch and chunk['step'] == step and chunk['rows'] == n
                  and chunk['row_order_hash'] == order_hash, 'Current source length chunk order differs')
        raw = self.stream.read(4 * n)
        self.whole.update(raw)
        q.require(len(raw) == 4 * n and hashlib.sha256(raw).hexdigest() == chunk['sha256'],
                  'Source length chunk digest differs')
        values = np.frombuffer(raw, dtype='<f4').copy()
        q.require(np.isfinite(values).all() and (values >= 0).all(), 'Nonfinite or negative source length')
        self.index += 1
        return values

    def finish(self):
        q.require(self.index == len(self.meta['chunks']) and not self.stream.read(1)
                  and self.whole.hexdigest() == self.meta['sha256'], 'Length stream completion differs')

    def close(self):
        self.stream.close()


def verify_length_file(attempt, cfg, epoch, meta, verify_content):
    _check_length_metadata(attempt, cfg, epoch, meta)
    if not verify_content:
        return
    reader = LengthReader(attempt, cfg, epoch, meta)
    try:
        for chunk in meta['chunks']:
            reader.read(chunk['batch'], chunk['step'], chunk['row_order_hash'], chunk['rows'])
        reader.finish()
    finally:
        reader.close()


class ResidencyMonitor:
    """Sample the actual leased process rather than allocator-only estimates."""
    def __init__(self, lease):
        self.lease = lease
        self.peak_mib = 0.
        self.last_mib = None
        self.samples = 0
        self.errors = []
        self.done = threading.Event()
        self.thread = None
        self.mutex = threading.Lock()

    def sample(self):
        # Invoked only by a process that already authenticated its active GPU lease.
        with self.mutex:
            try:
                output = subprocess.check_output(
                    ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                     '--format=csv,noheader,nounits'], text=True, timeout=10)
                values = []
                for line in output.splitlines():
                    pid, uuid, mib = [field.strip() for field in line.split(',')]
                    if pid == str(os.getpid()) and uuid == self.lease['gpu_uuid']:
                        values.append(float(mib))
                q.require(bool(values) and all(math.isfinite(x) and x >= 0 for x in values),
                          'Leased CUDA process residency unavailable')
                self.last_mib = sum(values)
                self.peak_mib = max(self.peak_mib, self.last_mib)
                self.samples += 1
            except (OSError, subprocess.SubprocessError, ValueError, AssertionError, RuntimeError) as exc:
                if len(self.errors) < 20:
                    self.errors.append(str(exc))

    def start(self):
        deadline = time.monotonic() + 5.
        while not self.samples and time.monotonic() < deadline:
            self.sample()
            if not self.samples:
                time.sleep(.1)
        q.require(self.samples > 0, 'No initial real process residency sample')

        def loop():
            while not self.done.wait(5.):
                self.sample()

        self.thread = threading.Thread(target=loop, name='t4-process-residency', daemon=True)
        self.thread.start()

    def records(self):
        with self.mutex:
            return dict(process_peak_mib=self.peak_mib, process_current_mib=self.last_mib,
                        process_residency_samples=self.samples, process_residency_errors=list(self.errors),
                        process_residency_sample_interval_seconds=5.)

    def close(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join()


def check_stopped(stopped):
    reason = stopped() or q.stop_marker()
    q.require(not reason, f'Stop requested: {reason}')


def active_epoch(cfg, epoch, bundle, model, optimizer, shadows, device, generator, history,
                 stopped, *, attempt=None, source=None, on_allocated=None):
    from . import models
    from .diagnostics import Diagnostics

    started = time.perf_counter()
    key = q.native_key(cfg['profile'], cfg['seed'])
    order = p.epoch_order(key, epoch, bundle, generator)
    order_hash = p.r7.ordered_row_hash(cfg['dataset'], order, bundle)
    if cfg['dataset'] == p.KUAI:
        expected = p.r10.wd_reference()['references'][p.r5.WD][str(cfg['seed'])]['row_order_hashes'][epoch - 1]
        q.require(order_hash == expected, f'KuaiRand E{epoch} order differs')
    record_lengths = attempt is not None and cfg['t4_arm'] in q.LENGTH_SOURCES
    # A single scalar per Train row is accumulated in batch traversal order.
    # Copy once at the epoch boundary to avoid a per-minibatch GPU sync.
    lengths = torch.empty(cfg['train_rows'], device=device, dtype=torch.float32) if record_lengths else None
    ordered_rows = bundle.train_row_ids[order] if record_lengths or source is not None else None
    windows = []
    reader = None
    consumed = None
    diagnostics = Diagnostics(cfg, device)
    model.train()
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    step = (epoch - 1) * cfg['steps_per_epoch']
    seen = 0
    try:
        if source is not None:
            source_attempt, source_receipt = source
            source_row = read_epoch(source_attempt, source_receipt, epoch)
            q.require(source_row['train']['row_order_hash'] == order_hash, 'Length source full epoch row order differs')
            reader = LengthReader(source_attempt, source_receipt['config'], epoch, source_row['lengths'])
        for batch, offset in enumerate(range(0, len(order), cfg['batch_size']), 1):
            q.require(not stopped(), 'Stop requested during training')
            if batch % 32 == 1:
                check_stopped(stopped)
            window = order[offset:offset + cfg['batch_size']]
            rows = len(window)
            x = torch.as_tensor(bundle.train_x[window], device=device)
            y = torch.as_tensor(bundle.train_y[window], device=device)
            masks = native.membership(x[:, -1])
            step += 1
            match_hash = row_hash(ordered_rows[offset:offset + rows]) if ordered_rows is not None else None
            length = None
            if reader is not None:
                length = torch.as_tensor(reader.read(batch, step, match_hash, rows), device=device)
            optimizer.zero_grad(set_to_none=True)
            terms = models.prepare(model, shadows, cfg, x, y, masks, epoch, step, batch,
                                   history, diagnostics, length=length)
            terms.total.backward()
            optimizer.step()
            shadows.update()
            terms.commit()
            with torch.no_grad():
                sums[0].add_(terms.supervised, alpha=rows)
                sums[1].add_(terms.consistency, alpha=rows)
                sums[2].add_(terms.total, alpha=rows)
                sums[3].add_(terms.embedding_norm.sum(dtype=torch.float64))
                if record_lengths:
                    lengths[offset:offset + rows].copy_(terms.native_lengths)
                    windows.append((offset, rows, match_hash))
            seen += rows
            del terms, x, y, masks, length
            if batch == 1 and on_allocated is not None:
                on_allocated()
        if reader is not None:
            reader.finish()
            consumed = dict(source_trajectory_id=source_receipt['trajectory_id'],
                            source_epoch_sha256=source_receipt['epoch_sha256'][str(epoch)],
                            source_file_sha256=source_row['lengths']['sha256'],
                            source_config_hash=source_row['lengths']['config_hash'],
                            chunks=reader.index, rows=seen)
        values = sums.cpu().tolist()
        q.require(seen == cfg['train_rows'] and rows == cfg['tail_rows']
                  and batch == cfg['steps_per_epoch'] and step == epoch * batch
                  and all(math.isfinite(value) for value in values), f'Invalid E{epoch} training budget or loss')
        length_meta = _write_length_epoch(attempt, cfg, epoch, lengths.cpu().numpy(), windows) if record_lengths else None
        train_seconds = time.perf_counter() - started
        diag_start = time.perf_counter()
        measured = diagnostics.records()
        diag_seconds = time.perf_counter() - diag_start
    finally:
        if reader is not None:
            reader.close()
    supervised, consistency, total, norm = (value / seen for value in values)
    train = dict(train_seconds=train_seconds, updates=batch, optimizer_steps=step,
                 backward_calls=batch, ema_updates=batch, ema_fast_updates=batch, ema_teacher_updates=batch,
                 exposure_rows=seen, covered_rows=seen, row_order_hash=order_hash,
                 train_supervised_loss=supervised, train_consistency_loss=consistency, train_total_loss=total,
                 lambda_max=cfg['lambda_max'], **{'lambda': native.consistency_weight(cfg, epoch)},
                 train_sup_loss=supervised, train_vat_loss=consistency, emb_nd_norm_mean=norm,
                 probe_target='student', consistency_target='student', **worker.count_forwards(cfg, batch, seen, True))
    work = measured['work']
    train.update(autograd_grad_calls=work['probe_vjps'] + work['source_vjps'],
                 source_vjps=work['source_vjps'], fast_lookups=work['fast_lookups'],
                 post_lookups=work['post_lookups'])
    return train, measured, length_meta, consumed, diag_seconds


def read_epoch(attempt, receipt, epoch):
    path = attempt / f'epoch_{epoch:03d}.json'
    q.require(q.sha_file(path) == receipt['epoch_sha256'][str(epoch)], f'Changed E{epoch} receipt')
    return q.read_json(path)


def endpoint(row):
    metrics = row['evaluations'][p.FAST]
    return dict(readout=p.FAST, selected_epoch=row['epoch'], selected_model_hash=metrics['model_hash'],
                component_hashes=[metrics['model_hash']], component_roles=[p.FAST],
                metrics={name: value for name, value in metrics.items() if name != 'model_hash'},
                row_order_prefix_digest=row['row_order_prefix_digest'], history_hash=row['history_hash'],
                evaluation_kernel=row['evaluation_kernel'])


def identity(cfg, source=None):
    expected = q.expected_identity(cfg)
    runtime = q.runtime_identity()
    base = dict(study_id=q.STUDY_ID, track_id=q.TRACK_ID, protocol_version=q.PROTOCOL_VERSION,
                key=list(q.key_id(cfg)), profile=cfg['profile'], arm_variant=q.arm_id(cfg), seed=cfg['seed'],
                dataset=cfg['dataset'], split='validation', config_hash=q.digest(cfg),
                source_hash=q.digest(q.verify_sources()), runtime_hash=q.digest(runtime),
                init_hash=expected['init_hash'], data_hash=p.DATA_HASH[cfg['dataset']],
                expected_row_order_digest=expected['row_order_digest'], saved_weights=0, test_access_count=0)
    if cfg['t4_arm'] == 'L':
        q.require(source is not None, 'L needs a complete source trajectory')
        source_attempt, source_receipt = source
        base.update(length_source_trajectory_id=source_receipt['trajectory_id'],
                    length_source_receipt_sha256=q.sha_file(source_attempt / 'validation_frozen.json'))
    return dict(base, trajectory_id=q.digest(base))


def _promoted(attempt, receipt):
    if receipt['phase'] == 'formal':
        return True
    marker = attempt / 'promotion_formal.json'
    if not marker.is_file():
        return False
    return q.read_json(marker) == promotion_record(attempt, receipt)


def promotion_record(attempt, receipt):
    return dict(trajectory_id=receipt['trajectory_id'], key=receipt['key'], promoted_to='formal',
                original_phase='screen', validation_receipt_sha256=q.sha_file(attempt / 'validation_frozen.json'),
                test_access_count=0, saved_weights=0)


def source_for(output, cfg):
    if cfg['t4_arm'] != 'L':
        return None
    source_cfg = q.config(cfg['profile'], cfg['t4_source'], cfg['seed'])
    source = find_complete(output, source_cfg, verify_lengths=False)
    q.require(source is not None and _promoted(*source), 'Missing authenticated formal length source')
    return source


def _metrics_check(cfg, observed):
    required = {'macro_auc', 'macro_logloss'} | {f'{cell}_{metric}' for cell in p.CELLS
                                                for metric in ('auc', 'logloss', 'n', 'negative', 'positives')}
    q.require(required <= set(observed) and len(observed.get('model_hash', '')) == 64
              and all(isinstance(v, (float, int, np.integer, np.floating)) and math.isfinite(v)
                                                for k, v in observed.items() if k != 'model_hash'),
              'Missing or non-finite Validation metrics')
    for metric in ('auc', 'logloss'):
        mean = math.fsum(observed[f'{cell}_{metric}'] for cell in p.CELLS) / len(p.CELLS)
        q.require(math.isclose(observed[f'macro_{metric}'], mean, rel_tol=1e-12, abs_tol=1e-12),
                  f'Validation Macro {metric} differs from six-cell average')
    by_domain = q.preflight()['load_inputs']['datasets'][cfg['dataset']]['validation_by_domain']
    for domain in by_domain:
        for task in range(2):
            cell = f"d{domain['domain']}t{task}"
            q.require(observed[f'{cell}_n'] == domain['n']
                      and observed[f'{cell}_positives'] == domain['positives'][task]
                      and observed[f'{cell}_negative'] == domain['n'] - domain['positives'][task],
                      f'Validation six-cell support differs: {cell}')


def verify_complete(attempt, receipt, cfg=None, *, verify_lengths=True):
    attempt = Path(attempt)
    cfg = receipt['config'] if cfg is None else cfg
    q.require(cfg == q.config(cfg['profile'], cfg['t4_arm'], cfg['seed'], cfg['t4_source']), 'Unregistered receipt config')
    output = attempt.parents[4]
    q.require(attempt.parent == q.run_root(output, cfg) and attempt.resolve() == attempt,
              'Trajectory attempt path differs')
    complete_path = attempt / 'validation_frozen.json'
    if complete_path.exists():
        q.require(q.read_json(complete_path) == receipt, 'Completion receipt differs from on-disk record')
    source = source_for(output, cfg)
    expected = identity(cfg, source)
    q.require(receipt['complete'] is True and receipt['epochs'] == 50 and receipt['config'] == cfg
              and receipt['phase'] in ('formal', 'screen') and receipt['attempt'] == str(attempt)
              and all(receipt.get(k) == v for k, v in expected.items())
              and receipt['optimizer_steps'] == cfg['expected_updates']
              and receipt['row_order_digest'] == expected['expected_row_order_digest'], 'Completed trajectory identity differs')
    if receipt['phase'] == 'screen':
        q.require(cfg['seed'] == 2022 and cfg['t4_arm'] in q.REGISTRY['screen_order'], 'Unregistered screening receipt')
    manifest_path = attempt / 'run_manifest.json'
    q.require(q.sha_file(manifest_path) == receipt['manifest_sha256'], 'Trajectory manifest digest differs')
    manifest = q.read_json(manifest_path)
    q.require(all(manifest.get(k) == v for k, v in expected.items()) and manifest['config'] == cfg
              and manifest['phase'] == receipt['phase'] and manifest['attempt'] == str(attempt)
              and q.digest(manifest['local_sources']) == receipt['source_hash']
              and q.digest(manifest['runtime']) == receipt['runtime_hash'], 'Trajectory manifest identity differs')
    q.require(set(receipt['epoch_sha256']) == {str(epoch) for epoch in q.EPOCHS}, 'Incomplete immutable epoch set')
    orders = []
    best = None
    wd_parity = {}
    previous_history = None
    for epoch in q.EPOCHS:
        row = read_epoch(attempt, receipt, epoch)
        train = row['train']
        q.require(all(row.get(k) == v for k, v in expected.items()) and row['epoch'] == epoch
                  and row['evaluation_kernel'] == native.eval_kernel(cfg['dataset'], epoch)
                  and train['optimizer_steps'] == epoch * cfg['steps_per_epoch']
                  and row['tail_rows'] == cfg['tail_rows']
                  and train['exposure_rows'] == cfg['train_rows']
                  and all(train[name] == cfg['steps_per_epoch'] for name in
                          ('updates', 'backward_calls', 'ema_updates', 'ema_fast_updates', 'ema_teacher_updates')),
                  f'Invalid E{epoch} identity or update budget')
        orders.append(train['row_order_hash'])
        q.require(row['row_order_prefix_digest'] == q.digest(orders) and len(row['history_hash']) == 64
                  and (previous_history is None or row['history_before_hash'] == previous_history),
                  f'E{epoch} order prefix or history chain differs')
        previous_history = row['history_hash']
        _metrics_check(cfg, row['evaluations'][p.FAST])
        if epoch <= 3:
            q.require(row['history_hash'] == row['history_before_hash'], 'History changed during clean warmup')
            warmup = check_warmup(cfg, epoch, train, row['evaluations'])
            q.require(warmup == row['warmup_parity'], 'Warmup parity receipt differs')
            if 'wd_parity' in warmup:
                wd_parity[str(epoch)] = warmup['wd_parity']
        if epoch > 3 and cfg['t4_arm'] in q.LENGTH_SOURCES:
            verify_length_file(attempt, cfg, epoch, row['lengths'], verify_lengths)
        else:
            q.require(row['lengths'] is None, 'Unexpected length source payload')
        if epoch > 3:
            work = row['diagnostics']['work']
            q.require(work['updates'] == work['probe_vjps'] == work['fast_lookups'] == cfg['steps_per_epoch']
                      and work['rows'] == cfg['train_rows'] and work['source_vjps'] == 30
                      and work['teacher_forwards'] == 0 and work['post_lookups'] ==
                      (5 if (cfg['t4_arm'].startswith('B') or
                             cfg['t4_arm'] == 'L' and cfg['t4_source'].startswith('B')) else 0),
                      'Diagnostic operation counts differ from the registered history clock')
        if epoch > 3 and source is not None:
            source_attempt, source_receipt = source
            source_row = read_epoch(source_attempt, source_receipt, epoch)
            consumed = dict(source_trajectory_id=source_receipt['trajectory_id'],
                            source_epoch_sha256=source_receipt['epoch_sha256'][str(epoch)],
                            source_file_sha256=source_row['lengths']['sha256'],
                            source_config_hash=source_row['lengths']['config_hash'],
                            chunks=cfg['steps_per_epoch'], rows=cfg['train_rows'])
            q.require(row['length_input'] == consumed, 'Length source consumption receipt differs')
        else:
            q.require(row['length_input'] is None, 'Unexpected external length source')
        candidate = endpoint(row)
        if best is None or candidate['metrics']['macro_auc'] > best['metrics']['macro_auc']:
            best = candidate
    q.require(receipt['row_order_digest'] == q.digest(orders) and receipt['selected'] == {p.FAST: best}
              and receipt['wd_parity'] == wd_parity and receipt['history_hash'] == previous_history,
              'Final trajectory order, selected endpoint or history chain differs')
    return receipt


def find_complete(output, cfg, *, verify_lengths=True):
    """Find an already authenticated run with the exact current training identity."""
    root = q.run_root(output, cfg)
    if not root.is_dir():
        return None
    expected = identity(cfg, source_for(output, cfg))
    found = None
    for attempt in sorted(root.glob('attempt*'), key=lambda path: int(path.name.removeprefix('attempt'))):
        path = attempt / 'validation_frozen.json'
        if not path.is_file():
            continue
        receipt = q.read_json(path)
        if receipt.get('trajectory_id') != expected['trajectory_id']:
            continue
        verify_complete(attempt, receipt, cfg, verify_lengths=verify_lengths)
        if found is not None:
            q.require(found[1]['selected'] == receipt['selected'], 'Duplicate completed keys disagree')
            for epoch in q.EPOCHS:
                current = read_epoch(attempt, receipt, epoch)
                prior = read_epoch(*found, epoch)
                q.require(all(current[field] == prior[field] for field in
                              ('evaluations', 'history_hash', 'row_order_prefix_digest', 'lengths', 'length_input')),
                          'Duplicate completed keys disagree at an intermediate epoch')
        else:
            found = attempt, receipt
    return found


def _run_trajectory(cfg, lease, stopped, *, attempt=None, phase=None, execution_round=None, replay_ref=None):
    from .history import History

    before = time.perf_counter()
    worker_started_epoch = time.time()
    check_stopped(stopped)
    source = source_for(attempt.parents[4] if attempt is not None else Path(replay_ref['attempt']).parents[4], cfg)
    ident = identity(cfg, source)
    sources = q.verify_sources()
    runtime = q.runtime_identity()
    bundle = p.load_inputs(cfg['dataset'])
    q.require(bundle.data_hash == ident['data_hash'] and len(bundle.train_x) == cfg['train_rows'],
              'Authenticated Train/Validation input identity differs')
    device = q.verify_device(lease)
    model = native.initialize(bundle, cfg, device)
    q.require(state_hash(model) == ident['init_hash'], 'Native fixed1 initialized state differs')
    optimizer = baseline.make_optimizer(model, cfg)
    shadows = native.Shadows(model, cfg)
    readouts = shadows.readouts(model)
    q.require(all(state_hash(estimator) == ident['init_hash'] for estimator in readouts.values()),
              'Initial shadow state differs')
    history = History(cfg, device, bundle)
    generator = p.order_generator(q.native_key(cfg['profile'], cfg['seed']))
    monitor = ResidencyMonitor(lease)
    if attempt is not None:
        manifest = dict(ident, config=cfg, local_sources=sources, runtime=runtime, attempt=str(attempt),
                        phase=phase, execution_round_id=execution_round, pid=os.getpid(), gpu_uuid=lease['gpu_uuid'],
                        gpu_lease_id=lease['lease_id'], data_root=str(p.INPUT_ROOT),
                        lease_acquired_epoch=lease['acquired_epoch'], lease_acquired_at=lease['acquired_at'],
                        lease_est_mib=lease['est_mib'], worker_started_epoch=worker_started_epoch,
                        parameter_count=cfg['parameter_count'], data_receipt=p.DATA_PINS[cfg['dataset']],
                        readouts=[p.FAST], torch=runtime['torch'], cuda=runtime['cuda'])
        q.atomic_json(attempt / 'run_manifest.json', manifest)

    def allocated():
        torch.cuda.synchronize(device)
        monitor.sample()
        if attempt is not None:
            q.atomic_json(attempt / f'allocated_e{epoch:02d}.json', dict(ident, epoch=epoch, gpu_lease_id=lease['lease_id'],
                                                                       **worker.resources(device), **monitor.records()))

    best = None
    order_hashes = []
    wd_parity = {}
    epoch_hashes = {}
    step = 0
    estimators = None
    limit = 50 if replay_ref is None else replay_ref['selected'][p.FAST]['selected_epoch']
    history_hash = history.digest()
    try:
        monitor.start()
        for epoch in range(1, limit + 1):
            check_stopped(stopped)
            # The broker remains the only authority for device assignment.
            q.require_lease(lease['profile'])
            begun = time.perf_counter()
            previous_hash = history_hash
            if epoch <= 3:
                # Respect a stop request immediately following a complete native
                # Adam + EMA update, without changing the native warmup loop.
                updates = 0
                original_update = shadows.update

                def clean_update():
                    nonlocal updates
                    original_update()
                    updates += 1
                    q.require(not stopped(), 'Stop requested during clean training')
                    if updates % 32 == 1:
                        check_stopped(stopped)

                shadows.update = clean_update
                try:
                    train = worker.training_epoch(q.native_key(cfg['profile'], cfg['seed']), epoch, step, bundle,
                                                  model, optimizer, shadows, cfg, device, generator,
                                                  allocated if epoch == 1 else None)
                finally:
                    del shadows.update
                    del original_update, clean_update
                measured, length_meta, length_input, diagnostic_seconds = None, None, None, 0.
            else:
                train, measured, length_meta, length_input, diagnostic_seconds = active_epoch(
                    cfg, epoch, bundle, model, optimizer, shadows, device, generator, history, stopped,
                    attempt=attempt, source=source, on_allocated=allocated if epoch == 4 else None)
            step = train['optimizer_steps']
            order_hashes.append(train['row_order_hash'])
            history_hash = history.digest()
            q.require(epoch > 3 or history_hash == previous_hash, 'History changed during clean warmup')
            validate_at = time.perf_counter()
            # Only Fast is used for selection. WD warmup parity requires the
            # native three clean readouts at E1 and E3 on KuaiRand.
            roles = p.READOUTS if cfg['dataset'] == p.KUAI and epoch in (1, 3) else (p.FAST,)
            estimators = {role: readouts[role] for role in roles}
            metrics = native.evaluate(estimators, cfg['dataset'], epoch, bundle.val_x, bundle.val_y,
                                      cfg['eval_batch_size'], device, readouts=roles)
            evaluations = {role: dict(values, model_hash=state_hash(estimators[role]))
                           for role, values in metrics.items()}
            _metrics_check(cfg, evaluations[p.FAST])
            validation_seconds = time.perf_counter() - validate_at
            warmup_parity = None
            if epoch <= 3:
                try:
                    warmup_parity = check_warmup(cfg, epoch, train, evaluations)
                except ValueError:
                    if attempt is not None:
                        q.atomic_json(attempt / f'warmup_parity_failed_e{epoch:02d}.json',
                                      dict(ident, epoch=epoch, train=train, evaluations=evaluations,
                                           reference=historical_epochs()[cfg['profile'], cfg['seed'], epoch]))
                    raise
            if warmup_parity is not None and 'wd_parity' in warmup_parity:
                wd_parity[str(epoch)] = warmup_parity['wd_parity']
            monitor.sample()
            row = dict(ident, epoch=epoch, train=train, evaluations=evaluations,
                       evaluation_kernel=native.eval_kernel(cfg['dataset'], epoch),
                       row_order_prefix_digest=q.digest(order_hashes), history_before_hash=previous_hash,
                       history_hash=history_hash, warmup_parity=warmup_parity, diagnostics=measured, lengths=length_meta,
                       length_input=length_input, tail_rows=cfg['tail_rows'],
                       resources=dict(worker.resources(device), **monitor.records()),
                       validation_seconds=validation_seconds, diagnostic_seconds=diagnostic_seconds,
                       wall_seconds=time.perf_counter() - begun)
            candidate = endpoint(row)
            if best is None or candidate['metrics']['macro_auc'] > best['metrics']['macro_auc']:
                best = candidate
            if replay_ref is not None:
                expected_row = read_epoch(Path(replay_ref['attempt']), replay_ref, epoch)
                q.require(all(row[field] == expected_row[field] for field in
                              ('evaluations', 'evaluation_kernel', 'row_order_prefix_digest', 'history_before_hash',
                               'history_hash', 'warmup_parity', 'length_input')),
                          f'Deterministic Validation replay differs at E{epoch}')
                q.require(row['train']['row_order_hash'] == expected_row['train']['row_order_hash'],
                          f'Replayed epoch order differs at E{epoch}')
            else:
                path = attempt / f'epoch_{epoch:03d}.json'
                q.atomic_json(path, row)
                epoch_hashes[str(epoch)] = q.sha_file(path)
            # Progress includes only identity, work counts and resource values.
            print(json.dumps(dict(key=ident['key'], epoch=epoch, optimizer_steps=step,
                                  resources=row['resources'])), flush=True)

        if replay_ref is not None:
            check_stopped(stopped)
            q.require(candidate == replay_ref['selected'][p.FAST] and candidate == best,
                      'Replayed selected Fast endpoint differs')
            selected = shadows.fast.model.cpu().eval()
            q.require(state_hash(selected) == candidate['selected_model_hash'], 'CPU replay state hash differs')
            return selected
        q.require(step == cfg['expected_updates'] and q.digest(order_hashes) == ident['expected_row_order_digest'],
                  'Full 50-epoch row-order digest or update count differs')
        q.require(all(q.sha_file(Path(path)) == sha for path, sha in sources.items()),
                  'Authenticated source changed during training')
        receipt = dict(ident, config=cfg, complete=True, epochs=50, phase=phase, attempt=str(attempt),
                       execution_round_id=execution_round, row_order_digest=q.digest(order_hashes),
                       selected={p.FAST: best}, wd_parity=wd_parity, history_hash=history_hash,
                       optimizer_steps=step, gpu_uuid=lease['gpu_uuid'], gpu_lease_id=lease['lease_id'], pid=os.getpid(),
                       lease_acquired_epoch=lease['acquired_epoch'], lease_acquired_at=lease['acquired_at'],
                       lease_est_mib=lease['est_mib'], worker_started_epoch=worker_started_epoch,
                       wall_seconds=time.perf_counter() - before, resources=dict(worker.resources(device), **monitor.records()),
                       manifest_sha256=q.sha_file(attempt / 'run_manifest.json'), epoch_sha256=epoch_hashes)
        # Verify the linked receipts including the scalar stream before publishing completion.
        verify_complete(attempt, receipt, cfg)
        receipt['wall_seconds'] = time.perf_counter() - before
        receipt['resources'] = dict(worker.resources(device), **monitor.records())
        q.atomic_json(attempt / 'validation_frozen.json', receipt)
        return receipt
    except BaseException:
        if attempt is not None:
            q.atomic_json(attempt / 'failure_resources.json', dict(ident, committed_epochs=len(epoch_hashes),
                                                                    **monitor.records(),
                                                                    wall_seconds=time.perf_counter() - before))
        raise
    finally:
        monitor.close()
        del readouts, estimators, model, shadows, optimizer, history
        torch.cuda.empty_cache()


def replay(output, receipt, *, stopped=lambda: False):
    """Return the exact selected CPU Fast model after leased Validation replay.

    The caller owns release authorization and any subsequent Test access.
    This function uses only authenticated Train/Validation inputs.
    """
    lease = q.require_lease('EVAL')
    attempt = Path(receipt['attempt'])
    q.require(attempt.parents[4] == Path(output).resolve() and q.read_json(attempt / 'validation_frozen.json') == receipt,
              'Replay receipt is not the completed artifact')
    verify_complete(attempt, receipt, verify_lengths=False)
    return _run_trajectory(receipt['config'], lease, stopped, replay_ref=receipt)


def promote(output, cfg):
    """CPU-only promotion of the exact 50-epoch screened 2022 trajectory."""
    q.require(cfg['seed'] == 2022 and cfg['t4_arm'] in q.REGISTRY['screen_order'], 'Key was not registered for screening')
    root = q.run_root(output, cfg)
    q.require(root.is_dir(), 'Screened trajectory directory is missing')
    with (root / '.trajectory.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = find_complete(output, cfg)
        q.require(completed is not None, 'No identical complete screened trajectory to promote')
        attempt, receipt = completed
        q.require(receipt['phase'] == 'screen', 'Completed trajectory is already a formal launch')
        marker = attempt / 'promotion_formal.json'
        expected = promotion_record(attempt, receipt)
        if marker.exists():
            q.require(q.read_json(marker) == expected, 'Existing promotion marker differs')
        else:
            q.atomic_json(marker, expected)
        return marker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=q.PROFILES, required=True)
    parser.add_argument('--arm', choices=q.ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=q.SEEDS, required=True)
    parser.add_argument('--phase', choices=('screen', 'formal'), required=True)
    parser.add_argument('--source', choices=q.LENGTH_SOURCES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execution-round', default='r002_36f85f')
    parser.add_argument('--promote-only', action='store_true')
    args = parser.parse_args(argv)
    cfg = q.config(args.profile, args.arm, args.seed, args.source)
    q.require(args.output.resolve() == args.output and args.output == q.OUTPUT, 'Expected private T4 output root')
    q.runtime_identity()
    q.require(not (q.T / 'FREEZE.json').exists(), 'T4 selection is already frozen')
    if args.promote_only:
        q.require(args.phase == 'formal' and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
                  'Promotion-only requires explicit CPU-only formal mode')
        print(promote(args.output, cfg), flush=True)
        return 0
    if args.phase == 'screen':
        q.require(args.arm in q.REGISTRY['screen_order'] and args.seed == 2022, 'Unregistered screening key')
    lease = q.require_lease(args.profile)
    cancelled = None

    def stop(signum, _frame):
        nonlocal cancelled
        cancelled = signal.Signals(signum).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    stopped = lambda: cancelled
    check_stopped(stopped)
    root = q.run_root(args.output, cfg)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.trajectory.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = find_complete(args.output, cfg)
        if completed is not None:
            attempt, receipt = completed
            if args.phase == 'formal' and receipt['phase'] == 'screen':
                marker = attempt / 'promotion_formal.json'
                expected = promotion_record(attempt, receipt)
                if marker.exists():
                    q.require(q.read_json(marker) == expected, 'Existing promotion marker differs')
                else:
                    q.atomic_json(marker, expected)
            print(json.dumps(dict(reused=True, key=receipt['key'], attempt=str(attempt), phase=args.phase)), flush=True)
            return 0
        numbers = [int(path.name.removeprefix('attempt')) for path in root.glob('attempt*') if path.is_dir()]
        attempt = root / f'attempt{max(numbers, default=0) + 1}'
        attempt.mkdir()
        try:
            receipt = _run_trajectory(cfg, lease, stopped, attempt=attempt, phase=args.phase,
                                      execution_round=args.execution_round)
        except BaseException as exc:
            if not (attempt / 'validation_frozen.json').exists():
                q.atomic_json(attempt / 'FAILED.json', dict(key=list(q.key_id(cfg)), phase=args.phase, attempt=str(attempt),
                                                            exception=type(exc).__name__, reason=str(exc), signal=cancelled,
                                                            test_access_count=0, saved_weights=0, gpu_lease_id=lease['lease_id']))
            raise
        print(json.dumps(dict(complete=True, key=receipt['key'], attempt=str(attempt))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
