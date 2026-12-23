"""Registered CPU checks and broker-supervised A2 recovery/calibration checks."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'experiments.mdmt_t2_perturbation_response'

import numpy as np
import torch

from . import check_kernel, check_ops, models, provenance as p, train
from experiments.va_hat_20261220 import models as native_models
from experiments.kuairand_diagnosis_20261205 import train as baseline


def settings(alpha):
    return dict(t2_family='P', t2_variant='HIST', t2_sign=1, t2_alpha=alpha)


def _rng_snapshot():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def _same_cpu_rng(first, second):
    a, b, c = first
    x, y, z = second
    return a == x and b[0] == y[0] and np.array_equal(b[1], y[1]) and b[2:] == y[2:] and torch.equal(c, z)


def cpu_identity_checks(stopped):
    """Verify data/init and complete 50-epoch order generation without training."""
    results = {}
    for profile in p.PROFILES:
        config = p.make_config(profile, 2022, settings(0.))
        bundle = p.load_inputs(config['dataset'])
        dataset = config['dataset']
        indices = np.concatenate([np.flatnonzero(bundle.train_x[:, -1] == domain)[:4] for domain in range(3)])
        x = torch.from_numpy(bundle.train_x[indices])
        masks = native_models.membership(x[:, -1])
        records = {}
        for seed in p.SEEDS:
            stopped.check()
            config = p.make_config(profile, seed, settings(0.))
            key = p.native_key(profile, seed)
            model = native_models.initialize(bundle, config, torch.device('cpu'))
            shadows = native_models.Shadows(model, config)
            readouts = shadows.readouts(model)
            init_hash = p.expected_init(profile, seed)
            p.require(all(baseline.state_digest(estimator.state_dict()) == init_hash for estimator in readouts.values()),
                      f'{profile}/{seed} initial state differs')
            before_rng = _rng_snapshot()
            modes = {name: [module.training for module in estimator.modules()] for name, estimator in readouts.items()}
            with torch.no_grad():
                embedding = native_models.embed(model, dataset, x).detach()
                unchanged = torch.cat((embedding[:, :config['non_domain_width']] + 0.,
                                       embedding[:, config['non_domain_width']:]), dim=1)
                deltas = {}
                for name in (p.native.ONLINE, p.native.TEACHER):
                    estimator = readouts[name]
                    estimator.eval()
                    base = native_models.forward_from_embedding(estimator, dataset, embedding, masks)
                    repeated = native_models.forward_from_embedding(estimator, dataset, unchanged, masks)
                    deltas[name] = (repeated-base).abs().max().item()
                    for module, mode in zip(estimator.modules(), modes[name], strict=True):
                        module.training = mode
            p.require(max(deltas.values()) <= 1e-6 and _same_cpu_rng(before_rng, _rng_snapshot())
                      and all(baseline.state_digest(estimator.state_dict()) == init_hash for estimator in readouts.values())
                      and all([module.training for module in estimator.modules()] == modes[name]
                              for name, estimator in readouts.items()), 'CPU r=0 response, state, mode or RNG differs')
            del readouts, shadows, model
            historical = p.historical_epoch_rows(profile, seed)
            generator = p.native.order_generator(key)
            hashes = []
            for epoch in range(1, 51):
                stopped.check()
                order = p.native.epoch_order(key, epoch, bundle, generator)
                order_hash = p.native.r7.ordered_row_hash(dataset, order, bundle)
                p.require(order_hash == historical[epoch][p.native.FAST]['row_order_hash']
                          and len(order) == config['train_rows']
                          and (len(order)-1) % config['batch_size'] + 1 == config['tail_rows']
                          and math.ceil(len(order)/config['batch_size']) == config['steps_per_epoch'],
                          f'{profile}/{seed}/E{epoch} row order or geometry differs')
                hashes.append(order_hash)
            order_digest = p.digest(hashes)
            p.require(order_digest == p.expected_order(profile, seed), f'{profile}/{seed} full digest differs')
            records[str(seed)] = dict(init_hash=init_hash, row_order_digest=order_digest, epochs=50,
                                     zero_responses=deltas, state_mode_rng_unchanged=True)
        results[profile] = records
    return results


def cpu_check(track_root, stopped):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU checks require CUDA_VISIBLE_DEVICES empty')
    p.require(not torch.cuda.is_initialized(), 'CPU checks must not initialize CUDA')
    sources = p.verify_sources(track_root)
    started = time.perf_counter()
    receipt = dict(passed=False, profile='cpu', source_hash=p.digest(sources), sources=sources,
                   runtime=p.runtime_identity(), test_access_count=0, saved_weights=0)
    path = track_root / 'output/checks/cpu.json'
    try:
        receipt['identity'] = cpu_identity_checks(stopped)
        receipt['kernel'] = check_kernel.check_numerics(torch.device('cpu'))
        p.require(receipt['kernel']['passed'] is True, 'CPU kernel tests failed')
        receipt['operations'] = check_ops.run()
        p.require(receipt['operations']['passed'], 'CPU selection/authorization checks failed')
        p.require(not torch.cuda.is_initialized(), 'CPU checks unexpectedly initialized CUDA')
        stopped.check()
        receipt['passed'] = True
    except BaseException as exc:
        receipt.update(exception=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt['wall_seconds'] = time.perf_counter()-started
        p.write_json(path, receipt)
    return 0


def calibrate_full_batch(bundle, model, optimizer, shadows, config, device, sampler, stopped):
    """Exercise the active rule on full batches and the real evaluation batch.

    This is a technical check after the recovered E4 endpoint has been
    recorded. These probe updates never enter the registered trajectory.
    """
    enabled = p.make_config(config['profile'], config['seed'], settings(.5))
    state = models.ResponseState(enabled, device)
    state.begin_epoch()
    generator = p.native.order_generator(p.native_key(config['profile'], config['seed']))
    for epoch in range(1, 5):
        order = p.native.epoch_order(p.native_key(config['profile'], config['seed']), epoch, bundle, generator)
    expected_order = p.historical_epoch_rows(config['profile'], config['seed'])[4][p.native.FAST]['row_order_hash']
    p.require(p.native.r7.ordered_row_hash(config['dataset'], order, bundle) == expected_order,
              'Calibration E4 row order differs')
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    sampler.reset_phase()
    started = time.perf_counter()
    for index in range(3):
        sampler.check()
        stopped.check()
        batch_size = config['batch_size']
        rows = order[index*batch_size:(index+1)*batch_size]
        p.require(len(rows) == batch_size, 'Full-batch calibration requires complete batches')
        x = torch.as_tensor(bundle.train_x[rows], device=device)
        y = torch.as_tensor(bundle.train_y[rows], device=device)
        masks = native_models.membership(x[:, -1])
        step = 3*config['steps_per_epoch'] + index + 1
        optimizer.zero_grad(set_to_none=True)
        try:
            terms = models.loss_terms(model, shadows.teacher.model, enabled, x, y, masks, 4, step, state)
            terms.total.backward()
            optimizer.step()
            shadows.update()
            train.finite_state(model, optimizer, shadows)
            state.commit()
        except BaseException:
            state.discard()
            raise
        torch.cuda.synchronize(device)
        sampler.sample()
    train_seconds = time.perf_counter()-started
    diagnostics = state.end_epoch()
    del terms, x, y, masks
    training_resources = train.resources(device, sampler)
    val_started = time.perf_counter()
    native_models.evaluate(shadows.readouts(model), config['dataset'], 4, bundle.val_x, bundle.val_y,
                           config['eval_batch_size'], device)
    torch.cuda.synchronize(device)
    evaluation_resources = train.resources(device, sampler)
    stopped.check()
    p.require(evaluation_resources['phase_peak_process_mib'] is not None and evaluation_resources['phase_peak_process_mib'] > 0,
              'No measured full-process calibration residency')
    return dict(active_updates=3, batch_size=config['batch_size'], evaluation_batch_size=config['eval_batch_size'],
                train_seconds=train_seconds, train_rows_per_second=3*config['batch_size']/train_seconds,
                validation_seconds=time.perf_counter()-val_started,
                resources_after_training=training_resources, resources_after_evaluation=evaluation_resources,
                diagnostics=diagnostics)


def republish_recovery(root, result_path, profile, sources, stopped):
    receipt = train.verified_recovery_receipt(root, profile, sources)
    if receipt is None:
        return False
    path = p._private_path(result_path)
    stopped.check(force=True)
    if not path.exists() or path.read_bytes() != p.canonical_json(receipt).encode('utf-8'):
        p.write_json(path, receipt)
    return True


def gpu_check(track_root, profile, seed, stopped):
    p.require(seed == 2022, 'The registered recovery seed is 2022')
    sources = p.verify_sources(track_root)
    source_hash = p.digest(sources)
    cpu = p.read_json(track_root / 'output/checks/cpu.json')
    p.require(cpu['passed'] and cpu['source_hash'] == source_hash and cpu['test_access_count'] == 0
              and cpu['saved_weights'] == 0, 'CPU acceptance must pass on this implementation first')
    config = p.make_config(profile, seed, settings(0.))
    lease = p.guard_lease(profile)
    stopped.check()
    result_path = track_root / 'output/checks' / f'{profile}.json'
    with train.locked_attempt_root(track_root, 'checks/recovery', profile, 'A2_OFF', seed) as root:
        # complete.json is the commit record. A prior process may have been
        # interrupted after committing the attempt and before publishing the
        # convenient profile pointer. Recover it before allocating a new key.
        if republish_recovery(root, result_path, profile, sources, stopped):
            return 0
        output = train.new_attempt(root)
        started = time.perf_counter()
        receipt = dict(passed=False, profile=profile, seed=seed, source_hash=source_hash,
                       sources=sources, config=config, config_hash=p.digest(config), lease=lease,
                       attempt=str(output), runtime=p.runtime_identity(), split='validation',
                       test_access_count=0, saved_weights=0)
        rows = []
        progress = {}
        sampler = None
        p.write_json(output / 'run_manifest.json', receipt)
        try:
            device = p.device_for_lease(profile)
            with train.ProcessMemory(lease) as sampler:
                torch.cuda.reset_peak_memory_stats(device)
                receipt['kernel'] = check_kernel.run(profile, device)
                p.require(receipt['kernel']['passed'], 'Enabled/off kernel parity checks failed')
                receipt['kernel_resources'] = train.resources(device, sampler)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                sampler.reset_phase()

                def initialized(init_hash):
                    receipt['init_hash'] = init_hash
                    p.write_json(output / 'run_manifest.json', receipt)

                def record(row):
                    rows.append(row)
                    train.append_epoch(output, rows)
                    train.log_line(output, dict(event='recovery_epoch', profile=profile, epoch=row['epoch'],
                                                optimizer_steps=row['train']['optimizer_steps'], resources=row['resources']))

                def calibration(*args):
                    receipt['recovery_resources'] = train.resources(device, sampler)
                    receipt['calibration'] = calibrate_full_batch(*args)

                fast = train._trajectory(config, device, sampler, stopped, 4, initialized, record, progress,
                                         calibration=calibration)
                del fast
                anchor = p.preflight()['exp094_validation']['profiles'][profile][p.ANCHORS[profile]]
                p.require(rows[-1]['evaluations'][p.native.FAST]['model_hash'] == anchor['e4_fast_seed2022']['model_hash'],
                          'Exact E4 Fast hash differs from Stage-1 pinned recovery target')
                receipt.update(epochs=4, selected={role: train.selected_endpoint(rows, role) for role in p.READOUTS},
                               e4_model_hash=rows[-1]['evaluations'][p.native.FAST]['model_hash'],
                               row_order_prefix_digest=p.digest([row['train']['row_order_hash'] for row in rows]),
                               e1_e4_exact=True, resources=sampler.records(),
                               epochs_sha256=p.sha_file(output / 'epochs.jsonl'),
                               manifest_sha256=p.sha_file(output / 'run_manifest.json'))
                p.require(receipt['resources']['peak_process_mib'] > 0, 'Missing full-process GPU residency')
                stopped.check()
            receipt['resources'] = sampler.records()
            p.guard_lease(profile)
            stopped.check(force=True)
            receipt['passed'] = True
            receipt['complete'] = True
            receipt['wall_seconds'] = time.perf_counter()-started
        except BaseException as exc:
            receipt.update(passed=False, complete=False, exception=type(exc).__name__, reason=str(exc), traceback=traceback.format_exc(),
                           epochs_logged=len(rows), epochs_completed=train.validated_count(rows, progress),
                           partial=progress, signal=stopped.signal,
                           wall_seconds=time.perf_counter()-started)
            if sampler is not None:
                receipt['resources'] = sampler.records(require_live=False)
            p.write_json(output / 'FAILED.json', receipt)
            p.write_json(result_path, receipt)
            raise
        # After committing, further publication failures must not mark the
        # authoritative attempt failed. Retry uses exactly the same verifier.
        p.write_json(output / 'complete.json', receipt)
        p.require(republish_recovery(root, result_path, profile, sources, stopped),
                  'Committed recovery attempt disappeared')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track-root', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu', action='store_true')
    mode.add_argument('--a2-recovery', action='store_true')
    parser.add_argument('--profile', choices=p.PROFILES)
    parser.add_argument('--seed', type=int, choices=p.SEEDS, default=2022)
    args = parser.parse_args()
    track_root = p.validate_track_root(args.track_root)
    stopped = train.StopControl(track_root)
    stopped.install()
    stopped.check()
    p.require(not (track_root / 'FREEZE.json').exists(), 'Checks cannot rerun after Validation freeze')
    if args.cpu:
        p.require(args.profile is None, 'CPU acceptance covers both profiles')
        return cpu_check(track_root, stopped)
    p.require(args.profile is not None, 'GPU A2 recovery requires a profile')
    return gpu_check(track_root, args.profile, args.seed, stopped)


if __name__ == '__main__':
    raise SystemExit(main())
