"""Frozen T4 identities, pinned native kernels and read-only broker credentials."""
from functools import cache
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import experiments
import experiments.va_hat_20261220 as va

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
STUDY = Path('/home_new/xzf/mdmt_4track_20261221')
T = STUDY / 'tracks/track4'
C = STUDY / 'control'
OUTPUT = T / 'output'
PREFLIGHT = OUTPUT / 'preflight_stage1.json'
DEPENDENCY = Path('/home_new/xzf/scheme1_decoupled_anchor_20261209')
HISTORICAL = Path('/home/xzf/Code/phase0-3')

# Bind EXP094 to the locked worktree. Resolve earlier historical namespaces from
# their originals, while the already imported T4 package retains its own path.
va.__path__ = [str(W / 'experiments/va_hat_20261220')]
experiments.__path__ = [str(root / 'experiments') for root in (DEPENDENCY, HISTORICAL, W)]
from experiments.va_hat_20261220 import provenance as p, models as native, worker
from experiments.kuairand_diagnosis_20261205 import train as baseline

REGISTRY = json.loads((HERE / 'configs.json').read_text())
PROFILES = tuple(REGISTRY['profiles'])
ARMS = tuple(REGISTRY['arms'])
SEEDS = tuple(REGISTRY['seeds'])
LENGTH_SOURCES = tuple(REGISTRY['length_sources'])
EPOCHS = range(1, REGISTRY['epochs'] + 1)
FAST = p.FAST
PYTHON = p.PYTHON
STUDY_ID = REGISTRY['study_id']
TRACK_ID = REGISTRY['track_id']
PROTOCOL_VERSION = REGISTRY['protocol_version']
TRAINING_SOURCES = ('__init__.py', 'provenance.py', 'configs.json', 'train.py',
                    'models.py', 'history.py', 'directions.py', 'diagnostics.py')
sha_file, digest, require, read_json = p.sha_file, p.digest, p.require, p.read_json


def atomic_json(path, value):
    """Commit a complete JSON receipt by same-directory atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def native_key(profile, seed):
    require(profile in PROFILES and seed in SEEDS, 'Unregistered profile or seed')
    return profile, REGISTRY['profiles'][profile], seed


def config(profile, arm, seed, source=None):
    """Return the locked native A2 configuration plus the T4 intervention."""
    require(arm in ARMS, f'Unregistered T4 arm: {arm}')
    require(source in LENGTH_SOURCES if arm == 'L' else source is None,
            'A length-source arm is required only for L')
    result = p.config(native_key(profile, seed))
    return dict(result, t4_arm=arm, t4_source=source)


def arm_id(cfg):
    return f"L_{cfg['t4_source']}" if cfg['t4_arm'] == 'L' else cfg['t4_arm']


def key_id(cfg):
    return cfg['profile'], arm_id(cfg), cfg['seed']


def run_root(output, cfg):
    profile, arm, seed = key_id(cfg)
    return Path(output) / 'runs' / profile / arm / f's{seed}'


@cache
def preflight():
    document = read_json(PREFLIGHT)
    require(document['status'] == 'PASS' and document['git_head'] == REGISTRY['locked_main_sha']
            and document['track_id'] == TRACK_ID and document['study_id'] == STUDY_ID
            and document['saved_weights'] == document['test_access_count'] == 0,
            'Stage 1 preflight identity differs')
    return document


def expected_identity(cfg):
    reference = preflight()['exp094_validation']['recomputed_cpu_initialization_and_50_epoch_order'][cfg['profile']]
    record = reference['cpu_init_and_order'][str(cfg['seed'])]
    historical = native_key(cfg['profile'], cfg['seed'])
    require(reference['arm'] == historical[1] and record['config_hash'] == digest(p.config(historical))
            and reference['step_count'] == cfg['expected_updates']
            and reference['tail_rows'] == cfg['tail_rows']
            and reference['non_domain_width'] == cfg['non_domain_width']
            and record['init_hash'] == p.expected_init(historical)
            and record['row_order_digest'] == p.expected_order(historical),
            'Native config, initialization or row-order pin differs')
    return record


@cache
def verify_sources():
    document = preflight()
    head = subprocess.check_output(['git', '-C', str(W), 'rev-parse', 'HEAD'], text=True).strip()
    require(head == REGISTRY['locked_main_sha'], 'Worktree HEAD differs')
    require(sha_file(T / 'DESIGN.md') == REGISTRY['design_sha256'], 'Approved T4 design differs')
    native_sources = p.verify_sources()
    expected_native = document['imports']
    require(len(native_sources) == expected_native['verified_files']
            and digest(native_sources) == expected_native['source_inventory_digest'],
            'Native EXP094 source inventory differs from Stage 1')
    for name, origin in expected_native['origins'].items():
        module = sys.modules.get(name)
        require(module is not None and Path(module.__file__).resolve() == Path(origin).resolve(),
                f'Pinned import origin differs: {name}')
    for name, expected in document['locked_worktree_files_sha256'].items():
        require(sha_file(W / name) == expected, f'Locked worktree source differs: {name}')
    for name in ('START.md',):
        path = T / name
        require(sha_file(path) == document['design_inputs'][str(path)], f'Pinned track source differs: {name}')
    for name in ('PROTOCOL.md', 'reference_manifest.json', 'gpu_broker.py'):
        path = C / name
        require(sha_file(path) == document['design_inputs'][str(path)], f'Pinned control source differs: {name}')
    for name in TRAINING_SOURCES:
        path = HERE / name
        require(path.is_file(), f'Missing T4 implementation source: {name}')
    return dict(native_sources, **{str(HERE / name): sha_file(HERE / name) for name in TRAINING_SOURCES},
                **{str(T / 'DESIGN.md'): sha_file(T / 'DESIGN.md'),
                   str(PREFLIGHT): sha_file(PREFLIGHT),
                   str(C / 'PROTOCOL.md'): sha_file(C / 'PROTOCOL.md'),
                   str(C / 'reference_manifest.json'): sha_file(C / 'reference_manifest.json'),
                   str(C / 'gpu_broker.py'): sha_file(C / 'gpu_broker.py')})


def runtime_identity():
    import numpy as np
    import torch

    identity = dict(interpreter=str(Path(sys.executable).resolve()), python=platform.python_version(),
                    torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                    lock_sha256=sha_file(W / 'requirements-phase0-3.lock'))
    locked = preflight()['python']
    require(identity['interpreter'] == str(PYTHON.resolve())
            and identity['python'] == locked['version'] and identity['torch'] == locked['torch']
            and identity['cuda'] == locked['cuda_build'] and identity['numpy'] == locked['numpy']
            and identity['lock_sha256'] == locked['runtime_lock_sha256'], 'Pinned runtime differs')
    relevant_env = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    environment = {name: os.environ.get(name) for name in relevant_env}
    require(all(environment[name] == locked['environment'][name] for name in relevant_env),
            'Pinned runtime thread environment differs')
    for name in ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE', 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        environment[name] = os.environ.get(name)
    identity['environment'] = environment
    return identity


def _start_ticks(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return int(stat[stat.rfind(')') + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def require_lease(profile):
    """Authenticate the broker lease before the caller accesses CUDA.

    The broker starts the child before publishing its PID; a short retry is
    limited to that single pending record. No shared control writes occur.
    """
    lease_id = os.environ.get('MDMT_GPU_LEASE_ID', '')
    assigned = os.environ.get('MDMT_ASSIGNED_GPU_INDEX', '')
    require(lease_id.startswith('l_T4_') and os.environ.get('MDMT_STUDY_ID') == STUDY_ID
            and os.environ.get('MDMT_TRACK_ID') == TRACK_ID and assigned in ('0', '1')
            and os.environ.get('CUDA_VISIBLE_DEVICES') == assigned, 'No authenticated T4 broker environment')
    pid, parent = os.getpid(), os.getppid()
    ticks = _start_ticks(pid)
    deadline = time.monotonic() + 5.
    while True:
        state = read_json(C / 'gpu_broker_state.json')
        lease = state.get('leases', {}).get(lease_id)
        require(state.get('study_id') == STUDY_ID and lease is not None
                and lease.get('lease_id') == lease_id and lease.get('track') == TRACK_ID
                and lease.get('profile') == profile and lease.get('gpu_idx') == int(assigned)
                and lease.get('broker_pid') == parent and _start_ticks(parent) is not None
                and lease.get('broker_start_ticks') == _start_ticks(parent), 'T4 broker lease identity differs')
        cmdline = Path(f'/proc/{parent}/cmdline').read_bytes().split(b'\0')
        require(os.fsencode(C / 'gpu_broker.py') in cmdline, 'Parent process is not the pinned broker')
        if lease.get('child_pid') is not None:
            require(lease['child_pid'] == pid and ticks is not None and lease['child_start_ticks'] == ticks,
                    'T4 lease is not assigned to this process')
            return dict(lease)
        require(time.monotonic() < deadline, 'T4 broker child registration did not arrive')
        time.sleep(.05)


def verify_device(lease):
    import torch

    device = torch.device('cuda', 0)
    require(torch.cuda.device_count() == 1, 'Expected one visible leased CUDA device')
    visible = 'GPU-' + str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')
    require(visible == lease['gpu_uuid'], 'CUDA device differs from leased UUID')
    return device


def stop_marker():
    paths = (T, T / 'state', W, W / 'experiments/mdmt_t4_embedding_subspace')
    return next((str(root / name) for root in paths for name in ('USER_STOPPED', 'PAUSE_TRAINING')
                 if (root / name).exists()), None)
