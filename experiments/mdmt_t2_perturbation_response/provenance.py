"""Stage-2A identity, input seals, private receipts, and CUDA lease checks."""
from __future__ import annotations

import csv
import fcntl
from functools import cache
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from experiments.va_hat_20261220 import provenance as native

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY_ROOT = ROOT.parents[1]
TRACK_ROOT = STUDY_ROOT / 'tracks/track2'
CONTROL = STUDY_ROOT / 'control'
PYTHON = Path('/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python')
STUDY_ID = 'mdmt_4track_20261221'
TRACK_ID = 'T2'
PROTOCOL_VERSION = 'v1.0-20261221'
HEAD = '804739550a309f84c825854ece26a265cfe4e613'
PREFLIGHT_SHA = 'dca8717d0871496dae49f1afffc86499116656ccf3140bb114bf576416d1ee46'
DESIGN_SHA = 'c8a59af2c2e639c49f07b95481d13671c0d17751513ee1a74b1c4cb65d3a1b92'
APPROVAL_SHA = '071af8c5633143dd070e63ec92bdf92aa23049b9498c59e1541ffc80b22b3415'
ANCHORS = {'ML_A00': 'A2_LAM_UP', 'KR_R5': 'A2_BASE'}
PROFILES = tuple(ANCHORS)
SEEDS, READOUTS, CELLS = native.SEEDS, native.READOUTS, native.CELLS
KUAI, ML = native.KUAI, native.ML
DATA_HASH = native.DATA_HASH
INPUT_ROOT = native.INPUT_ROOT
REPORT = ROOT / 'research_report/26-12-20'
require, digest = native.require, native.digest


def sha_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'


def validate_track_root(track_root):
    path = Path(track_root)
    require(path.is_absolute() and path.resolve() == TRACK_ROOT, 'Unexpected Track-2 root')
    return TRACK_ROOT


def _private_path(path):
    path = Path(path).absolute()
    require(path.resolve() == path and path.is_relative_to(TRACK_ROOT), f'Non-private receipt path: {path}')
    return path


def atomic_text(path, content):
    """Publish a complete private receipt through fsync and same-directory replace."""
    path = _private_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, canonical_json(value))


def stop_marker(track_root=TRACK_ROOT):
    validate_track_root(track_root)
    for directory in (ROOT, ROOT / 'state', ROOT / 'artifacts', ROOT / 'artifacts' / HERE.name,
                      ROOT / 'experiments', HERE, TRACK_ROOT, TRACK_ROOT / 'state', TRACK_ROOT / 'output'):
        for marker in ('USER_STOPPED', 'PAUSE_TRAINING', 'STOP_AFTER_CURRENT_REPORT', 'STOP', 'STOP_REQUESTED'):
            path = directory / marker
            if path.exists():
                return str(path)
    return None


def require_running(track_root=TRACK_ROOT):
    marker = stop_marker(track_root)
    require(marker is None, f'Stop requested: {marker}')


@cache
def preflight():
    path = TRACK_ROOT / 'output/preflight_stage1.json'
    require(sha_file(path) == PREFLIGHT_SHA, 'Stage-1 preflight receipt differs')
    document = read_json(path)
    require(document['ok'] and document['git']['head'] == HEAD and document['workspace'] == str(ROOT)
            and document['test_access_count'] == 0 and document['saved_weights'] == 0,
            'Stage-1 receipt identity differs')
    return document


def runtime_identity():
    return dict(python=platform.python_version(), interpreter=str(Path(sys.executable).resolve()),
                torch=torch.__version__, cuda=torch.version.cuda,
                lock_sha256=sha_file(ROOT / 'requirements-phase0-3.lock'))


def verify_environment():
    document = preflight()
    runtime = runtime_identity()
    require(runtime == document['python_runtime'] and Path(sys.executable).resolve() == PYTHON.resolve(),
            f'Runtime version differs: {runtime}')
    for key, expected in document['environment'].items():
        if key != 'CUDA_VISIBLE_DEVICES':
            require(os.environ.get(key) == expected, f'START environment differs for {key}')
    return runtime


def verify_sources(track_root=TRACK_ROOT):
    validate_track_root(track_root)
    verify_environment()
    receipt = preflight()
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == HEAD,
            'Worktree HEAD differs from approved MAIN')
    scope = [name for name in receipt['git']['scope'] if name != 'research_report/26-12-20/tables']
    scope += [str((REPORT / 'tables' / name).relative_to(ROOT))
              for name in receipt['exp094_validation']['sources']]
    require(subprocess.run(['git', 'diff', '--quiet', HEAD, '--', *scope], cwd=ROOT).returncode == 0,
            'Locked historical sources or context differ from HEAD')
    sources = dict(receipt['inputs_sha256'])
    sources.update({str(TRACK_ROOT / 'DESIGN.md'): DESIGN_SHA,
                    str(TRACK_ROOT / 'output/preflight_stage1.json'): PREFLIGHT_SHA,
                    str(TRACK_ROOT / 'handoff/stage2a_execute_spec.json'): APPROVAL_SHA,
                    str(CONTROL / 'gpu_broker.py'): receipt['gpu_broker']['source_sha256'],
                    str(ROOT / 'requirements-phase0-3.lock'): receipt['python_runtime']['lock_sha256']})
    sources.update({str(REPORT / 'tables' / name): sha
                    for name, sha in receipt['exp094_validation']['sources'].items()})
    # Authenticate the actual origins, including all modules used by native
    # training and its dependency chain, with the frozen preflight hashes.
    for name, item in receipt['imports']['modules'].items():
        path = Path(item['file'])
        require(sha_file(path) == item['sha256'], f'Pinned dependency differs: {path}')
        module = import_module(name)
        require(Path(module.__file__).resolve() == path, f'Pinned module origin differs: {name}')
        sources[str(path)] = item['sha256']
    native.r7.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, '__file__', None)
        if name.startswith('experiments.') and origin:
            path = Path(origin).resolve()
            if path.is_relative_to(HERE):
                continue
            require(name in receipt['imports']['modules'], f'Unregistered runtime experiment import: {name}')
    for path_string, expected in sources.items():
        require(sha_file(path_string) == expected, f'Source identity differs: {path_string}')
    # The files owned by the current independent coding stage become the
    # provenance record. Review verifies them before any run is admitted.
    for path in sorted(HERE.glob('*.py')):
        require(path.resolve() == path, f'Unexpected local source symlink: {path}')
        sources[str(path)] = sha_file(path)
    return sources


@cache
def load_inputs(dataset):
    require(dataset in (ML, KUAI), 'Unregistered dataset')
    record = preflight()['datasets'][dataset]
    # The native loader opens only the named Train/Validation mmap files. It
    # authenticates feature metadata, hashes, split fingerprints and labels.
    bundle = native.load_inputs(dataset)
    require(bundle.data_hash == record['data_hash'], 'Data hash differs')
    for name, expected in record['mmap_arrays'].items():
        array = getattr(bundle, name)
        path = Path(array.filename) if isinstance(array, np.memmap) else None
        require(path == INPUT_ROOT / expected['file'] and array.mode == 'r' and not array.flags.writeable
                and list(array.shape) == expected['shape'] and str(array.dtype) == expected['dtype'],
                f'Invalid read-only array: {name}')
        require(sha_file(path) == expected['sha256'], f'Input identity differs: {path}')
    return bundle


def native_key(profile, seed):
    require(profile in PROFILES and type(seed) is int and seed in SEEDS, 'Unregistered profile or seed')
    return profile, ANCHORS[profile], seed


def make_config(profile, seed, settings):
    key = native_key(profile, seed)
    config = native.config(key)
    for name, expected in preflight()['anchor_recipes'][profile].items():
        require(json.loads(json.dumps(config[name])) == expected, f'Native A2 configuration differs: {name}')
    require(set(settings) == {'t2_family', 't2_variant', 't2_sign', 't2_alpha'}
            and settings['t2_family'] in ('P', 'C')
            and settings['t2_variant'] in ('HIST', 'CURRENT', 'POOL', 'SHUFFLE')
            and type(settings['t2_sign']) is int and settings['t2_sign'] in (-1, 1)
            and type(settings['t2_alpha']) in (float, int) and settings['t2_alpha'] in (0., .5), f'Unregistered response settings: {settings}')
    config.update(settings)
    config['diagnostics'] = False
    return json.loads(json.dumps(config, allow_nan=False))


def validate_config(config):
    return make_config(config['profile'], config['seed'], {name: config[name] for name in
        ('t2_family', 't2_variant', 't2_sign', 't2_alpha')}) == config


def expected_init(profile, seed):
    value = native.expected_init(native_key(profile, seed))
    require(value == preflight()['native_cpu_r0']['profiles'][profile]['by_seed'][str(seed)]['init_hash'],
            'Expected init digest differs from preflight')
    return value


def expected_order(profile, seed):
    value = native.expected_order(native_key(profile, seed))
    require(value == preflight()['order_generation']['profiles'][profile][str(seed)]['row_order_digest'],
            'Expected full row order differs from preflight')
    return value


@cache
def historical_epoch_rows(profile, seed):
    key = native_key(profile, seed)
    path = REPORT / 'tables/validation_epochs.csv'
    require(sha_file(path) == preflight()['exp094_validation']['sources'][path.name], 'Historical epoch table differs')
    out = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if (row['profile'], row['arm_variant'], int(row['seed'])) != key:
                continue
            require(row['split'] == 'validation' and row['test_access_count'] == '0'
                    and row['freeze_hash'] == preflight()['historical_freeze_hash']
                    and row['init_hash'] == expected_init(profile, seed)
                    and row['data_hash'] == DATA_HASH[row['dataset']], 'Historical row identity differs')
            epoch = int(row['epoch'])
            role = row['readout']
            require(role not in out.setdefault(epoch, {}), 'Duplicate historical endpoint')
            out[epoch][role] = row
    require(set(out) == set(range(1, 51)) and all(set(roles) == set(READOUTS) for roles in out.values()),
            'Incomplete historical trajectory rows')
    require(digest([out[epoch][native.FAST]['row_order_hash'] for epoch in range(1, 51)])
            == expected_order(profile, seed), 'Historical row-order digest differs')
    return out


def proc_start_ticks(pid):
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def guard_lease(profile):
    """Confirm the broker assigned this live process before any CUDA access."""
    require(profile in (*PROFILES, 'EVAL'), 'Unregistered lease profile')
    lease_id = os.environ.get('MDMT_GPU_LEASE_ID', '')
    assigned = os.environ.get('MDMT_ASSIGNED_GPU_INDEX')
    require(os.environ.get('MDMT_STUDY_ID') == STUDY_ID and os.environ.get('MDMT_TRACK_ID') == TRACK_ID
            and lease_id.startswith('l_T2_') and assigned in ('0', '1')
            and os.environ.get('CUDA_VISIBLE_DEVICES') == assigned, 'Missing or inconsistent broker environment')
    # Broker registers the child after Popen; tolerate only that legitimate
    # short startup window. Read with a shared lock and never call status.
    deadline = time.monotonic() + 5
    while True:
        with (CONTROL / 'gpu_broker.lock').open('r') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            document = read_json(CONTROL / 'gpu_broker_state.json')
        lease = document.get('leases', {}).get(lease_id)
        require(document.get('study_id') == STUDY_ID and isinstance(lease, dict)
                and lease.get('lease_id') == lease_id and lease.get('track') == TRACK_ID
                and lease.get('profile') == profile and lease.get('gpu_idx') == int(assigned),
                'GPU broker state does not authorize this lease')
        if lease.get('child_pid') is not None:
            break
        require(time.monotonic() < deadline, 'GPU broker did not register child process')
        time.sleep(.1)
    broker_pid = lease.get('broker_pid')
    require(broker_pid == os.getppid() and proc_start_ticks(broker_pid) == lease.get('broker_start_ticks')
            and lease.get('broker_start_ticks') is not None
            and lease.get('child_pid') == os.getpid() and proc_start_ticks(os.getpid()) == lease.get('child_start_ticks')
            and lease.get('child_start_ticks') is not None, 'GPU broker lease PID identity differs')
    broker_command = Path(f'/proc/{broker_pid}/cmdline').read_bytes().split(b'\0')
    require(os.fsencode(CONTROL / 'gpu_broker.py') in broker_command and b'run' in broker_command,
            'Lease parent is not the registered GPU broker')
    require(isinstance(lease.get('gpu_uuid'), str) and lease['gpu_uuid'].startswith('GPU-'), 'Missing leased GPU UUID')
    require(0 < lease.get('est_mib', 0) <= 9216, 'Invalid broker memory admission')
    return lease


def device_for_lease(profile):
    """Cross-check assigned physical GPU independently, then open only cuda:0."""
    lease = guard_lease(profile)
    lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
                                    text=True).splitlines()
    uuid_by_index = dict(tuple(item.strip() for item in line.split(',')) for line in lines)
    require(uuid_by_index.get(str(lease['gpu_idx'])) == lease['gpu_uuid'], 'Physical GPU metadata differs from lease')
    require(torch.cuda.device_count() == 1, 'Expected only one visible leased CUDA device')
    device = torch.device('cuda', 0)
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')
    require(uuid == lease['gpu_uuid'], 'CUDA-visible UUID differs from lease')
    return device
