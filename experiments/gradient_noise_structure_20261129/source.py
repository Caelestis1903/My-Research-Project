"""Verified EXP075 source, numeric receipts and Train-only bundle."""
import gzip
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTROL = Path('/home/xzf/Code/phase0-3')
HISTORICAL = Path('/home/xzf/Code/phase0-3_tvg_rm_20261116')
REPORT = ROOT/'research_reports'/HERE.name
STUDY = Path('artifacts/26-11-29_gradient_noise_structure')
OLD_STUDY = Path('artifacts/26-11-16_augmentation_gradient_momentum')
DESIGN_HASH = '530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d'
S0_HASH = '6cb2515675b32b097bf1bb4c7dbdf27d25e1339a7b6eddc0622114b609b7311f'
FORMAL_COMMIT = '9df48737dd6693f892b85db2344cdee76fb05d6f'
SOURCE_HASH = '6b16d5e6bd5fcb96d8824a4161ec102af25e5a23ed86ff21f70d21e05eee5ff1'
AXIS = 'experiments.task_axis_even_views_20261116'
AUX = 'experiments.auxiliary_objective_attribution_20261115'
V3 = 'experiments.conditional_information_momentum_20261102_v3'
DATA = V3+'.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.audited_data'
BATCH = 40960
ANCHORS = (10, 50)
DIAGNOSED = (1, 10, 25, 40, 50)
LOSSES = ('loss', 'clean_loss', 'view_loss')
STATE = ('model', 'ema', 'optimizer', 'rng', 'loader')
SEEDS = (2022, 2023, 2024, 2025, 2026)
DATASETS = ('movielens', 'kuairand')
FEATURES_HASH = {
    'movielens': '7918f578ae4ace8f0a008634f0b42c019762a32aeb47d390507ef028440719f2',
    'kuairand': '24bd2507d014b33b01dda52d67e9ee2e9a818e6ff5a8382dbba4468691f2fa87',
}


class IdentityError(RuntimeError):
    pass


def require(condition, *details):
    if not condition:
        raise IdentityError(' / '.join(map(str, details)))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, path, 'file hash')
    return json.loads(raw)


def git_blobs(root, commit, files):
    args = ['git', '-C', str(root), 'ls-tree', '-r', '-z', commit, '--', *(v['path'] for v in files)]
    rows = subprocess.check_output(args).decode().split('\0')
    return {path: meta.split()[2] for row in rows if row for meta, path in [row.split('\t', 1)]}


class Source:
    def __init__(self, root=HISTORICAL):
        self.root = root.resolve()
        require(sys.dont_write_bytecode, 'Use Python -B')
        require(sha(REPORT/'REPLAY_DESIGN_SPECIFICATION.md') == DESIGN_HASH, 'replay design hash')
        self.s0 = read(REPORT/'S0_SOURCE_STATE_MANIFEST.json', S0_HASH)
        self.info = info = self.s0['exp075']
        formal = info['formal']
        self.attempt = self.root/info['attempt_relative_path']
        receipt = read(self.attempt/'RESOURCE_1_SUPERSESSION.json', formal['receipt_file_sha256'])
        source = receipt['source_manifest']
        self.run = receipt['run_manifest']
        require(receipt['status'] == 'REVIEWED' and receipt['test_accessed'] is False, 'formal receipt')
        require(digest(self.run) == formal['run_manifest_canonical_json_sha256'], 'formal run manifest')
        files = source['files']
        require(len(files) == 79 and len({v['path'] for v in files}) == 79, 'formal source count')
        require(digest(files) == source['sha256'] == self.run['source_hash'] == SOURCE_HASH, 'formal source aggregate')
        commits = (FORMAL_COMMIT, self.s0['historical_workspace_head'])
        formal_blobs, head_blobs = (git_blobs(self.root, commit, files) for commit in commits)
        self.files = {}
        for entry in files:
            relative = entry['path']
            path = self.root/relative
            require(path.resolve() == path, path, 'source resolves outside exact location')
            raw = path.read_bytes()
            blob = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            require(hashlib.sha256(raw).hexdigest() == entry['sha256'], path, 'source byte hash')
            require(blob == formal_blobs[relative] == head_blobs[relative], path, 'Git blob')
            self.files[relative] = {**entry, 'absolute_path': str(path), 'git_blob': blob}
        self.commits = list(commits)
        self.review = read(self.root/formal['worker_review_path'], formal['worker_review_sha256'])
        require(self.review['verdict'] == 'PASS' and self.review['source_hash'] == SOURCE_HASH, 'formal worker review')
        dispatch = read(self.attempt/'dispatch.json', formal['dispatch_file_sha256'])
        report = read(self.attempt/'COMPLETE_RUNNER_REPORT.json', formal['complete_runner_report_sha256'])
        self.dispatch = {j['key']: j for j in dispatch['jobs']}
        self.initials = read(self.attempt/'reused_reference_index.json')
        require(digest(self.initials) == self.run['controls_index_hash'], 'historical initial/order index')
        require(len(self.dispatch) == report['complete'] == formal['new_trajectories'] and
                report['source_hash'] == SOURCE_HASH and report['test_accessed'] is False and
                dispatch['test_accessed'] is False, 'formal completion roster')
        self.archive = read(self.attempt/'RAW_RUNS_MANIFEST.json', info['archive']['manifest_sha256'])
        require(self.archive['archive_sha256'] == info['archive']['validated_archive_sha256'] and
                self.archive['model_or_optimizer_files_included'] is False, 'archive identity')
        self.receipts = {e['path']: e['sha256'] for e in self.archive['files']}
        self.bind_modules()

    def bind_modules(self):
        # Explicitly pin the namespace package even when the RV root is on sys.path.
        namespace = sys.modules.get('experiments')
        if namespace is None:
            from types import ModuleType
            namespace = ModuleType('experiments')
            namespace.__path__ = [str(self.root/'experiments')]
            sys.modules['experiments'] = namespace
        require(list(namespace.__path__) == [str(self.root/'experiments')], 'historical namespace already shadowed')
        self.core = importlib.import_module(AXIS+'.core')
        self.protocol = importlib.import_module(AXIS+'.protocol')
        self.data = importlib.import_module(DATA)
        self.modules = {}
        for name, module in list(sys.modules.items()):
            if not name.startswith('experiments.'):
                continue
            path = Path(module.__file__).resolve() if getattr(module, '__file__', None) else None
            if path is None:
                require(all(Path(p).resolve().is_relative_to(self.root) for p in module.__path__),
                        name, 'namespace outside historical root')
                continue
            require(path.is_relative_to(self.root), name, 'import outside historical root')
            relative = str(path.relative_to(self.root))
            require(relative in self.files, name, 'not in formal source packet')
            self.modules[name] = self.files[relative]

    def train_bundle(self, dataset):
        info = self.info['datasets'][dataset]
        original = read(self.root/info['exp075_manifest_path'], info['exp075_manifest_sha256'])
        p = self.protocol.load_protocol()['datasets'][dataset]
        expected = p['source']
        raw = Path(info['raw_path'])
        require(str(raw) == p['csv'] and sha(raw) == expected['raw_sha256'] ==
                info['verified_raw_sha256'] == original['raw_sha256'], dataset, 'raw CSV')
        require(digest(expected) == info['exp075_source_data_config_hash'], dataset, 'source data config')
        directory = Path(info['train_only_cache_verified'])
        feature_path = directory/'features.json'
        schema = read(feature_path, FEATURES_HASH[dataset])
        for key in ('columns', 'dense_columns', 'sparse_columns'):
            schema[key] = tuple(schema[key])
        features = self.data.FeatureSchema(**schema)
        require(features.dataset == dataset and features.domain_column == features.columns[-1] and
                features.encoder_hash == info['encoder_hash'] == expected['encoder_hash'] == original['encoder_hash'] and
                features.scaler_hash == info['scaler_hash'] == expected['scaler_hash'] == original['scaler_hash'],
                dataset, 'schema identities')
        paths = [directory/f'{name}.npy' for name in ('train_x', 'train_y', 'train_row_ids')]
        x, y, ids = (np.load(path, mmap_mode='r', allow_pickle=False) for path in paths)
        n = info['train_rows']
        require(x.shape == (n, len(features.columns)) and y.shape == (n, 2) and ids.shape == (n,) and
                x.dtype == y.dtype == np.float32 and ids.dtype == np.int64, dataset, 'Train dtype/shape')
        hashes = dict(train_x=self.data.array_hash(x), train_y=self.data.array_hash(y),
                      train_row_ids=self.data.row_ids_hash(ids))
        for key in ('train_x', 'train_y'):
            require(hashes[key] == info[key+'_array_hash'] == expected['array_hashes'][key] ==
                    original['array_hashes'][key], dataset, key)
        fingerprint = self.data.split_row_fingerprint(x, y, ids)
        require(hashes['train_row_ids'] == info['train_row_ids_hash'] == expected['split_row_id_hashes']['train'] ==
                original['split_row_id_hashes']['train'], dataset, 'ordered Train IDs')
        require(fingerprint == info['train_ordered_row_fingerprint'] == expected['split_row_fingerprints']['train'] ==
                original['split_row_fingerprints']['train'], dataset, 'Train fingerprint')
        domains = [int(np.count_nonzero(x[:, -1] == d)) for d in range(3)]
        require(domains == info['train_domain_counts'] and sum(domains) == n and
                original['split_rows']['train'] == n and n % BATCH == info['tail_rows'], dataset, 'natural Train support')
        bundle = SimpleNamespace(features=features, train_x=x, train_y=y, train_row_ids=ids)
        return bundle, dict(split=info['split_id'], data_opened=[str(feature_path), *map(str, paths)],
                            raw_path=str(raw), raw_sha256=info['verified_raw_sha256'], arrays=hashes,
                            features=features.as_dict(), features_sha256=sha(feature_path),
                            train_ordered_row_fingerprint=fingerprint, rows=n, domains=domains, tail=n % BATCH)

    def trajectory(self, dataset, arm, seed):
        job = self.protocol.job(dataset, arm, seed, SOURCE_HASH)
        key = job['key']
        endpoint = next(r for r in self.info['even_iid2_endpoint_fingerprints']
                        if (r['dataset'], r['arm'], r['seed']) == (dataset, arm, seed))
        require(endpoint['run_key'] == key and endpoint['config_hash'] == job['config_hash'], key, 'S0 run identity')
        result_path = endpoint['result_path_relative_to_attempt']
        result = read(self.attempt/result_path, self.receipts[result_path])
        disk_job = read(self.attempt/'jobs'/f'{key}.json')
        require(job == self.dispatch[key] == result['job'] == disk_job, key, 'formal job')
        c = job['config']
        step = c['steps_per_epoch']*50
        require(result['global_step'] == step and result['epochs'] == 50 and
                result['counts'] == dict(optimizer_updates=step, ema_updates=step) and
                result['test_accessed'] is False and
                result['initial_hash'] == self.initials['initial_hashes'][f'{dataset}/{seed}'], key, 'formal result')
        epochs = {}
        for rel, hash_value in self.receipts.items():
            path = Path(rel)
            if not rel.startswith(f'runs/{key}/') or not path.name.startswith('epoch_'):
                continue
            record = read(self.attempt/path, hash_value)
            epoch = record['epoch']
            require(epoch not in epochs, key, epoch, 'ambiguous acknowledged epoch in archive')
            require(record['global_step'] == epoch*c['steps_per_epoch'] and record['source_hash'] == SOURCE_HASH and
                    record['test_accessed'] is False and
                    record['epoch_order_hash'] == self.initials['epoch_order_hashes'][f'{dataset}/{seed}/{epoch}'],
                    key, epoch, 'formal epoch')
            epochs[epoch] = record
            for anchor in endpoint['endpoints'].values():
                if anchor['path_relative_to_attempt'] == rel:
                    require(hash_value == anchor['archive_member_sha256'] and
                            all(record[k] == anchor[k] for k in anchor if k in record), rel, 'S0 endpoint')
        require(set(epochs) == set(range(1, 51)), key, 'epoch coverage')
        for kind, epoch in result['selected_epochs'].items():
            field = 'model_hash' if kind == 'online' else 'ema_hash'
            require(epochs[epoch][field] == result['selected_hashes'][kind] ==
                    epochs[epoch]['selected_hashes'][kind], key, kind, 'selected receipt')
        require(result['final_hashes'] == dict(online=epochs[50]['model_hash'], fixed_ema=epochs[50]['ema_hash']) and
                result['optimizer_hash'] == epochs[50]['optimizer_hash'], key, 'final receipt')
        return job, result, epochs

    def batches(self, archived):
        relative = archived['support_log']
        path = self.attempt/relative
        require(sha(path) == self.receipts[relative] == archived['support_log_sha256'], path, 'batch receipt')
        with gzip.open(path, 'rt') as stream:
            return [json.loads(line) for line in stream]
