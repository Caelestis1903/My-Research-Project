from contextlib import redirect_stdout
import sys
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.conditional_information_momentum_20261102_v3 import protocol as pair_protocol
from experiments.conditional_information_momentum_20261102_v3 import run as pair_run
from experiments.mdmt_history_information_20261103 import protocol as history
from experiments.overnight_ab_20261103.data_bridge import FeatureSchema
from experiments.overnight_ab_20261103.published_models import build_published
from experiments.overnight_ab_20261103.state import digest, state_digest


def read(name):
    return json.loads(Path(name).read_text())


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def head(path):
    return subprocess.check_output(("git", "-C", path, "rev-parse", "HEAD"), text=True).strip()


roots = {"RecStudio": Path("RecStudio").resolve(), "AutoIFS-pinned": Path("AutoIFS").resolve()}
for source, commit in {
    "HyperGate": "fdc82e3f3feee23694a8123f91092615f977900e",
    "RecStudio": "f08cca607e998e8be4c5e915a393346baffa71f6",
    "AutoIFS": "65fc27cdfad1eb6d7a4a2cc69cd31f61cc8e3d7e",
}.items():
    assert head(source) == commit

assert subprocess.check_output(
    ("git", "-C", "HyperGate", "ls-tree", "HEAD", "RecStudio"), text=True
).split()[2] == head("RecStudio")
source_root = Path("experiments/overnight_ab_20261103")
vendor_manifest = read(source_root / "vendor/sota2526/SOURCE_MANIFEST.json")
for item in vendor_manifest["external_dependency_files"]:
    path = roots[Path(item["source_root"]).name] / item["path"]
    content = path.read_bytes()
    assert file_sha(path) == item["sha256"]
    assert hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == item["git_blob"]
for item in vendor_manifest["files"]:
    assert file_sha(source_root / "vendor/sota2526" / item["vendored_path"]) == item["sha256"]

source_lock = read("SOURCE_LOCK.json")["actual_dependency_closure"]
assert digest(source_lock["files"]) == source_lock["sha256"]
source_hashes = {
    "mdmt_history_information_20261103": history.source_manifest()["sha256"],
    "conditional_information_momentum_20261102_v3": pair_run.source_manifest()["sha256"],
}
locks = {
    arm: read(f"IMPLEMENTATION_LOCK_{family}.json")["source"]
    for arm, family in (
        ("AUTOIFS", "A_AUTOIFS"), ("HYPERGATE", "A_HYPERGATE"),
        ("C_MIX_P01_SERIAL_V1", "B_CP"),
    )
}
for lock in [source_lock, *locks.values()]:
    assert digest(lock["files"]) == lock["sha256"]
    for item in lock["files"]:
        path = Path(item["path"])
        if path.name in source_hashes:
            identity = source_hashes[path.name]
        elif path.is_absolute():
            path = roots[path.parts[3]] / Path(*path.parts[4:])
            identity = file_sha(path)
        else:
            identity = file_sha(source_root / path)
        assert identity == item["sha256"], item["path"]

prepared = read("PREPARED.json")
frozen = read("CONFIGURATION_FROZEN.json")
schemas = read("DATA_MANIFEST.json")
assert schemas == frozen["data"]
data_fields = ("raw_sha256", "array_hashes", "split_row_id_hashes", "encoder_hash",
               "scaler_hash", "train_domain_counts", "split_rows")
torch.set_num_threads(1)
torch.manual_seed(2022)
counts = {}
with tarfile.open("scalars.tar.gz") as archive:
    for dataset, schema in schemas.items():
        bundle = SimpleNamespace(dataset=dataset, features=FeatureSchema(**schema["features"]),
                                 domain_num=3, task_num=2)
        spec = history.load_protocol()["datasets"][dataset]["source"]
        assert all(schema[key] == spec[key] for key in data_fields)
        data_hash = digest({key: schema[key] for key in data_fields})
        backbone = history.make_model(bundle, spec)
        pair_spec = pair_protocol.load_protocol()["datasets"][dataset]["source"]
        assert pair_spec == spec
        pair_model = pair_protocol.make_model(bundle, pair_spec)
        hist_shape = {name: tuple(p.shape) for name, p in backbone.named_parameters()}
        assert hist_shape == {name: tuple(p.shape) for name, p in pair_model.named_parameters()}
        registered = sum(p.numel() for p in backbone.parameters())
        trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        for arm, job in ((j["arm"], j) for j in prepared["jobs"] if j["dataset"] == dataset and
                         j["seed"] == 2022 and j["arm"] in locks):
            assert job["data_hash"] == data_hash and job["source_hash"] == locks[arm]["sha256"]
            assert digest(job["config"]) == job["config_hash"]
            if arm == "C_MIX_P01_SERIAL_V1":
                member = f"artifacts/mdmt_overnight_ab_20261103/attempt1/runs/{job['job_id']}/launch_1/epoch_001.json"
                epoch = json.load(archive.extractfile(member))
                manifest = epoch["parameter_manifest"]
                assert state_digest(manifest) == epoch["parameter_manifest_hash"]
                assert {item["name"]: tuple(item["shape"]) for item in manifest} == hist_shape
                assert sum(item["numel"] for item in manifest) == registered
                counts[(dataset, arm)] = (registered, trainable, None, "archived CP epoch parameter manifest")
                continue
            config = dict(job["config"])
            config["source_root"] = roots[Path(config["source_root"]).name]
            with redirect_stdout(sys.stderr):
                model = build_published(arm, bundle, job["seed"], config)
            assert all(p.device.type == "cpu" for p in model.parameters())
            count = sum(p.numel() for p in model.parameters())
            start_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            reuse_trainable = None
            if arm == "AUTOIFS":
                model.freeze_gate()
                reuse_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                assert sum(p.numel() for p in model.parameters()) == count
            counts[(dataset, arm)] = (count, start_trainable, reuse_trainable, "original CPU build_published factory")
        for arm in ("A0", "GAUSSIAN_A1", "C_MIX", "P01"):
            source = "original fixed1 CPU backbone factory" if arm in ("A0","GAUSSIAN_A1") else "original CPU history/pair factory"
            counts[(dataset, arm)] = (registered, trainable, None, source)

print(json.dumps({"/".join(key): value for key,value in sorted(counts.items())}, indent=2))
