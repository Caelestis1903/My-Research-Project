"""Bind Stage 2.1 to the frozen source, input, and Validation identities."""
import csv
import hashlib
import json
import math
import subprocess
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205.provenance import (
    array_hash, row_ids_hash, split_row_fingerprint,
)
from experiments.kuairand_step2_20261207 import worker as exp086

from .config import EPOCHS, HG_WD0, INPUT_ROOT, M3_ARM, RHO_EQUIV, RHO_FAST, SEEDS, TRAIN_ROWS, UPDATES

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
KR_SRC = Path("/home_new/xzf/kuairand_diagnosis_20261205")
GA_SRC = Path("/home/xzf/Code/phase0-3_gaussian_coverage")
EXP068_SRC = Path("/home/xzf/Code/phase0-3_overnight_ab")
EXP085_DIR = "kuairand_diagnosis_20261205"
EXP086_DIR = "kuairand_step2_20261207"
BASE_FILE = f"experiments/{EXP085_DIR}/train.py"
STEP_FILE = f"experiments/{EXP086_DIR}/worker.py"
STEP_ENTRY = f"experiments/{EXP086_DIR}/examples/train.py"
RUN_CLOSURE_MANIFEST = WORKSPACE / "research_report" / HERE.name / "RUN_CLOSURE.json"
GA31_DIR = ("experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/"
            "gradient_aug_20261031_v2/vendor_ga31")
EXP085_CLOSURE = "b8393052767af0f8520ef6565c48f8aa7c8ed7d8ca87352198960d3a2c8c6dc6"
EXP086_CLOSURE = "b973bb0d71dde042e3dbc24b79bf9bb78209657548f4d6b4dd173d58f8cf61bc"
DATA_MANIFEST_SHA = "dcc4590fd4ddd7696b0a3e3d41a59ce6a0fb14ce1f855acb6cef94afed1f2119"
ML_DATA_HASH = "1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b"
ML_FILES = {
    "train_x.npy": "d2f7ed6ac13360d2b2a1bd468bb6c3db4fc4beb98075c0cc6ba98d63c1e113c2",
    "train_y.npy": "d69a0f802ca56182ff59393c69ce5fed89fdd647cd4c257a60129b6675912d8f",
    "train_row_ids.npy": "cce56fbd1b15bb6708b3d6912aaf0056bedadeac388609c0d0c3f0bd310b2471",
    "validation_x.npy": "e700a7dfc6912038f04e356cff2ca0f86e97ac973cd3653a163bc63750fb31fa",
    "validation_y.npy": "dd79e306077a791e7395061d5045b9dc272020f650067afa66500d12786986fd",
    "validation_row_ids.npy": "5930142ad14d8674fdd5af27188db1675466a5fa383d46f821b7ca232c173a51",
}
HISTORIES = {
    M3_ARM: (EXP086_DIR, "S2_M3_WD", ("online", "ema_fast")),
    HG_WD0: (EXP085_DIR, baseline.HG, ("online", "ema_fast", "ema_equiv")),
}
ARCHIVES = {
    M3_ARM: "872037a92ed70f0751736646745cdcf3f79316f0",
    HG_WD0: "ece7133ad3f262d99ea72a8ed3604496dbcdacbb",
}
EXP068_CURVES = GA_SRC / "research_reports/2026-11-03_overnight_AB/VALIDATION_CURVES.csv.zst"
EXP069_CURVES = GA_SRC / "research_reports/2026-11-04_gaussian_domain_coverage/VALIDATION_CURVES.csv"
CURVES_SHA = {
    EXP068_CURVES: "f402dcb76cdcb54892776fb520b2747d7c4906200d50959eac3ed2a01ad2d57d",
    EXP069_CURVES: "ac62eb75319b066e25af906445966c5e69dcab61272a6eaa5f934579a6772a71",
}


def read_json(path):
    return json.loads(path.read_text())


def pinned_file(path, expected):
    if path.is_symlink() or baseline.sha_file(path) != expected:
        raise ValueError(f"Frozen SHA-256 differs: {path}")
    return expected


def run_closure_paths():
    """Return the repository source paths that have to match the reviewed manifest."""
    here = HERE.relative_to(WORKSPACE)
    exp085 = Path("experiments") / EXP085_DIR
    paths = {here / name for name in ("source.py", "config.py", "worker.py", "examples/train.py",
                                     "readouts.py", "diagnostics.py", "preconditioner.py",
                                     "dispatch.py", "build_tables.py")}
    paths.update(exp085 / name for name in ("train.py", "provenance.py", "sources.py",
                                            "SOURCE_LOCK.json", "build_tables.py"))
    paths.update(Path(name) for name in (
        *baseline.LOCK["runtime_source_files"], STEP_FILE, STEP_ENTRY, f"{GA31_DIR}/utils/data.py",
    ))
    for relative in tuple(paths):
        paths.update(parent / "__init__.py" for parent in relative.parents
                     if parent.parts and (WORKSPACE / parent / "__init__.py").exists())
    return {str(relative): WORKSPACE / relative for relative in sorted(paths)}


def _verified_run_closure():
    if RUN_CLOSURE_MANIFEST.is_symlink() or not RUN_CLOSURE_MANIFEST.is_file():
        raise ValueError(f"Reviewed run closure manifest required: {RUN_CLOSURE_MANIFEST}")
    payload = RUN_CLOSURE_MANIFEST.read_bytes()
    expected = json.loads(payload)
    paths = run_closure_paths()
    if not isinstance(expected, dict) or expected.keys() != paths.keys():
        raise ValueError(f"Reviewed run closure manifest has different files: {RUN_CLOSURE_MANIFEST}")
    for name, path in paths.items():
        if path.resolve() != path:
            raise ValueError(f"Run closure path resolves outside its reviewed location: {path}")
        pinned_file(path, expected[name])
    for name, path in paths.items():
        if path.suffix == ".py":
            parts = Path(name).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            spec = find_spec(module)
            if spec is None or not spec.origin or Path(spec.origin).resolve() != path:
                raise ValueError(f"Run closure import does not resolve to {path}: {module}")
    return hashlib.sha256(payload).hexdigest(), {str(path): expected[name] for name, path in paths.items()}


def verified_run_closure():
    """Verify the reviewed manifest against actual paths and return its SHA-256."""
    return _verified_run_closure()[0]


def git_head(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def verify_sources():
    run_closure_sha256, files = _verified_run_closure()
    if (Path(baseline.__file__).resolve() != WORKSPACE / BASE_FILE
            or Path(exp086.__file__).resolve() != WORKSPACE / STEP_FILE):
        raise ValueError("EXP085 or EXP086 imported outside the isolated workspace")
    for name, expected in exp086.PINNED_BASE.items():
        pinned_file(WORKSPACE / "experiments" / EXP085_DIR / name, expected)
    a2 = baseline.verify_local_sources()
    wd = dict(a2)
    wd[STEP_FILE] = pinned_file(
        WORKSPACE / STEP_FILE, "b04ddcc78b119632fdeb5368e5e2e767dcffd17d30d46f62bc1ef31b52e10764"
    )
    wd[STEP_ENTRY] = baseline.sha_file(WORKSPACE / STEP_ENTRY)
    for sources, expected in ((a2, EXP085_CLOSURE), (wd, EXP086_CLOSURE)):
        if baseline.digest(sources) != expected:
            raise ValueError(f"Frozen EXP085/086 source closure differs: {expected}")
    for relative, sha in wd.items():
        pinned_file(KR_SRC / relative, sha)

    baseline.verify_recstudio(baseline.RECSTUDIO)
    for entry in baseline.LOCK["recstudio"]:
        files[str(baseline.RECSTUDIO / entry["path"])] = entry["sha256"]
    for history in baseline.LOCK["history"].values():
        for path, sha in history["sha256"].items():
            files[str(GA_SRC / path)] = pinned_file(GA_SRC / path, sha)

    commits = {str(root): git_head(root) for root in (WORKSPACE, KR_SRC, GA_SRC, EXP068_SRC)}
    for root, expected in (
            (GA_SRC, "c8675ae2923c15b6965884b140b5b646690cd95e"),
            (EXP068_SRC, "92a592418d3f11a588f1e628fbe9364ceab71e18")):
        if commits[str(root)] != expected:
            raise ValueError(f"Frozen source commit differs: {root}")
    return {"runtime_sources": files, "run_closure_sha256": run_closure_sha256,
            "worktree_commits": commits,
            "historical_train_commits": {
                "EXP085": "058a4be7b03315039480621c0052029c5e9826a0",
                "EXP086": "279a4f30fcf8267684fcc278f988eff4294b45e2",
                "RecStudio": "f08cca607e998e8be4c5e915a393346baffa71f6",
                "HyperGate": "fdc82e3f3feee23694a8123f91092615f977900e"},
            "source_hash": baseline.digest(files)}


def split_summary(x, y, features):
    domains = x[:, -1]
    if (not np.isin(domains, (0, 1, 2)).all() or not np.isin(y, (0, 1)).all()
            or not np.isfinite(x).all()):
        raise ValueError("Frozen data has invalid domains, features, or labels")
    rows, positives, joint = [], [], {}
    for domain in range(3):
        labels = y[domains == domain]
        rows.append(len(labels))
        positives.append(labels.sum(axis=0, dtype=np.int64).tolist())
        joint[str(domain)] = dict(zip(("00", "01", "10", "11"), np.bincount(
            (2 * labels[:, 0] + labels[:, 1]).astype(np.int64), minlength=4).tolist(), strict=True))
    negatives = [[count - positive for positive in pair] for count, pair in zip(rows, positives, strict=True)]
    if min(value for positive, negative in zip(positives, negatives, strict=True)
           for value in positive + negative) <= 0:
        raise ValueError("Frozen data is missing positive or negative task support")
    dense_ranges = {
        name: [float(x[:, index].min()), float(x[:, index].max())]
        for index, name in enumerate(features.columns) if name in features.dense_columns
    }
    return dict(rows=rows, positives=positives, negatives=negatives, joint=joint, dense_ranges=dense_ranges)


def manifest_for(data_root):
    if not data_root.is_absolute() or data_root.resolve() != INPUT_ROOT:
        raise ValueError(f"Expected frozen data root {INPUT_ROOT}")
    path = data_root / "DATA_MANIFEST.json"
    pinned_file(path, DATA_MANIFEST_SHA)
    return read_json(path)


def load_inputs(data_root):
    manifest = manifest_for(data_root)["kuairand"]
    bundle = baseline.load_inputs()
    bundle.summaries = {
        "train": split_summary(bundle.train_x, bundle.train_y, bundle.features),
        "validation": split_summary(bundle.val_x, bundle.val_y, bundle.features),
    }
    if (manifest["include_test"] or manifest["preprocessing_fit"] != "train_only"
            or bundle.summaries["train"]["joint"] != manifest["train_joint_labels"]):
        raise ValueError("Frozen KuaiRand manifest or Train support differs")
    return bundle


def verify_movielens(data_root):
    manifest = manifest_for(data_root)["movielens"]
    folder = data_root / "train_validation_inputs" / "movielens"
    features = read_json(folder / "features.json")
    if (manifest["data_hash"] != ML_DATA_HASH or manifest["include_test"]
            or manifest["preprocessing_fit"] != "train_only" or features != manifest["features"]
            or features["columns"][-1] != "domain_indicator"):
        raise ValueError("Frozen MovieLens identity or feature schema differs")
    summary = {}
    for split, prefix, rows in (("train", "train", 800167), ("validation", "val", 100021)):
        arrays = {}
        for suffix, shape, dtype in (("x", (rows, len(features["columns"])), "float32"),
                                     ("y", (rows, 2), "float32"), ("row_ids", (rows,), "int64")):
            name = f"{split}_{suffix}.npy"
            pinned_file(folder / name, ML_FILES[name])
            array = np.load(folder / name, mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != np.dtype(dtype):
                raise ValueError(f"Frozen MovieLens shape or dtype differs: {name}")
            if suffix == "row_ids":
                actual, expected = row_ids_hash(array), manifest["split_row_id_hashes"][split]
            else:
                actual, expected = array_hash(array), manifest["array_hashes"][f"{prefix}_{suffix}"]
            if actual != expected:
                raise ValueError(f"Frozen MovieLens canonical hash differs: {name}")
            arrays[suffix] = array
        x, y, ids = (arrays[key] for key in ("x", "y", "row_ids"))
        if split_row_fingerprint(x, y, ids) != manifest["split_row_fingerprints"][split]:
            raise ValueError(f"Frozen MovieLens row fingerprint differs: {split}")
        summary[split] = split_summary(x, y, SimpleNamespace(**features))
    if (summary["train"]["rows"] != [155949, 318599, 325619]
            or summary["train"]["joint"] != manifest["train_joint_labels"]):
        raise ValueError("Frozen MovieLens Train support differs")
    return {"data_hash": ML_DATA_HASH, "encoding": features, "files": ML_FILES, "summary": summary}


def metric_keys(row):
    return tuple(key for key in row if key.endswith(("_auc", "_logloss")))


def runtime_differences(current, reference):
    return {
        key: {"historical": reference[key], "current": current[key]}
        for key in ("device_uuid", "device_name", "cuda", "torch") if current[key] != reference[key]
    }


@cache
def archive_blobs(arm):
    directory, historical_arm, _ = HISTORIES[arm]
    subtree = Path("research_report") / directory / "runs" / historical_arm
    listing = subprocess.check_output(["git", "-C", str(KR_SRC), "ls-tree", "-r",
                                       ARCHIVES[arm], "--", str(subtree)], text=True)
    return {path: entry.split()[2] for entry, path in (line.split("\t") for line in listing.splitlines())}


def archived_bytes(arm, path):
    data = path.read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if archive_blobs(arm).get(str(path.relative_to(KR_SRC))) != oid:
        raise ValueError(f"Frozen historical Validation archive differs from {ARCHIVES[arm]}: {path}")
    return data


@cache
def historical_run(arm, seed):
    directory, historical_arm, readouts = HISTORIES[arm]
    path = KR_SRC / "research_report" / directory / "runs" / historical_arm / f"s{seed}" / "attempt1"
    manifest = json.loads(archived_bytes(arm, path / "run_manifest.json"))
    success = json.loads(archived_bytes(arm, path / "_SUCCESS.json"))
    identity = dict(arm=historical_arm, seed=seed, dataset="kuairand", split="validation",
                    data_hash=baseline.LOCK["data"]["data_hash"], test_access_count=0,
                    source_hash=EXP086_CLOSURE if arm == M3_ARM else EXP085_CLOSURE)
    if (any(receipt[key] != expected for receipt in (manifest, success) for key, expected in identity.items())
            or baseline.digest(manifest["local_sources"]) != identity["source_hash"]
            or manifest["init_hash"] != success["init_hash"]
            or not success["complete"] or success["epochs"] != EPOCHS
            or success["optimizer_steps"] != EPOCHS * UPDATES
            or success["exposure_rows"] != EPOCHS * TRAIN_ROWS):
        raise ValueError(f"Invalid historical Validation receipt: {path}")

    cfg = manifest["config"]
    required = dict(batch_size=1024, eval_batch_size=40960 if arm == M3_ARM else 512,
                    lr=.001, epochs=EPOCHS, weight_decay=1e-5 if arm == M3_ARM else 0.,
                    betas=[.9, .999], eps=1e-8, adam_backend={}, dropout=.3,
                    precision="float32", amp=False, tf32=False)
    rho = RHO_FAST if arm == M3_ARM else {"ema_fast": RHO_FAST, "ema_equiv": RHO_EQUIV}
    if any(cfg[key] != expected for key, expected in required.items()) or cfg["rho"] != rho:
        raise ValueError(f"Historical training or exact ema_equiv protocol differs: {path}")

    curve = path / "validation_epochs.csv"
    curve_bytes = archived_bytes(arm, curve)
    if hashlib.sha256(curve_bytes).hexdigest() != success["csv_sha256"]:
        raise ValueError(f"Frozen historical Validation curve differs from its completion receipt: {curve}")
    rows = list(csv.DictReader(curve_bytes.decode().splitlines()))
    index = {(int(row["epoch"]), row["readout"]): row for row in rows}
    coverage = {(epoch, readout) for epoch in range(1, EPOCHS+1) for readout in readouts}
    if set(index) != coverage or len(rows) != len(index) or len(rows) != success["row_count"]:
        raise ValueError(f"Incomplete historical Validation curve: {curve}")

    epochs = {}
    for epoch in range(1, EPOCHS+1):
        epoch_file = path / f"epoch_{epoch:03d}.json"
        epoch_rows = {row["readout"]: row for row in json.loads(archived_bytes(arm, epoch_file))["rows"]}
        if epoch_rows.keys() != set(readouts):
            raise ValueError(f"Incomplete historical epoch: {epoch_file}")
        epochs[epoch] = epoch_rows
        for readout, row in epoch_rows.items():
            csv_row = index[epoch, readout]
            if (any(row[key] != expected for key, expected in identity.items())
                    or any(str(row[key]) != csv_row[key] for key in
                           ("epoch", "init_hash", "model_hash", "row_order_hash", *metric_keys(row)))
                    or row["ema_updates"] != UPDATES or row["updates"] != UPDATES
                    or row["optimizer_steps"] != epoch * UPDATES or row["exposure_rows"] != TRAIN_ROWS
                    or row["train_objective"] != json.loads(csv_row["train_objective"])):
                raise ValueError(f"Historical epoch differs from signed curve: {epoch_file}/{readout}")
    best = baseline.best_by_readout(row for epoch in epochs.values() for row in epoch.values())
    if {name: {k: row[k] for k in ("epoch", "model_hash", "macro_auc")}
            for name, row in best.items()} != success["selected"]:
        raise ValueError(f"Historical independent peak receipt differs: {path}")
    for row in rows:
        epoch = best[row["readout"]]["epoch"]
        if int(row["best_epoch"]) != epoch or bool(int(row["selected"])) != (int(row["epoch"]) == epoch):
            raise ValueError(f"Historical selection columns differ: {curve}")
    return SimpleNamespace(path=path, manifest=manifest, success=success, epochs=epochs)


def verify_validation_references():
    for path, expected in CURVES_SHA.items():
        pinned_file(path, expected)
    output = subprocess.check_output(["zstd", "-dc", str(EXP068_CURVES)], text=True)
    exp068 = list(csv.DictReader(output.splitlines()))
    with EXP069_CURVES.open(newline="") as stream:
        exp069 = list(csv.DictReader(stream))
    series = {
        "/".join(key): [row for row in exp068
                        if (row["dataset"], row["arm"], row["model_kind"]) == key]
        for key in (("movielens", "A0", "online"), ("movielens", "A0", "fixed_ema"),
                    ("movielens", "HYPERGATE", ""), ("movielens", "Gaussian", "fixed_ema"),
                    ("kuairand", "A0", "fixed_ema"))
    }
    series["kuairand/G-D0/fixed_ema"] = [
        row for row in exp069 if row["arm"] == "G-D0" and row["estimator"] == "fixed_ema"
    ]
    coverage = {(seed, epoch) for seed in SEEDS for epoch in range(1, EPOCHS+1)}
    pairs = {}
    for name, rows in series.items():
        keyed = {(int(row["seed"]), int(row["epoch"])): row for row in rows}
        if set(keyed) != coverage or len(rows) != len(coverage):
            raise ValueError(f"Frozen dedicated Validation series coverage differs: {name}")
        for row in rows:
            if any(not math.isfinite(float(row[key])) for key in metric_keys(row)):
                raise ValueError(f"Frozen dedicated Validation result has invalid metric: {name}")
        pairs[name] = tuple(
            max((keyed[seed, epoch] for epoch in range(1, EPOCHS+1)),
                key=lambda row: (float(row["macro_auc"]), -int(row["epoch"]))) for seed in SEEDS
        )
    for name, expected, key, epoch in (
            ("movielens/A0/online", .7566651238, "macro_auc", None),
            ("movielens/HYPERGATE/", .7273820477, "macro_auc", EPOCHS),
            ("movielens/HYPERGATE/", .6144538237, "macro_logloss", EPOCHS),
            ("movielens/Gaussian/fixed_ema", .7595220144, "macro_auc", None)):
        selected = pairs[name] if epoch is None else [
            row for row in series[name] if int(row["epoch"]) == epoch
        ]
        actual = math.fsum(float(row[key]) for row in selected) / len(SEEDS)
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=5.1e-11):
            raise ValueError(f"Frozen Validation identity scalar differs: {name}/{key}/{epoch}")
    return {str(path): sha for path, sha in CURVES_SHA.items()}


def preflight(data_root, *, expected_run_closure=None):
    sources = verify_sources()
    if expected_run_closure is not None and expected_run_closure != sources["run_closure_sha256"]:
        raise ValueError("Worker run closure differs from dispatch")
    inputs = load_inputs(data_root)
    ml = verify_movielens(data_root)
    curves = verify_validation_references()
    references = {}
    for arm in HISTORIES:
        references[arm] = {}
        for seed in SEEDS:
            history = historical_run(arm, seed)
            references[arm][str(seed)] = {
                "path": str(history.path), "source_hash": history.manifest["source_hash"],
                "archive_commit": ARCHIVES[arm],
                "csv_sha256": history.success["csv_sha256"],
                "init_hash": history.manifest["init_hash"],
            }
    return inputs, {**sources, "data_manifest_sha256": DATA_MANIFEST_SHA,
                    "movielens_input": ml, "dedicated_validation_references": curves,
                    "historical_kuairand": references, "test_access_count": 0}
