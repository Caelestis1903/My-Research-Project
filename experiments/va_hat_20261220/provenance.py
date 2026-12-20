"""Registered VA-HAT profiles and authenticated Train/Validation provenance."""
import csv
import subprocess
import sys
from functools import cache
from pathlib import Path

from experiments.m3oe_havat_hpo_test_r10_20261216 import provenance as r10
from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7
from experiments.m3oe_havat_r5_20261215 import provenance as r5

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "research_report/26-12-20"
DESIGN = REPORT / "DESIGN.md"
GLOBAL_FREEZE = REPORT / "VALIDATION_SELECTION_FROZEN.json"
PYTHON = Path("/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python")
HISTORICAL_ROOT = Path("/home/xzf/Code/phase0-3")
DEPENDENCY_ROOT = Path("/home_new/xzf/scheme1_decoupled_anchor_20261209")
HISTORICAL_REPORT = r10.REPORT
HISTORICAL_FREEZE_HASH = "ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89"
HISTORICAL_SOURCE_HASH = "a47dbd0b89d8e5d64c9f085e90c01fe7c3395d67edda4c664d8ef63edd9c3196"
HISTORICAL_VAL_TABLE_SHA = "61e630b9837ee9a32d2a9d9860627c24f3e1623830ed26bb4b5a5b66994b6791"
INPUT_ROOT = r7.INPUT_ROOT
PROFILES = ("KR_R5", "ML_A00", "ML_7R")
SEEDS = (2022, 2023, 2024, 2025, 2026)
READOUTS = ONLINE, FAST, TEACHER = ("online", "ema_fast", "ema_teacher")
EPOCHS = range(1, 51)
KUAI, ML = DATASETS = ("kuairand", "movielens")
PARAM_COUNTS = r10.PARAM_COUNTS
NONDOMAIN_DIM, TRAIN_ROWS = r7.NONDOMAIN_DIM, r7.EXPOSURE
DATA_HASH, DATA_PINS = r7.DATA_HASH, r7.DATA_PINS
CELLS, METRICS, COUNTS = r7.CELLS, r7.METRICS, r7.COUNTS
VERSION = HERE.name
digest, sha_file, read_json, write_json, require = r7.digest, r7.sha_file, r7.read_json, r7.write_json, r7.require

REPLAY_ARMS = {"KR_R5": "KR_R5_DEFAULT", "ML_A00": "ML_A00_HAVAT_005", "ML_7R": "ML_7R_DEFAULT"}
LOCAL_SOURCES = (
    "provenance.py", "models.py", "worker.py", "examples/train.py", "check_algorithm.py",
    "diagnostics.py", "build_tables.py", "check_tables.py", "selection.py", "dispatch.py",
    "test_evaluation.py", "check_ops.py",
)
STOP_MARKERS = tuple(
    root / directory / marker
    for root in (ROOT, HISTORICAL_ROOT, HISTORICAL_ROOT.with_name("phase0-3_tvg_rm_20261116"))
    for directory in (Path("."), Path("artifacts"), Path("artifacts") / VERSION,
                      Path("experiments"), Path("experiments") / VERSION,
                      Path("research_report"), Path("research_report") / "26-12-20",
                      Path("research_report") / VERSION)
    for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
)


def roster():
    keys = []
    for profile in PROFILES:
        mechanisms = range(2, 7) if profile == "ML_7R" else range(9)
        for arm in mechanisms:
            settings = ("BASE", "EPS_UP", "LAM_UP") if profile != "ML_7R" and arm in (1, 2, 4, 5) else ("BASE",)
            keys.extend((profile, f"A{arm}_{setting}", seed) for setting in settings for seed in SEEDS)
    return tuple(keys)


def config(key):
    profile, arm_variant, seed = key
    require(key in roster(), f"Unregistered trajectory: {key}")
    mechanism, setting = arm_variant.split("_", 1)
    historical = REPLAY_ARMS[profile]
    dataset = KUAI if profile == "KR_R5" else ML
    recipe = r10.config((dataset, historical, seed))
    eps_rel = recipe["eps_rel"]
    if setting == "EPS_UP":
        eps_rel = .13 if dataset == KUAI else .10
    return dict(
        profile=profile, dataset=dataset, arm_variant=arm_variant, mechanism=mechanism,
        parameter_setting=setting, seed=seed, batch_size=recipe["batch_size"],
        eval_batch_size=recipe["eval_batch_size"], epochs=50,
        lr=recipe["lr"], weight_decay=recipe["weight_decay"], betas=recipe["betas"],
        eps=recipe["eps"], adam_backend=recipe["adam_backend"], dropout=recipe["dropout"],
        rho_fast=recipe["rho_fast"], rho_teacher=recipe["rho_fast"] if mechanism == "A8" else recipe["rho_teacher"],
        eps_rel=eps_rel, lambda_max=0. if mechanism == "A0" else (2. if setting == "LAM_UP" else 1.),
        xi=.01, non_domain_width=NONDOMAIN_DIM[dataset], steps_per_epoch=recipe["steps_per_epoch"],
        tail_rows=recipe["tail_rows"], train_rows=TRAIN_ROWS[dataset],
        expected_updates=recipe["expected_updates"], parameter_count=PARAM_COUNTS[dataset],
        diagnostics=setting == "BASE", historical_arm=historical if arm_variant == "A5_BASE" else None,
        precision="float32", amp=False, tf32=False, regularizer="none", dombal=False,
        split="validation", temperature=1.,
    )


def historical_key(key):
    profile, _, seed = key
    return (KUAI if profile == "KR_R5" else ML, REPLAY_ARMS[profile], seed)


def expected_init(key):
    return r10.expected_init(historical_key(key))


def expected_order(key):
    return r10.expected_order(historical_key(key))


def order_generator(key):
    return r10.order_generator(historical_key(key))


def epoch_order(key, epoch, bundle, generator):
    return r10.epoch_order(historical_key(key), epoch, bundle, generator)


def stop_marker():
    return next((str(path) for path in STOP_MARKERS if path.exists()), None)


def run_root(key):
    return REPORT / "runs" / key[0] / key[1] / f"s{key[2]}"


def key_id(key):
    return f"{key[0]}/{key[1]}/s{key[2]}"


def validate_data_root(data_root):
    root = Path(data_root)
    require(root.is_absolute() and root.resolve() == INPUT_ROOT.resolve(),
            f"Expected frozen input root {INPUT_ROOT}")
    return root


@cache
def load_inputs(dataset):
    bundle = r7.load_inputs(dataset, validate_data_root(INPUT_ROOT))
    bundle.data_hash = DATA_HASH[dataset]
    return bundle


@cache
def historical_freeze():
    document = read_json(r10.GLOBAL_FREEZE)
    require(document["freeze_hash"] == HISTORICAL_FREEZE_HASH
            and digest({k: v for k, v in document.items() if k != "freeze_hash"}) == HISTORICAL_FREEZE_HASH
            and document["split"] == "validation" and document["test_access_count"] == 0,
            "R10 frozen Validation selection identity differs")
    require(digest(document["sources"]) == document["source_hash"], "R10 historical source identity differs")
    return document


def _historical_source_path(name):
    # Match the explicit historical import path order. A pin for a runtime
    # dependency is checked at its actual origin, before the main repository.
    for root in (DEPENDENCY_ROOT, HISTORICAL_ROOT):
        path = root / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def verify_sources():
    historical = historical_freeze()["sources"]
    current = dict(historical)
    # R10's independently reviewed post-run aggregation patch is the sole
    # changed historical source. The frozen training manifest stays intact.
    current[f"experiments/{r10.VERSION}/build_tables.py"] = "691c6e326eb8adf01cc23c594769fb79fe7cbfae3f6ed5090b22a53bf607a435"
    require(digest(current) == HISTORICAL_SOURCE_HASH, "R10 post-aggregation source identity differs")
    sources = {}
    for name, expected in current.items():
        path = _historical_source_path(name)
        require(sha_file(path) == expected, f"Historical source differs: {path}")
        sources[str(path)] = expected
    r7.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(f"experiments.{VERSION}.") and (origin := getattr(module, "__file__", None)):
            require(Path(origin).resolve().is_relative_to(HERE), f"Unexpected current import origin: {origin}")
    for name in LOCAL_SOURCES:
        path = HERE / name
        sources[str(path)] = sha_file(path)
    require(sha_file(DESIGN) == "8578b666f43b2ce529b84be88a393dcac03b8ab16049b93e0b255607730f779f",
            "Approved design changed")
    sources[str(DESIGN)] = sha_file(DESIGN)
    return sources


@cache
def historical_validation_rows():
    path = HISTORICAL_REPORT / "tables/validation_selected.csv"
    require(sha_file(path) == HISTORICAL_VAL_TABLE_SHA, "R10 Validation table SHA differs")
    with path.open(newline="") as stream:
        out = {}
        for row in csv.DictReader(stream):
            key = row["dataset"], row["arm"], int(row["seed"]), row["readout"]
            require(key not in out and row["split"] == "validation" and row["test_access_count"] == "0"
                    and row["freeze_hash"] == HISTORICAL_FREEZE_HASH, f"Unexpected R10 Validation row: {key}")
            out[key] = row
    return out


@cache
def historical_reference(key):
    hk = historical_key(key)
    document = historical_freeze()
    frozen = next(row for row in document["trajectories"] if tuple(row["key"]) == hk)
    receipt_path = Path(frozen["path"]) / "validation_frozen.json"
    require(receipt_path.is_relative_to(HISTORICAL_REPORT / "runs")
            and sha_file(receipt_path) == frozen["receipt_sha256"], f"R10 Validation receipt differs: {hk}")
    receipt = read_json(receipt_path)
    require(receipt["selected"] == frozen["selected"] and receipt["source_hash"] == document["source_hash"]
            and receipt["data_hash"] == DATA_HASH[hk[0]] and receipt["row_order_digest"] == expected_order(key)
            and receipt["init_hash"] == expected_init(key) and receipt["test_access_count"] == 0,
            f"R10 replay identity differs: {hk}")
    expected = {}
    for role in READOUTS:
        endpoint = frozen["selected"][role]
        row = historical_validation_rows()[(*hk, role)]
        epoch = endpoint["selected_epoch"]
        epoch_path = receipt_path.parent / f"epoch_{epoch:03d}.json"
        require(sha_file(epoch_path) == receipt["epoch_sha256"][str(epoch)], "R10 selected epoch receipt differs")
        epoch_document = read_json(epoch_path)
        kernel = epoch_document["evaluation_kernel"]
        require(epoch == int(row["selected_epoch"]) and endpoint["selected_model_hash"] == row["selected_model_hash"]
                and all(value == float(row[field]) for field, value in endpoint["metrics"].items())
                and epoch_document["evaluations"][role] == dict(endpoint["metrics"], model_hash=endpoint["selected_model_hash"])
                and kernel == row["evaluation_kernel"], f"R10 selected Validation row differs: {hk}/{role}")
        expected[role] = (endpoint, kernel)
    return expected, receipt_path, frozen["receipt_sha256"]


def historical_parity(key, selected):
    if config(key)["historical_arm"] is None:
        return None
    from .models import eval_kernel

    expected, path, sha = historical_reference(key)
    out = {}
    for role, (ref, kernel) in expected.items():
        actual = selected[role]
        differences = {}
        for field in ("selected_epoch", "selected_model_hash", "component_hashes", "component_roles", "readout"):
            if actual[field] != ref[field]:
                differences[field] = {"expected": ref[field], "actual": actual[field]}
        for field in ref["metrics"].keys() | actual["metrics"].keys():
            old, new = ref["metrics"].get(field), actual["metrics"].get(field)
            if new != old:
                differences[field] = {"expected": old, "actual": new}
        actual_kernel = eval_kernel(config(key)["dataset"], actual["selected_epoch"])
        if actual_kernel != kernel:
            differences["evaluation_kernel"] = {"expected": kernel, "actual": actual_kernel}
        out[role] = dict(passed=not differences, selected_epoch=ref["selected_epoch"],
                         selected_model_hash=ref["selected_model_hash"], evaluation_kernel=kernel,
                         metrics=ref["metrics"], differences=differences)
    return dict(passed=all(record["passed"] for record in out.values()),
                historical_arm=config(key)["historical_arm"], reference_path=str(path),
                reference_sha256=sha, freeze_path=str(r10.GLOBAL_FREEZE),
                freeze_hash=HISTORICAL_FREEZE_HASH, readouts=out)


def runtime_identity():
    import platform
    import torch

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    return dict(python=platform.python_version(), interpreter=str(Path(sys.executable).resolve()),
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                driver=sorted(set(driver)), lock_sha256=sha_file(ROOT / "requirements-phase0-3.lock"))


def preflight_inputs():
    sources = verify_sources()
    require(len(roster()) == 195 and len(set(roster())) == 195, "Registered roster differs")
    for dataset in DATASETS:
        load_inputs(dataset)
    for profile in PROFILES:
        for seed in SEEDS:
            historical_reference((profile, "A5_BASE", seed))
    wd = r10.wd_reference()
    require(wd["test_access_count"] == 0, "Clean WD reference had Test exposure")
    for seed in SEEDS:
        record = wd["references"][r5.WD][str(seed)]
        key = ("KR_R5", "A5_BASE", seed)
        require(record["init_hash"] == expected_init(key)
                and digest(record["row_order_hashes"]) == expected_order(key), "KR reference order or init differs")
        for epoch in (1, 3):
            r5.fixed1_epoch_reference(record, epoch)
    return sources
