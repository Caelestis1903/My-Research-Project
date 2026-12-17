"""Frozen R10 experiment inputs, recipe identities and reference gates."""

import csv
import hashlib
import json
import os
from functools import cache
from pathlib import Path

from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7
from experiments.m3oe_havat_cur_asam_r8_20261215 import provenance as r8
from experiments.m3oe_havat_r5_20261215 import provenance as r5

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "research_report" / HERE.name
INSTANCE = ROOT / "research_automation/runs/m3oe-pert-hist-20261214"
ROUND = INSTANCE / "rounds/r017_9ca1f0"
PROMPT = ROUND / "prompt.md"
DESIGN = REPORT / "DESIGN.md"
PLAN = REPORT / "r10_plan.json"
GLOBAL_FREEZE = REPORT / "VALIDATION_SELECTION_FROZEN.json"
VERSION = HERE.name
APPROVALS = ("DEC-019", "DEC-020", "DEC-021")
DOCUMENTS = {
    DESIGN: "57038efc1852657a4641c7c8bf738e561e374a65490a27c2274c4519e1ef789a",
    PLAN: "ce406ab47b98d41dea4b910c45a31874b3b661f5a20b9d0ef4c99bdc5ed2de81",
    PROMPT: "d1af63f20f2eb76a284b9c789174f9ab7f5ab76deaa310ec7447108912000043",
}
LOCAL_SOURCES = (
    "provenance.py", "models.py", "worker.py", "selection.py", "test_evaluation.py",
    "examples/train.py", "dispatch.py", "check_training.py", "build_tables.py",
)
R5_SOURCE_PINS = {
    "worker.py": "bae7cf036394ec0dac985415f6ce622bdec536cfe43246734a8d44661cdd2b6c",
    "models.py": "79f76143230da5e00a07463a0c7e2cf25cda0ca11be117e89e6fca68c50d7b15",
    "provenance.py": "7142096f621ae9e50704148535c5c259a3deaaa6a6b1c4e0d208b3c7d7274543",
}
KUAI, ML = DATASETS = ("kuairand", "movielens")
READOUTS = ONLINE, FAST, TEACHER, SLOW, MH = ("online", "ema_fast", "ema_teacher", "ema_slow", "mh_logit")
SINGLE_READOUTS = READOUTS[:4]
SEEDS = (2022, 2023, 2024, 2025, 2026)
EPOCHS = tuple(range(1, 51))
A00 = "ML_A00_HAVAT_005"
INCUMBENTS = {KUAI: "KR_R5_DEFAULT", ML: "ML_7R_DEFAULT"}
PARAM_COUNTS = {KUAI: 1_614_254, ML: 773_470}
CELLS, METRICS, COUNTS = r7.CELLS, r7.METRICS, r7.COUNTS
TRAIN_ROWS, NONDOMAIN_DIM = r7.EXPOSURE, r7.NONDOMAIN_DIM
PYTHON = r7.PYTHON
ENV_PREFIX = os.pathsep.join(r7.PATH_PREFIX)
STOP_ROOTS = (ROOT, ROOT.with_name("phase0-3_tvg_rm_20261116"))
STOP_LOCATIONS = (
    Path("."), Path("artifacts") / VERSION, REPORT.relative_to(ROOT),
    Path("research_reports") / VERSION, HERE.relative_to(ROOT), INSTANCE.relative_to(ROOT),
    ROUND.relative_to(ROOT), (ROUND / "artifacts").relative_to(ROOT),
)
STOP_MARKERS = tuple(
    root / directory / marker
    for root in STOP_ROOTS for directory in STOP_LOCATIONS
    for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
)

sha_file, digest, require = r7.sha_file, r7.digest, r7.require
read_json, write_json = r7.read_json, r7.write_json

r7.prioritize_dependency()


def verify_pin(path, expected):
    path = Path(path)
    require(path.resolve() == path and sha_file(path) == expected, f"Source pin differs: {path}")
    return expected


@cache
def plan():
    for path, expected in DOCUMENTS.items():
        verify_pin(path, expected)
    data = read_json(PLAN)
    require(tuple(data["seeds"]) == SEEDS and data["registered_trajectory_count"] == 35, "Invalid roster declaration")
    return data


def file_ref(record):
    path = Path(record["path"])
    verify_pin(path, record["sha256"])
    return path


@cache
def recipes():
    out = {}
    for recipe in plan()["roster"]:
        dataset, arm = recipe["dataset"], recipe["arm"]
        require(dataset in DATASETS and arm not in out and tuple(recipe["seeds"]) == SEEDS,
                "Unexpected recipe in approved plan")
        out[arm] = recipe
    require(len(out) == 7, "Expected seven registered arm profiles")
    return out


def roster():
    return tuple((recipe["dataset"], arm, seed)
                 for arm, recipe in recipes().items() for seed in SEEDS)


def config(key):
    dataset, arm, seed = key
    recipe = recipes()[arm]
    require(dataset == recipe["dataset"] and seed in SEEDS, f"Unregistered trajectory: {key}")
    steps = recipe["steps_per_epoch"]
    return r7.PROTOCOL[dataset] | recipe | dict(
        seed=seed, rho=recipe["rho_fast"], rho_slow=0.5 ** (1.0 / (3.0 * steps)),
        expected_updates=steps * recipe["epochs"], regularizer="none", dombal=False, xi=.01,
        temperature=1., non_domain_width=NONDOMAIN_DIM[dataset], split="validation",
    )


def memory_class(key):
    return key[0], "a00" if key[1] == A00 else "ordinary"


def stop_marker():
    return next((str(path) for path in STOP_MARKERS if path.exists()), None)


def run_root(key):
    dataset, arm, seed = key
    return REPORT / "runs" / dataset / arm / f"s{seed}"


def key_id(key):
    dataset, arm, seed = key
    return f"{dataset}/{arm}/s{seed}"


def verify_sources():
    """Read pins only. Source verification never invokes historical recovery."""
    plan()
    r7.prioritize_dependency()
    sources = r8.verify_r7_sources()
    for name, expected in R5_SOURCE_PINS.items():
        path = r5.HERE / name
        sources[str(path.relative_to(ROOT))] = verify_pin(path, expected)
    for name in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
        record = plan()["test_data_contract"][name]
        path = file_ref(record)
        sources[str(path.relative_to(ROOT))] = record["sha256"]
    sources.update({str(path.relative_to(ROOT)): verify_pin(path, sha) for path, sha in DOCUMENTS.items()})
    sources.update({str((HERE / name).relative_to(ROOT)): sha_file(HERE / name) for name in LOCAL_SOURCES})
    return sources


@cache
def load_inputs(dataset):
    return r7.load_inputs(dataset)


def expected_init(key):
    field = "KR_R5_init_hash_by_seed" if key[0] == KUAI else "ML_7R_init_hash_by_seed"
    return plan()["frozen_initialization_and_order_locks"][field][SEEDS.index(key[2])]


def expected_order(key):
    dataset, arm, seed = key
    if dataset == KUAI:
        key_name = "KR_R5_50_epoch_order_digest_by_seed"
    elif arm == A00:
        key_name = "ML_A00_order_digest_by_seed"
    else:
        key_name = "ML_7R_small_batch_order_digest_by_seed"
    return plan()["frozen_initialization_and_order_locks"][key_name][SEEDS.index(seed)]


def order_generator(key):
    import torch

    return torch.Generator(device="cpu").manual_seed(key[2] + 11_000) if key[1] == A00 else None


def epoch_order(key, epoch, bundle, generator):
    import torch

    if key[1] == A00:
        return torch.randperm(len(bundle.train_y), generator=generator, device="cpu", dtype=torch.int64)
    return r7.epoch_order(key[0], key[2], epoch, bundle)


@cache
def wd_reference():
    from experiments.m3oe_pert_ema_r4_20261214 import provenance as r4

    return r4._reference_document(r5.REFERENCE_MANIFEST)


@cache
def incumbent_rows(dataset):
    """Load only the exact selected Validation Fast rows for the former incumbent."""
    ref = plan()["validation_references"]["R5_KR" if dataset == KUAI else "R7_ML"]
    path = file_ref(ref)
    selected = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if (row["dataset"], row["arm"], row["split"], row["readout"], row["stage"]) != (
                    dataset, "M3_HAVAT_EMA", "validation", FAST, "selected"):
                continue
            seed = int(row["seed"])
            require(seed in SEEDS and seed not in selected, f"Unexpected reference roster in {path}")
            i = SEEDS.index(seed)
            require(row["test_access_count"] == "0" and int(row["epoch"]) == ref["selected_epoch_by_seed"][i]
                    and row["model_hash"] == ref["selected_model_hash_by_seed"][i],
                    f"Incumbent reference identity differs for {dataset}/s{seed}")
            selected[seed] = row
    require(set(selected) == set(SEEDS), f"Incomplete incumbent Validation reference: {path}")
    return ref, selected


def replay_parity(key, endpoint):
    dataset, arm, seed = key
    if arm != INCUMBENTS[dataset]:
        return None
    ref, rows = incumbent_rows(dataset)
    row = rows[seed]
    require(endpoint["selected_epoch"] == int(row["epoch"]) and endpoint["selected_model_hash"] == row["model_hash"]
            and all(endpoint["metrics"][name] == float(row[name]) for name in (*METRICS, *COUNTS)),
            f"Exact historical Validation parity differs for {key_id(key)}: received E{endpoint['selected_epoch']}/"
            f"{endpoint['selected_model_hash']} expected E{row['epoch']}/{row['model_hash']}")
    return dict(passed=True, reference_sha256=ref["sha256"], reference_path=ref["path"],
                selected_epoch=endpoint["selected_epoch"], selected_model_hash=endpoint["selected_model_hash"])


def preflight_inputs():
    """Authenticate both populations and the incumbent pins, with zero Test row access."""
    sources = verify_sources()
    wd = wd_reference()
    require(wd["test_access_count"] == 0, "Clean WD replay reference has unexpected Test exposure")
    for dataset in DATASETS:
        load_inputs(dataset)
        incumbent_rows(dataset)
    for seed in SEEDS:
        row = wd["references"][r5.WD][str(seed)]
        require(row["init_hash"] == expected_init((KUAI, INCUMBENTS[KUAI], seed))
                and digest(row["row_order_hashes"]) == expected_order((KUAI, INCUMBENTS[KUAI], seed)),
                f"KuaiRand warmup seed reference differs: {seed}")
        for epoch in (1, 3):
            r5.fixed1_epoch_reference(row, epoch)
    return sources


def assert_no_weights(root=REPORT):
    suffixes = {".pt", ".pth", ".ckpt", ".pkl", ".safetensors", ".npz"}
    bad = [str(path) for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes]
    require(not bad, f"Unexpected disk weight files: {bad}")
