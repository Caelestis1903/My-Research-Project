"""Register Round 9 configurations and authenticate their Train/Validation exposure."""

import json
import sys
from functools import lru_cache
from pathlib import Path

from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7
from experiments.m3oe_havat_cur_asam_r8_20261215 import provenance as r8


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INSTANCE = r8.INSTANCE
ROUND = INSTANCE / "rounds/r011_168fe0"
PROMPT = ROUND / "prompt.md"
DESIGN = REPORT / "DESIGN.md"
VERSION = "m3oe-hparam-search-r9-20261215"
PROMPT_SHA256 = "6f3cef05bdd7b3cfc1cabcd61dd8945f91e82d3d88314845d77765a6944a3882"
DESIGN_SHA256 = "d3fa9fb8ce44698bef0d69a0e023ba698a4fd35e16340869673e0099884180a9"
STAGE_STATUS = "PHASE_A_SELECTION_ONLY_VERIFICATION_INCOMPLETE"
STAGE_LABEL = "PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)"

KUAI, ML, DATASETS = r8.KUAI, r8.ML, r8.DATASETS
MODEL, EPOCHS = r8.MODEL, r8.EPOCHS
SEEDS = (2022,)
WD, HG = r8.WD, r8.HG
ONLINE, FAST, TEACHER, SLOW, MH_LOGIT = READOUTS = (r8.ONLINE, r8.FAST, r8.TEACHER, r8.SLOW, r8.MH_LOGIT)
FROZEN_READOUTS = r8.FROZEN_READOUTS
CLEAN_EPOCHS = 3
FAST_RHO, TEACHER_RHO, SLOW_HALF_LIFE = r8.FAST_RHO, r8.TEACHER_RHO, r8.SLOW_HALF_LIFE
A00_FAST_RHO, A00_TEACHER_RHO = 0.9828205985452511, 0.9913731318

A00_ARMS = ("A00_HAVAT_005", "A00_HAVAT_010", "A00_HAVAT_015")
COMMON_ARMS = ("EPS_004", "EPS_007", "LAM_035", "LAM_200", "RHO_T_9980", "RHO_T_9998",
               "ASAM_0005", "ASAM_0015", "PGD2_010", "SYM_HIST_010")
ARMS_BY_DATASET = {
    KUAI: (*COMMON_ARMS, "EPS_013"),
    ML: (*A00_ARMS, *COMMON_ARMS, "EPS_015", "EPS_025", "WD_3E4", "WD_1E3"),
}
ARMS = tuple(dict.fromkeys((*ARMS_BY_DATASET[ML], *ARMS_BY_DATASET[KUAI])))
MODEL_BY_ARM = dict.fromkeys(ARMS, MODEL)
ROSTER = tuple((dataset, arm, seed) for dataset in (ML, KUAI) for arm in ARMS_BY_DATASET[dataset] for seed in SEEDS)

_RECIPE_OVERRIDES = {
    "EPS_004": {"eps_rel": .04},
    "EPS_007": {"eps_rel": .07},
    "EPS_013": {"eps_rel": .13},
    "EPS_015": {"eps_rel": .15},
    "EPS_025": {"eps_rel": .25},
    "LAM_035": {"lambda_max": .35},
    "LAM_200": {"lambda_max": 2.},
    "ASAM_0005": {"method": "asam", "asam_rho_max": .005},
    "ASAM_0015": {"method": "asam", "asam_rho_max": .015},
    "PGD2_010": {"method": "pgd2"},
    "SYM_HIST_010": {"method": "sym_hist"},
    "A00_HAVAT_005": {"eps_rel": .05},
    "A00_HAVAT_015": {"eps_rel": .15},
}
_TEACHER_OVERRIDES = {"RHO_T_9980": .998, "RHO_T_9998": .9998}
_WD_OVERRIDES = {"WD_3E4": .0003, "WD_1E3": .001}

INPUT_ROOT, REFERENCE_MANIFEST, PINS = r8.INPUT_ROOT, r8.REFERENCE_MANIFEST, r8.PINS
DEPENDENCY_ROOT, PYTHON, PATH_PREFIX = r8.DEPENDENCY_ROOT, r8.PYTHON, r8.PATH_PREFIX
WD_A2_REFERENCE_DIGEST, REFERENCE_DIGEST = r8.WD_A2_REFERENCE_DIGEST, r8.REFERENCE_DIGEST
R5_REPORT, R5_AVAILABILITY = r8.R5_REPORT, r8.R5_AVAILABILITY
R5_AVAILABILITY_SHA256, R5_SOURCE_DIGEST = r8.R5_AVAILABILITY_SHA256, r8.R5_SOURCE_DIGEST
R7_REPORT, R7_INCUMBENT, R7_AVAILABILITY = r8.R7_REPORT, r8.R7_INCUMBENT, r8.R7_AVAILABILITY
R7_AVAILABILITY_SHA256, R7_SOURCE_DIGEST = r8.R7_AVAILABILITY_SHA256, r8.R7_SOURCE_DIGEST
R8_REPORT = r8.REPORT

TRAIN_COUNTS, VAL_COUNTS = r8.TRAIN_COUNTS, r8.VAL_COUNTS
TRAIN_POSITIVES, VAL_POSITIVES = r8.TRAIN_POSITIVES, r8.VAL_POSITIVES
EXPOSURE, UPDATES, TAIL = r8.EXPOSURE, r8.UPDATES, r8.TAIL
TRAIN_ROWS = EXPOSURE
VAL_ROWS = {dataset: sum(counts) for dataset, counts in VAL_COUNTS.items()}
WEIGHT_DECAY, PROTOCOL = r7.WEIGHT_DECAY, r7.PROTOCOL
NONDOMAIN_DIM = r8.NONDOMAIN_DIM
PARAM_COUNTS = {KUAI: dict.fromkeys(ARMS_BY_DATASET[KUAI], 1_614_254),
                ML: dict.fromkeys(ARMS_BY_DATASET[ML], 773_470)}
DATA_MANIFEST, DATA_PINS, DATA_HASH = r8.DATA_MANIFEST, r8.DATA_PINS, r8.DATA_HASH
ML_RECEIPT_PINS = r8.ML_RECEIPT_PINS
ML_BASELINE_ROOT, ML_S5_ENDPOINTS, ML_HISTORY_ENDPOINTS = r8.ML_BASELINE_ROOT, r8.ML_S5_ENDPOINTS, r8.ML_HISTORY_ENDPOINTS
CELLS, COUNTS, METRICS = r8.CELLS, r8.COUNTS, r8.METRICS
IDENTITY, RUN_IDENTITY = r8.IDENTITY, r8.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = r8.RESOURCE_FIELDS, r8.COST_FIELDS
PARITY_EPOCHS, CLEAN_COUNTERS = r8.PARITY_EPOCHS, r8.CLEAN_COUNTERS

frozen, metrics = r8.frozen, r8.metrics
require, read_json = r8.require, r8.read_json
sha_file, digest, write_json = r8.sha_file, r8.digest, r8.write_json
prioritize_dependency = r8.prioritize_dependency
historical_run, verify_r5_sources = r8.historical_run, r8.verify_r5_sources
load_inputs, source_config, verify_ml_receipts = r8.load_inputs, r8.source_config, r8.verify_ml_receipts
ordered_row_hash, kr_reference_document = r8.ordered_row_hash, r8.kr_reference_document
fixed1_epoch_reference, verify_fixed1_parity = r8.fixed1_epoch_reference, r8.verify_fixed1_parity
fixed1_parity_proof = r8.fixed1_parity_proof
verify_r7_sources, verify_r7_incumbent = r8.verify_r7_sources, r8.verify_r7_incumbent

NATIVE_ORDER_SOURCE = REPO / "experiments/conditional_history_shared_update_20261122/runner.py"
NATIVE_ORDER_SOURCE_SHA256 = "c645a2afb2ae342a9b736232cc12c2a168788f145940bb59bc65c5ab46099104"
A00_ORDER_SEED_OFFSET = 11_000
A00_ORDER_DIGEST = "e5df38916be54a076706252e6f930258ebfaa76ace646e6a5d7b976e6662fcfd"
ML_SMALL_ORDER_DIGEST = "20120f284430b3cbaa07f6a05e920332c6bc2890c7f1b8e917751f27e214e73f"
BASE_INIT_HASHES = {
    KUAI: "612c8306c152c8761c34b5e8590c04536c55608deda99163224a078484d94388",
    ML: "8387180ab1f32c53f109695dd24a350afc17230cd2c6d15855fe45543905dadb",
}
ML_BASE_INIT_HASHES = {2022: BASE_INIT_HASHES[ML]}

APPROVED_DOCUMENTS = {PROMPT: PROMPT_SHA256, DESIGN: DESIGN_SHA256}
LOCAL_SOURCES = r8.LOCAL_SOURCES
R8_SOURCE_PINS = {
    "provenance.py": "d1abee5ddf84d62b2100c74dd5eb6aeafee53e5c682c55c0cc9b37bc4f4dc89d",
    "models.py": "bac4ab2c1df52fdc5672769a1afb3ea5b4e616085b3ddefe23ae1e87c1cf00bb",
    "worker.py": "65833731b34fedf2cfdb03c0bf3f676d554cf35acad36a9eae011b0f286b6bb9",
    "examples/train.py": "371c9d1b50af56a6c6ec84f4cbe84a0cb8184c75ac2556bbec5f8cd25d1984ea",
    "dispatch.py": "f79310c3cd9c3ff7fd9cba50f51308d32738e49cfa7a21a8d950b0f71b43d533",
    "check_training.py": "fdf6ede7c2ebc4b66b36ce4ad147ffeeaf831285f6e272833817231e94bc50db",
    "build_tables.py": "5f24d47c9d1ca522ad2868054bae3fdd27094c99e5e231bb9cac57001e9f77b5",
}


def _registered_arm(dataset, arm):
    require(arm in ARMS_BY_DATASET.get(dataset, ()), f"Unregistered arm: {dataset}/{arm}")


def arm_recipe(arm):
    require(arm in ARMS, f"Unregistered arm: {arm}")
    return dict(profile="a00" if arm in A00_ARMS else "small_batch", method="havat",
                eps_rel=.10, lambda_max=1., asam_rho_max=None) | _RECIPE_OVERRIDES.get(arm, {})


def memory_class(dataset, arm):
    _registered_arm(dataset, arm)
    recipe = arm_recipe(arm)
    if recipe["profile"] == "a00":
        return "a00"
    return "ordinary" if recipe["method"] == "havat" else recipe["method"]


def ema_coefficients(dataset, arm):
    _registered_arm(dataset, arm)
    if arm in A00_ARMS:
        steps, fast, teacher = 20, A00_FAST_RHO, A00_TEACHER_RHO
    else:
        steps, fast, teacher = UPDATES[dataset], FAST_RHO, _TEACHER_OVERRIDES.get(arm, TEACHER_RHO)
    return fast, teacher, 0.5 ** (1.0 / (SLOW_HALF_LIFE * steps))


def arm_config(dataset, arm):
    """Return the full canonical worker configuration for one registered trajectory."""
    from experiments.kuairand_diagnosis_20261205 import train as baseline

    rho, rho_teacher, rho_slow = ema_coefficients(dataset, arm)
    protocol = dict(PROTOCOL[dataset], betas=list(PROTOCOL[dataset]["betas"]),
                    adam_backend=dict(PROTOCOL[dataset]["adam_backend"]), model=MODEL, rho=rho,
                    rho_teacher=rho_teacher, rho_slow=rho_slow)
    steps, tail = UPDATES[dataset], TAIL[dataset]
    if arm in A00_ARMS:
        steps, tail = 20, 21_927
        protocol.update(batch_size=40_960, lr=.01, dropout=0., expected_updates=steps * protocol["epochs"])
    protocol["weight_decay"] = _WD_OVERRIDES.get(arm, protocol["weight_decay"])

    recipe = arm_recipe(arm)
    ramp = "clip((epoch - 3) / 6, 0, 1)"
    active_epochs = protocol["epochs"] - CLEAN_EPOCHS
    return dict(
        **protocol, **recipe, dataset=dataset, arm=arm, split="validation",
        stage_status=STAGE_STATUS, stage_label=STAGE_LABEL, base_arm=baseline.A1, optimizer="Adam",
        decoupled_weight_decay=False, regularizer="none", dombal=False,
        lambda_tr=None, kappa=None, lambda_p=None, clean_epochs=CLEAN_EPOCHS,
        clean_supervised_kernel="probability_bce" if dataset == KUAI else "bce_with_logits",
        active_supervised_kernel="bce_with_logits", vat_kernel="bce_with_logits",
        learning_rate_schedule="constant", lambda_schedule=f'{recipe["lambda_max"]} * {ramp}',
        eps_rel_schedule=str(recipe["eps_rel"]),
        asam_rho_schedule=None if recipe["asam_rho_max"] is None else f'{recipe["asam_rho_max"]} * {ramp}',
        non_domain_width=NONDOMAIN_DIM[dataset], xi=.01, temperature=1.,
        fast_training_feedback=False, teacher_training_feedback=True, slow_training_feedback=False,
        steps_per_epoch=steps, expected_short_batch=tail,
        expected_exposure_rows=TRAIN_ROWS[dataset] * protocol["epochs"],
        expected_clean_updates=steps * CLEAN_EPOCHS, expected_clean_rows=TRAIN_ROWS[dataset] * CLEAN_EPOCHS,
        expected_active_updates=steps * active_epochs, expected_active_rows=TRAIN_ROWS[dataset] * active_epochs,
    )


def verify_import_origins():
    r8.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        for root in (HERE, r8.HERE):
            if origin and name.startswith(f"experiments.{root.name}."):
                require(Path(origin).resolve().is_relative_to(root), f"Unexpected source origin: {name} from {origin}")


def _check_pin(path, expected):
    require(path.resolve() == path and sha_file(path) == expected, f"Frozen file SHA-256 or origin differs: {path}")


def _verify_round_pins():
    verify_import_origins()
    pins = APPROVED_DOCUMENTS | {
        r8.HERE / name: expected for name, expected in R8_SOURCE_PINS.items()
    } | {
        NATIVE_ORDER_SOURCE: NATIVE_ORDER_SOURCE_SHA256,
        R5_AVAILABILITY: R5_AVAILABILITY_SHA256,
        **ML_RECEIPT_PINS,
    }
    for path, expected in pins.items():
        _check_pin(path, expected)
    return {str(path.relative_to(REPO)): expected for path, expected in pins.items()}


def verify_local_sources():
    pins = _verify_round_pins()
    inherited = r8.verify_local_sources()
    local = {}
    for name in LOCAL_SOURCES:
        path = HERE / name
        require(path.resolve() == path, f"Unexpected Round 9 source origin: {path}")
        local[str(path.relative_to(REPO))] = sha_file(path)
    return inherited | pins | local


def base_init_hash(dataset, seed):
    require(dataset in DATASETS and type(seed) is int and seed in SEEDS,
            f"Unregistered fixed1 initialization: {dataset}/s{seed}")
    checked = r8.base_init_hash(dataset, seed)
    require(checked == BASE_INIT_HASHES[dataset], f"Frozen initialization differs: {dataset}/s{seed}")
    return checked


def make_order_generator(dataset, arm, seed):
    _registered_arm(dataset, arm)
    require(type(seed) is int and seed in SEEDS, f"Unregistered row order seed: {seed}")
    if arm not in A00_ARMS:
        return None

    import torch

    return torch.Generator(device="cpu").manual_seed(seed + A00_ORDER_SEED_OFFSET)


def epoch_order(dataset, seed, epoch, bundle=None, *, arm=None, loader=None):
    """Use the inherited per-epoch order or advance the native A00 CPU generator once."""
    require(dataset in DATASETS and type(seed) is int and seed in SEEDS and type(epoch) is int and epoch in EPOCHS,
            f"Unregistered row order: {dataset}/s{seed}/E{epoch}")
    if arm is not None:
        _registered_arm(dataset, arm)
    if arm not in A00_ARMS:
        require(loader is None, f"A00 generator supplied for small-batch order: {dataset}/{arm}")
        return r8.epoch_order(dataset, seed, epoch, bundle)

    import torch

    size = TRAIN_ROWS[dataset]
    if bundle is not None:
        require(bundle.dataset == dataset and len(bundle.train_row_ids) == size, f"Unexpected order population: {dataset}")
    require(isinstance(loader, torch.Generator) and loader.device.type == "cpu"
            and loader.initial_seed() == seed + A00_ORDER_SEED_OFFSET,
            f"Expected native A00 CPU generator for s{seed}")
    return torch.randperm(size, generator=loader, device="cpu", dtype=torch.int64)


def order_hashes(dataset, seed, bundle=None, *, arm=None):
    if arm is not None:
        _registered_arm(dataset, arm)
    if arm not in A00_ARMS:
        return r8.order_hashes(dataset, seed, bundle)

    import torch

    if bundle is None:
        bundle = load_inputs(dataset, train_only=True)
    loader = make_order_generator(dataset, arm, seed)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return [
            ordered_row_hash(dataset, epoch_order(dataset, seed, epoch, bundle, arm=arm, loader=loader), bundle)
            for epoch in EPOCHS
        ]
    finally:
        torch.set_num_threads(threads)


@lru_cache(maxsize=len(SEEDS))
def _a00_orders(seed):
    _check_pin(NATIVE_ORDER_SOURCE, NATIVE_ORDER_SOURCE_SHA256)
    orders = tuple(order_hashes(ML, seed, arm=A00_ARMS[0]))
    require(digest(orders) == A00_ORDER_DIGEST, f"Frozen native A00 row order differs: s{seed}")
    return orders


def expected_orders(document, dataset, arm, seed):
    """Return the pinned 50 row hashes in epoch order without changing the R8 document."""
    _registered_arm(dataset, arm)
    require(type(seed) is int and seed in SEEDS, f"Unregistered row order seed: {seed}")
    require(digest(document) == REFERENCE_DIGEST, "Frozen Round 8 reference digest differs")
    if arm in A00_ARMS:
        return _a00_orders(seed)
    if dataset == ML:
        orders = tuple(document[ML]["row_order_hashes"][str(seed)])
        require(digest(orders) == ML_SMALL_ORDER_DIGEST, f"Frozen small-batch MovieLens row order differs: s{seed}")
        return orders
    return tuple(document["references"][WD][str(seed)]["row_order_hashes"])


def verify_reference_receipt(dataset, receipt_path, seed, *, arm):
    """Keep the R8 reference identity and use the order lock of the selected profile."""
    _registered_arm(dataset, arm)
    verify_import_origins()
    init_hash = base_init_hash(dataset, seed)
    reference = r8.verify_reference_receipt(dataset, receipt_path, seed)
    require(reference["init_hash"] == init_hash, f"Frozen worker initialization differs: {dataset}/s{seed}")
    if arm in A00_ARMS:
        orders = list(_a00_orders(seed))
        return reference | dict(row_order_hashes=orders, order_hashes=dict(zip(EPOCHS, orders, strict=True)))
    if dataset == ML:
        require(digest(reference["row_order_hashes"]) == ML_SMALL_ORDER_DIGEST,
                f"Frozen small-batch MovieLens worker row order differs: s{seed}")
    return reference


def preflight():
    """Verify inherited references and the additional A00 exposure before dispatch."""
    _verify_round_pins()
    document, groups, costs = r8.preflight()
    seed = SEEDS[0]
    for dataset, arm in ((KUAI, ARMS_BY_DATASET[KUAI][0]), (ML, "EPS_004"), (ML, A00_ARMS[0])):
        base_init_hash(dataset, seed)
        require(len(expected_orders(document, dataset, arm, seed)) == len(EPOCHS),
                f"Expected 50 locked row orders: {dataset}/{arm}/s{seed}")
    return document, groups, costs


if __name__ == "__main__":
    document, groups, costs = preflight()
    print(json.dumps(dict(reference_hash=digest(document), frozen_curves=len(groups), frozen_costs=len(costs),
                          datasets=list(DATASETS), planned_trajectories=len(ROSTER), test_access_count=0,
                          stage_status=STAGE_STATUS, stage_label=STAGE_LABEL), sort_keys=True))
