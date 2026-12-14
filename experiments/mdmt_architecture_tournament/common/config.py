"""Fixed inputs, budgets and legal launches for the Scheme 3 tournament."""

import argparse
from pathlib import Path
import re
from types import MappingProxyType

SUITE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SUITE_ROOT.parents[1]
REPORT_ROOT = WORKSPACE_ROOT / "research_report" / SUITE_ROOT.name
ORIGINAL_ROOT = Path("/home/xzf/Code/phase0-3")
DATA_MANIFEST = ORIGINAL_ROOT / "artifacts/history_information_20261124/DATA_MANIFEST.json"
MANIFEST_HASH = "dcc4590fd4ddd7696b0a3e3d41a59ce6a0fb14ce1f855acb6cef94afed1f2119"

INPUT_FILES = (
    "features.json",
    "train_x.npy",
    "train_y.npy",
    "train_row_ids.npy",
    "validation_x.npy",
    "validation_y.npy",
    "validation_row_ids.npy",
)
FILE_HASHES = MappingProxyType({
    "kuairand": (
        "24bd2507d014b33b01dda52d67e9ee2e9a818e6ff5a8382dbba4468691f2fa87",
        "fe65991f1c03fb2846919efa58c6236c716b5912c4d5ebe61a91642593c16aef",
        "42d1c3fcb442215be407a24edf0114c5949f2ddd2bada62702915ed4282efd4b",
        "b62825be5f14d2101b631a01fb79a61d2812574c24b9f01bd3fc5d7817f11379",
        "f8cd7760663ee6ed9c2aada00fa18051c147d34948a8fea565734fb284cf28fb",
        "26c75d2a41a63b05d4a4842e56c9c12aa32474ff44cc062839275a05412063b3",
        "a2da298a767aefbc74313b4a4cdaad65054e8e7fe543bf6b31d2e4a8337bfdae",
    ),
    "movielens": (
        "7918f578ae4ace8f0a008634f0b42c019762a32aeb47d390507ef028440719f2",
        "d2f7ed6ac13360d2b2a1bd468bb6c3db4fc4beb98075c0cc6ba98d63c1e113c2",
        "d69a0f802ca56182ff59393c69ce5fed89fdd647cd4c257a60129b6675912d8f",
        "cce56fbd1b15bb6708b3d6912aaf0056bedadeac388609c0d0c3f0bd310b2471",
        "e700a7dfc6912038f04e356cff2ca0f86e97ac973cd3653a163bc63750fb31fa",
        "dd79e306077a791e7395061d5045b9dc272020f650067afa66500d12786986fd",
        "5930142ad14d8674fdd5af27188db1675466a5fa383d46f821b7ca232c173a51",
    ),
})
DATA_HASHES = MappingProxyType({
    "kuairand": "d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3",
    "movielens": "1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b",
})
SEEDS = (2022, 2023, 2024, 2025, 2026)
HOLDOUT = "kr_holdout_20261212"
OFFICIAL = "official"
PRIMARY = "S3_RANK_CAL_DECOUPLED"
CONTROL = "S3_RANK_CAL_COUPLED_GRAD"
NO_BRIDGE = "S3_NO_SHARED_GRADIENT_BRIDGE"
PAIR_K = 16
CALIBRATION_BATCH = 128
BASELINES = ("BASE_M3_WD", "BASE_HYPERGATE_WD")
FAMILIES = MappingProxyType({
    PRIMARY: "scheme_3", CONTROL: "scheme_3", NO_BRIDGE: "scheme_3",
    BASELINES[0]: "m3_wd", BASELINES[1]: "hypergate_wd",
})
EPOCHS = 50
BATCH_SIZE = 1024
EMA_RHO = 0.999
METRIC_PROTOCOL = "valid_cell_rank_auc_and_logloss_fp32_sigmoid_v1"
SELECTION_VIEW = "online"


def resolve_config(*, dataset, arm, stage, seed, device, epochs, batch_size,
                   lr, ema_rho, precision, disable_amp, disable_tf32,
                   data_manifest, output, preflight_steps=None, smoke=False,
                   attempt_reason=None, pair_k=None, calibration_batch=None):
    from .seed_streams import derive_seed

    if dataset not in DATA_HASHES or arm not in FAMILIES or stage not in (0, 1, 2):
        raise ValueError("Unregistered dataset, arm or stage")
    if seed not in SEEDS:
        raise ValueError("Seed must be one of 2022–2026")
    if (epochs, batch_size, lr, ema_rho, precision, disable_amp, disable_tf32) != (
        EPOCHS, BATCH_SIZE, 1e-3, EMA_RHO, "fp32", True, True,
    ):
        raise ValueError("Launch budget and precision must match the registered settings")
    if not re.fullmatch(r"cpu|cuda:(?:0|[1-9][0-9]*)", device):
        raise ValueError("Use an explicit device of the form cpu or cuda:N")
    if Path(data_manifest) != DATA_MANIFEST:
        raise ValueError("Data manifest must be the frozen absolute manifest path")

    if stage == 0:
        if seed != 2022 or smoke == (preflight_steps is not None):
            raise ValueError("Stage 0 requires seed 2022 and exactly one Stage 0 mode")
        if preflight_steps is not None and (
            preflight_steps != 200 or arm != PRIMARY or not device.startswith("cuda:")
        ):
            raise ValueError("Stage 0 benchmarking requires the primary arm, CUDA and 200 steps")
    elif smoke or preflight_steps is not None or not device.startswith("cuda:"):
        raise ValueError("Formal stages require CUDA and the full registered budget")
    if stage == 1 and arm == NO_BRIDGE:
        raise ValueError("The no-bridge arm belongs to Stage 2")
    if stage == 2 and arm in BASELINES:
        raise ValueError("Stage 2 reuses the registered baselines")

    family = FAMILIES[arm]
    scheme_settings = {}
    if family == "scheme_3":
        if pair_k not in (None, PAIR_K) or calibration_batch not in (None, CALIBRATION_BATCH):
            raise ValueError("Scheme 3 fixes pair K at 16 and calibration batch at 128")
        scheme_settings = dict(pair_k=PAIR_K, calibration_batch=CALIBRATION_BATCH)
    elif pair_k is not None or calibration_batch is not None:
        raise ValueError("Pair K and calibration batch apply to Scheme 3 arms")
    split_protocol = HOLDOUT if dataset == "kuairand" and stage < 2 else OFFICIAL
    owner = "scheme_3" if family == "scheme_3" else "common"
    prefix = SUITE_ROOT / owner / "runs" / split_protocol / dataset / arm / f"s{seed}"
    path = Path(output)
    attempt = path.parent if stage == 0 else path
    number = re.fullmatch(r"attempt([1-9][0-9]*)", attempt.name)
    if (attempt.parent != prefix or number is None or path.resolve() != path
        or (stage == 0 and path.name != ("stage0_smoke" if smoke else "stage0_bench"))):
        raise ValueError(f"Output must be a registered absolute attempt path under {prefix}")
    if int(number[1]) > 1 and not (attempt_reason and attempt_reason.strip()):
        raise ValueError("Repeat attempts require a declared --attempt-reason")
    return dict(
        dataset=dataset, arm=arm, family=family, stage=stage,
        split_protocol=split_protocol, seed=seed,
        init_seed=derive_seed(dataset, family, seed, "init"),
        dropout_seed=derive_seed(dataset, family, seed, "dropout"),
        device=device, epochs=epochs, batch_size=batch_size, lr=lr,
        betas=(0.9, 0.999), eps=1e-8,
        weight_decay=1e-5 if dataset == "kuairand" else 1e-4,
        grad_clip=5.0 if family == "scheme_3" else None,
        ema_rho=ema_rho, precision=precision, disable_amp=disable_amp,
        disable_tf32=disable_tf32, data_manifest=str(DATA_MANIFEST), output=str(path),
        preflight_steps=preflight_steps, smoke=smoke, attempt_reason=attempt_reason,
        **scheme_settings,
    )


def parse_config(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dataset", required=True, choices=DATA_HASHES)
    parser.add_argument("--arm", required=True, choices=(PRIMARY, CONTROL, NO_BRIDGE))
    parser.add_argument("--stage", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--ema-rho", required=True, type=float)
    parser.add_argument("--precision", required=True, choices=("fp32",))
    parser.add_argument("--disable-amp", required=True, action="store_true")
    parser.add_argument("--disable-tf32", required=True, action="store_true")
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-steps", type=int, choices=(200,))
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--attempt-reason")
    parser.add_argument("--pair-k", required=True, type=int, choices=(PAIR_K,))
    parser.add_argument("--calibration-batch", required=True, type=int, choices=(CALIBRATION_BATCH,))
    try:
        return resolve_config(**vars(parser.parse_args(argv)))
    except ValueError as error:
        parser.error(str(error))
