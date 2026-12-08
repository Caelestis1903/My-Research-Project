"""Frozen Stage 2.1 KuaiRand matrix."""
from pathlib import Path

INPUT_ROOT = Path("/home/xzf/Code/phase0-3/artifacts/history_information_20261124")
SEEDS = tuple(range(2022, 2027))
EPOCHS = 50
ANCHORS = (5, 15, 30)
M3 = "m3oe-fixed1-a1"
HG = "hypergate-a2"
M3_ARM = "S2_M3_WD_MS"
HG_WD0 = "S2_HG_WD0_MS"
HG_WD1E5 = "S2_HG_WD1E5_MS"
ARMS = {
    M3_ARM: (M3, 1e-5, 40960, True),
    HG_WD0: (HG, 0., 512, True),
    HG_WD1E5: (HG, 1e-5, 512, False),
}
BATCH_SIZE = 1024
TRAIN_ROWS = 2_006_132
UPDATES = 1960
TAIL_BATCH = 116
RHO_FAST = .999
RHO_SLOW = .999875
RHO_EQUIV = .995 ** (49 / 1959)
ALPHA = .5


def configuration(args):
    model, wd, eval_batch, sensitivity = ARMS[args.arm]
    required = dict(model=model, epochs=EPOCHS, batch_size=BATCH_SIZE, eval_batch_size=eval_batch,
                    lr=.001, weight_decay=wd, dropout=.3, rho_fast=RHO_FAST, rho_slow=RHO_SLOW, alpha=ALPHA)
    for key, value in required.items():
        if getattr(args, key) != value:
            raise ValueError(f"{args.arm} requires {key}={value}")
    if not args.data_root.is_absolute() or args.data_root.resolve() != INPUT_ROOT:
        raise ValueError(f"Expected frozen data root {INPUT_ROOT}")
    return dict(**required, betas=(.9, .999), eps=1e-8, adam_backend={}, precision="float32",
                amp=False, tf32=False, sensitivity=sensitivity, tail_batch=TAIL_BATCH,
                steps_per_epoch=UPDATES, expected_updates=EPOCHS * UPDATES)
