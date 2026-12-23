"""Track-1 selective history, with the EXP094 import scope frozen at preflight."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
PRIVATE = Path("/home_new/xzf/mdmt_4track_20261221/tracks/track1")
CONTROL = PRIVATE.parents[1] / "control"
DEPENDENCY = Path("/home_new/xzf/scheme1_decoupled_anchor_20261209")
HISTORICAL = Path("/home/xzf/Code/phase0-3")


def bootstrap():
    # Preserve local namespaces before prioritizing the two historical
    # transitive dependency roots, exactly as Stage 1 verified.
    import experiments.va_hat_20261220 as native
    native.__path__ = [str(WORKTREE / "experiments/va_hat_20261220")]
    paths = [str(DEPENDENCY), str(HISTORICAL)]
    sys.path[:] = [*paths, *[path for path in sys.path if path not in paths]]


bootstrap()
