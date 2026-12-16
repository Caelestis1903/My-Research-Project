"""Run one frozen HA-PSC KuaiRand Validation trajectory."""

import sys
from pathlib import Path

dependency = Path("/home_new/xzf/scheme1_decoupled_anchor_20261209")
project = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(dependency), str(project)]

from experiments.m3oe_adamw_hapsc_r3_20261214.worker import main

if __name__ == "__main__":
    raise SystemExit(main())
