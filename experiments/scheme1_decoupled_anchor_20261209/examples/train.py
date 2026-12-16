"""Run one frozen Scheme 1 KuaiRand Validation trajectory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.scheme1_decoupled_anchor_20261209.worker import main

if __name__ == "__main__":
    raise SystemExit(main())
