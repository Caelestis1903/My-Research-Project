"""Launch one registered shared baseline through the tournament harness."""

import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(SUITE), str(SUITE.parents[1])]

from common import baseline_worker, worker

if __name__ == "__main__":
    raise SystemExit(worker.main(baseline_worker))
