"""Run one registered Direction A trajectory."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.direction_a_phase1_20261208.worker import main

if __name__ == "__main__":
    raise SystemExit(main())
