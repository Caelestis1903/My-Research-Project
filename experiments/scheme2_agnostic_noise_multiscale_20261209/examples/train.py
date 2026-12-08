"""Run one Stage 2.1 trajectory from the isolated examples directory."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.scheme2_agnostic_noise_multiscale_20261209.worker import main

if __name__ == "__main__":
    raise SystemExit(main())
