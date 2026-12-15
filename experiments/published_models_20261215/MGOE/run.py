"""Run MGOE through shared EXP068 routing and checkpoint selection."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.published_models_20261215.runner import main

if __name__ == "__main__":
    main([*sys.argv[1:], "--model", "MGOE"], default_model="MGOE")
