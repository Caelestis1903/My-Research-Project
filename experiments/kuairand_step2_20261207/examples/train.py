"""Run a single KuaiRand Step 2 trajectory from this examples directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.kuairand_step2_20261207.worker import main

if __name__ == "__main__":
    raise SystemExit(main())
