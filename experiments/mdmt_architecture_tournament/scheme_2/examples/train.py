"""Run Scheme 2 with the shared tournament worker."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scheme_2
from common.worker import main


if __name__ == "__main__":
    raise SystemExit(main(scheme_2))
