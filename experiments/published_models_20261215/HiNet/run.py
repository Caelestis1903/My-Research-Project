"""Run HiNet through the shared EXP088 command."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.published_models_20261215 import runner


def main(argv=None):
    choices = runner.MODELS
    try:
        runner.MODELS = ("HiNet",)
        return runner.main(argv, default_model="HiNet")
    finally:
        runner.MODELS = choices


if __name__ == "__main__":
    main()
