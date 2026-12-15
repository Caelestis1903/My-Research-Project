from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from experiments.published_models_20261215.runner import main


if __name__ == "__main__":
    main(default_model="MPT-Rec")
