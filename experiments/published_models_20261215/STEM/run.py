from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.published_models_20261215.runner import main

if __name__ == "__main__":
    main(default_model="STEM")
