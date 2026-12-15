from .model import ROUTING, build_model


CONFIG = {
    "learning_rates": [1e-3, 3e-4],
    "batch_size": 2048,
    "max_epochs": 25,
    "min_epochs": 4,
    "patience": 5,
    "shuffle": True,
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "adam_weight_decay": 1e-6,
    "embedding_dim": 16,
    "indicator_dim": 4,
    "shared_bottom_dim": 14,
    "expert_dim": 4,
    "shared_experts": 4,
    "local_experts": 2,
    "tower_widths": [40, 32, 8],
    "hard_sparse": True,
    "temperature": 1.0,
    "source": {
        "paper": "https://doi.org/10.1145/3651312",
        "repository": "https://github.com/EnnengYang/MMFI",
        "commit": "1bfaf547b032132bea8a6f270e2260ef1954b62b",
        "files": ["models/mmfi.py", "models/layers.py", "datasets/aliexpress_all.py", "main.py"],
    },
}
