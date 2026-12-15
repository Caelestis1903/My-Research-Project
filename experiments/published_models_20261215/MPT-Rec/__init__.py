from .model import ROUTING, build_model


CONFIG = {
    "learning_rates": [1e-4, 1e-3],
    "batch_size": 4000,
    "max_epochs": 10,
    "min_epochs": 5,
    "patience": 3,
    "shuffle": False,
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "adam_weight_decay": 0.0,
    "embedding_dim": 4,
    "expert_widths": [128, 64],
    "tower_widths": [32, 32],
    "embedding_l2": 1e-4,
    "linear_l2": 7e-6,
    "shared_bce_weight": 0.9,
    "classifier_weight": 0.1,
    "reassignment_interval": 2,
    "source": {
        "paper": "https://doi.org/10.1145/3736403",
        "repository": "https://github.com/BAI-LAB/MPT-Rec",
        "commit": "77f7a1c27fea88dd2f9980ee1144057eb85dcf57",
        "files": ["multitaskrec/model.py", "multitaskrec/train.py", "byterec_main.py"],
    },
}
