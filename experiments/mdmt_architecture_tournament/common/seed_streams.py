"""Stable initialization and dropout seed derivations."""

import hashlib
import os
import random

import numpy as np
import torch


def derive_seed(dataset, family, seed, namespace):
    value = f"mdmt_architecture_tournament|v1|{dataset}|{family}|{seed}|{namespace}"
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "little") % (2**63)


def configure_process(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
