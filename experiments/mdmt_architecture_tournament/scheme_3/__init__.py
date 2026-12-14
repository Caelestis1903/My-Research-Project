"""Scheme 3 backend for the shared tournament worker."""

from .diagnostics import (
    VALIDATION_AUX_KEYS,
    collect_diagnostics,
    epoch_diagnostics,
    parameter_counts,
    validation_diagnostics,
)
from .losses import compute_loss
from .model import SUPPORTED_ARMS, build_model, forward_batch
from .optimizer import build_optimizer, post_optimizer_step, shared_grad_norm
from .pair_sampler import prepare_step, prepare_training

__all__ = [
    "SUPPORTED_ARMS",
    "VALIDATION_AUX_KEYS",
    "build_model",
    "forward_batch",
    "compute_loss",
    "build_optimizer",
    "post_optimizer_step",
    "collect_diagnostics",
    "epoch_diagnostics",
    "parameter_counts",
    "prepare_step",
    "prepare_training",
    "shared_grad_norm",
    "validation_diagnostics",
]
