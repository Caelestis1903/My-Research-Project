"""Shared worker backend for the Field-Interaction Dual-Stream Network."""

from .diagnostics import collect_diagnostics
from .losses import compute_loss
from .model import SUPPORTED_ARMS, build_model, forward_batch
from .optimizer import build_optimizer, post_optimizer_step

__all__ = [
    "SUPPORTED_ARMS",
    "build_model",
    "forward_batch",
    "compute_loss",
    "build_optimizer",
    "post_optimizer_step",
    "collect_diagnostics",
]
