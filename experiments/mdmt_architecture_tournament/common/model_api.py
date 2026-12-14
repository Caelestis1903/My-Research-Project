"""Shared training and inference interface."""

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    domain: torch.Tensor
    row_id: torch.Tensor
    valid_mask: torch.Tensor
    domain_indices: tuple[torch.Tensor, ...] | None = None
    step_context: dict | None = None


@dataclass
class ModelOutput:
    logits: torch.Tensor
    aux: dict[str, torch.Tensor]
    diagnostics: dict[str, torch.Tensor]


class Backend(Protocol):
    def build_model(self, dataset_spec, scheme_config, seed, device) -> torch.nn.Module: ...
    def forward_batch(self, model, batch, *, training: bool) -> ModelOutput: ...
    def compute_loss(self, output, batch, model, loss_config, step_context) -> tuple[torch.Tensor, dict]: ...
    def build_optimizer(self, model, optimizer_config) -> torch.optim.Optimizer: ...
    def post_optimizer_step(self, model, optimizer, step_context) -> None: ...
    def collect_diagnostics(self, model, output, batch, loss_parts, epoch) -> dict: ...


class Scheme3Backend(Backend, Protocol):
    SUPPORTED_ARMS: tuple[str, ...]
    VALIDATION_AUX_KEYS: tuple[str, ...]

    def prepare_training(self, fit, dataset_spec, valid_cells) -> tuple[object, dict]: ...
    def prepare_step(self, state, batch, step_context, fetch_fit_batch) -> None: ...
    def shared_grad_norm(self, model, parameter_norms) -> torch.Tensor: ...
    def epoch_diagnostics(self, model, state, sums, updates) -> dict: ...
    def validation_diagnostics(self, aux, y, domain, valid_mask) -> dict: ...
    def parameter_counts(self, model) -> dict: ...
