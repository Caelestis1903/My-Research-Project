"""Same-forward raw logits and the pinned HyperGate native auxiliary objective."""

import torch

from .common import RecStudioAdapter, TASKS
from .sources import load_recstudio_classes


class HyperGateAdapter(RecStudioAdapter):
    def __init__(self, fields, config):
        super().__init__(load_recstudio_classes()["HyperGate"], fields, config, domain_padding=True)

    def forward_with_logits(self, x, labels=None):
        # HyperGate's official score computes auxiliary targets inside score().
        task_targets = labels if labels is not None else x.new_zeros((len(x), 2))
        scores = self.network.score(self.recstudio_fields.batch(x, task_targets))
        logits = torch.stack([scores[task]["score"] for task in TASKS], dim=1)
        auxiliary = {"auxiliary": scores["cl_loss"]} if labels is not None else {}
        return logits, auxiliary
