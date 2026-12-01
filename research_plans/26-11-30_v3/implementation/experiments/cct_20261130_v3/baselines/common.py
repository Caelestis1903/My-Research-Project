"""Native baseline input, objective and optimizer hooks."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2.protocol import (
    derive_seed,
    view_key,
)


DOMAIN = "domain_indicator"
TASKS = ("__mdmt_task_0", "__mdmt_task_1")


class FeatureFields:
    """Train-schema order, native categorical vocabularies and numeric columns."""

    def __init__(self, schema):
        if hasattr(schema, "as_dict"):
            schema = schema.as_dict()
        self.dataset = schema["dataset"]
        self.columns = tuple(schema["columns"])
        self.dense = frozenset(schema["dense_columns"])
        self.sparse = frozenset(schema["sparse_columns"])
        self.vocab_sizes = dict(schema["vocab_sizes"])
        if (
            self.dense & self.sparse
            or set(self.columns) != self.dense | self.sparse
            or len(set(self.columns)) != len(self.columns)
            or not self.sparse <= self.vocab_sizes.keys()
            or any(self.vocab_sizes[name] <= 0 for name in self.sparse)
            or DOMAIN not in self.sparse
            or schema.get("domain_column", DOMAIN) != DOMAIN
            or schema.get("oov_index", 0) != 0
            or self.vocab_sizes[DOMAIN] != 3
            or {"label", "target", "rating", "is_click", "long_view", "row_id"} & set(self.columns)
        ):
            raise ValueError("Invalid natural baseline feature schema")
        self.domain_index = self.columns.index(DOMAIN)
        self.sparse_indices = tuple(i for i, name in enumerate(self.columns) if name in self.sparse)
        self.dense_indices = tuple(i for i, name in enumerate(self.columns) if name in self.dense)
        self.offsets = {}
        self.category_rows = 0
        for i in self.sparse_indices:
            name = self.columns[i]
            self.offsets[name] = self.category_rows
            self.category_rows += self.vocab_sizes[name]

    @property
    def coordinate_count(self):
        return self.category_rows + len(self.dense_indices)

    def check_rows(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.columns):
            raise ValueError(f"Expected row-major baseline input [B,{len(self.columns)}]")
        categories = x[:, self.sparse_indices]
        limits = x.new_tensor([self.vocab_sizes[self.columns[i]] for i in self.sparse_indices])
        valid = (categories == categories.round()) & (categories >= 0) & (categories < limits)
        if not bool(valid.all() & torch.isfinite(x[:, self.dense_indices]).all()):
            raise ValueError("Baseline features lie outside the Train schema")

    def domain(self, x):
        return x[:, self.domain_index].long()


class RecStudioFields:
    """Subset of the upstream dataset interface used by Embeddings."""

    def __init__(self, fields, domain_padding):
        self.fields = fields
        self.domain_padding = domain_padding
        self.frating = list(TASKS)
        self.use_field = FieldOrder((*fields.columns, *TASKS))
        self.field2type = {name: ("float" if name in fields.dense else "token")
                           for name in fields.columns}
        self.field2token2idx = {DOMAIN: {"<PAD>": 0, 0: 1, 1: 2, 2: 3}}

    def num_values(self, name):
        return self.fields.vocab_sizes[name] + int(self.domain_padding and name == DOMAIN)

    def batch(self, x, labels=None):
        self.fields.check_rows(x)
        batch = {}
        for i, name in enumerate(self.fields.columns):
            value = x[:, i]
            batch[name] = value if name in self.fields.dense else value.long()
        if self.domain_padding:
            batch[DOMAIN] = batch[DOMAIN] + 1
        if labels is not None:
            batch.update({name: labels[:, i] for i, name in enumerate(TASKS)})
        return batch


class FieldOrder(tuple):
    def __sub__(self, removed):
        return FieldOrder(name for name in self if name not in removed)


class BaselineModel(nn.Module):
    def __init__(self, fields, config):
        super().__init__()
        self.fields = fields
        self.config = config

    def forward(self, x):
        return self.forward_with_logits(x)[0]

    def native_loss(self, logits, labels, auxiliary, augmented_logits=None, augmented_rows=None):
        if labels.shape != logits.shape or labels.ndim != 2 or labels.shape[1] != 2:
            raise ValueError("Native baseline loss requires [B,2] logits and labels")
        if augmented_logits is None:
            predictive = sum(F.binary_cross_entropy_with_logits(logits[:, t], labels[:, t])
                             for t in range(2))
        else:
            real = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            aug = F.binary_cross_entropy_with_logits(
                augmented_logits, labels[augmented_rows], reduction="none"
            )
            predictive = (real.sum() + .5 * (aug.sum() - real[augmented_rows].sum())) / len(labels)
        return {"loss": sum(auxiliary.values(), predictive), "predictive": predictive, **auxiliary}

    def make_optimizer_driver(self):
        return EpochDriver(self)


class RecStudioAdapter(BaselineModel):
    def __init__(self, model_type, fields, config, *, domain_padding):
        super().__init__(fields, config)
        self.recstudio_fields = RecStudioFields(fields, domain_padding)
        self.network = model_type(config={"model": config["model"],
                                          "eval": {"multi_domain_key": DOMAIN}})
        self.network._init_model(self.recstudio_fields, drop_unused_field=False)
        self.network._init_parameter()

    def _scores(self, batch):
        return self.network.score(batch)

    def forward_with_logits(self, x, labels=None):
        scores = self._scores(self.recstudio_fields.batch(x, labels))
        return torch.stack([scores[task]["score"] for task in TASKS], dim=1), {}

    def gaussian_logits(self, x, *, dataset, seed, global_step, kappa, view="gaussian", trace=False):
        """D0-only field noise and model Dropout use independent fixed streams."""
        rows = x[:, self.fields.domain_index] == 0
        if kappa == 0 or not bool(rows.any()):
            return (None, rows, None) if trace else (None, rows)
        if not self.training:
            raise ValueError("Baseline Gaussian view requires train mode")
        samples = x[rows]
        embedding = self.network.embedding
        keys = tuple(embedding.field2types)
        noise_fields = [i for i, name in enumerate(keys)
                        if name in self.fields.sparse and name != DOMAIN]
        noise_key = view_key(dataset, seed, "train", global_step, "gaussian", 1)
        noise_seed = derive_seed(noise_key)
        eps_generator = torch.Generator(device=x.device).manual_seed(noise_seed)
        noise_sample_hash = hashlib.sha256()

        def perturb(_module, _args, value):
            result = value.clone()
            for i in noise_fields:
                clean = value[:, i, :]
                rms = clean.detach().square().mean(dim=1, keepdim=True).sqrt()
                noise = torch.randn(clean.shape, device=value.device, generator=eps_generator)
                if trace:
                    noise_sample_hash.update(noise.detach().cpu().contiguous().numpy().tobytes())
                result[:, i, :] = clean + kappa * rms * noise
            return result

        name = self.config["name"]
        key = f"CCT-DROPOUT-AUG-v1|{name}|{dataset}|{seed}|{global_step}|{view}"
        dropout_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        devices = [x.device.index] if x.is_cuda else []
        handle = embedding.register_forward_hook(perturb)
        try:
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(dropout_seed)
                if x.is_cuda:
                    torch.cuda.default_generators[x.device.index].manual_seed(dropout_seed)
                augmented = self(samples)
        finally:
            handle.remove()
        if not trace:
            return augmented, rows
        receipt = dict(key=noise_key, seed=noise_seed, hash=noise_sample_hash.hexdigest(),
                       fields=[keys[i] for i in noise_fields], rows=int(rows.sum()),
                       kappa=kappa, view=view, dropout_key=key, dropout_seed=dropout_seed,
                       dropout_key_hash=hashlib.sha256(key.encode()).hexdigest())
        return augmented, rows, receipt


def adam(parameters, config, lr, weight_decay):
    return torch.optim.Adam(
        parameters, lr=lr, weight_decay=weight_decay, betas=tuple(config["betas"]),
        eps=config["eps"], foreach=config["foreach"], fused=config["fused"],
        amsgrad=config["amsgrad"],
    )


def cpu_tensor_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


class EpochDriver:
    """Native optimizer and phase hooks for the epoch-boundary RAM journal."""

    def __init__(self, model):
        self.model = model
        self.phase = "train"
        self.epoch = 1
        self.optimizers = self._optimizers()

    def _optimizers(self):
        cfg = self.model.config
        return {"base": adam(self.model.parameters(), cfg, cfg["lr"], cfg["weight_decay"])}

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.optimizers.values():
            optimizer.step()
        return len(self.optimizers)

    def begin_epoch(self):
        self.model.train()

    def finish_epoch(self):
        self.epoch += 1

    def state_dict(self):
        return {"phase": self.phase, "epoch": self.epoch,
                "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()}}

    def load_state_dict(self, state):
        if state["phase"] != self.phase or state["optimizers"].keys() != self.optimizers.keys():
            raise ValueError("Baseline optimizer or phase mismatch")
        self.epoch = state["epoch"]
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
