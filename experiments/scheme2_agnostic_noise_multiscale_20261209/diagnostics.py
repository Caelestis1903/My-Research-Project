"""S1/S2 at a live M3 WD anchor, with a reusable native Adam scratch state."""

import copy
from functools import cache
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import resource
import subprocess
import time

import numpy as np
from scipy.stats import t
import torch
from torch.nn import functional as F

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.protocol import state_digest
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import (
    objectives, protocol, views,
)

from experiments.kuairand_diagnosis_20261205._gaussian_objectives import losses as gaussian_losses

from .preconditioner import step_with_diagonal


LOOKS = (64, 128, 256)
BLOCKS = 16
STEP_BY_EPOCH = {5: 9800, 15: 29400, 30: 58800}
ACTIONS = ("CLEAN", "TRUE", "ISO", "DIAG", "V-EXACT")
RANDOM_ACTIONS = ("TRUE", "ISO", "DIAG")
VIEW_CONFIG = dict(num_views=1, view_family="gaussian", pairing="iid")
SOURCE_HASHES = (
    (gaussian_losses, "9dccfbebe95d5ed93b3fe6d479b555a097fd4d319bf60b506178c6098e833ea1"),
    (objectives.losses, "28eaa19444cb650ca46d28c4e22829771612920add6c27188b828d934ea5479c"),
    (protocol.derive_seed, "1f6e345cf50d417285fde8100c1c99bf4ef3a71bddf4e256c3b3640186247ccd"),
    (views.draw_view, "cc83584fa43a57ffd8c9c176e14a668a5dc835e902086e378a8db15e2a75f44b"),
)
CELL_METRICS = tuple(f"d{domain}t{task}_{kind}"
                     for domain in range(3) for task in range(2) for kind in ("auc", "logloss"))


@cache
def view_source(model_type):
    sources = {}
    for function, expected in (*SOURCE_HASHES, (model_type.forward, SOURCE_HASHES[-1][1])):
        path = Path(inspect.getsourcefile(function)).resolve()
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"EXP069 source hash differs for {path}")
        sources[str(path)] = observed
    return sources


def mc_key(context, purpose, draw):
    return (f"scheme2-v1|kuairand|{context['seed']}|{context['epoch']}|"
            f"{context['global_step']}|{context['row_digest']}|{purpose}|{draw}")


def device_generator(context, purpose, draw, device):
    return torch.Generator(device=device).manual_seed(protocol.derive_seed(mc_key(context, purpose, draw)))


def rng_state(device):
    return torch.random.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def restore_rng(state, device):
    torch.random.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def live_hashes(model, optimizer, shadows, device):
    return dict(
        model=state_digest(model.state_dict()),
        optimizer=state_digest(optimizer.state_dict()),
        shadows={name: state_digest((shadow.rho, shadow.model.state_dict(),
                                     tuple(m.training for m in shadow.model.modules())))
                 for name, shadow in shadows.items()},
        gradients=state_digest({name: p.grad for name, p in model.named_parameters()}),
        modes=state_digest(tuple((name, module.training) for name, module in model.named_modules())),
        rng=state_digest((rng_state(device), random.getstate(), np.random.get_state())),
    )


def resources(device, sample_process=False):
    out = {"peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if device.type == "cuda":
        out.update(cuda_allocated_bytes=torch.cuda.memory_allocated(device),
                   cuda_reserved_bytes=torch.cuda.memory_reserved(device),
                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                   cuda_usable_bytes=torch.cuda.get_device_properties(device).total_memory)
        if sample_process:
            try:
                rows = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                     "--format=csv,noheader,nounits"], text=True, timeout=10,
                ).splitlines()
                out["process_gpu_mib"] = {gpu: int(mib) for pid, gpu, mib in
                                          (row.split(", ") for row in rows)
                                          if pid == str(os.getpid()) and mib.isdigit()}
            except (OSError, subprocess.SubprocessError) as error:
                out["process_gpu_mib_error"] = str(error)
    return out


def parameter_group(name, share):
    if name in share:
        return "shared_embedding"
    prefix = name.split(".")[0]
    return {
        "embedding": "routing_embedding",
        "shared_weight": "star", "shared_bias": "star", "slot_weight": "star", "slot_bias": "star",
        "star_mlp": "star", "skip_conn": "skip",
        "expert": "experts", "domain_expert": "domain_experts", "task_expert": "task_experts",
        "gate": "gates", "tower": "towers",
    }[prefix]


class Layout:
    """Map full-model gradient coordinates and the source's embedding slices."""

    def __init__(self, model, feature_names, x):
        if feature_names[-1] != "domain_indicator":
            raise ValueError("Expected the source routing field as the final column")
        by_slice = {tuple(span): name for name, span in model.field_slices.items()}
        self.fields = {}
        for span in model.perturb_slices:
            name = by_slice[tuple(span)]
            column = feature_names.index(name)
            if name == "domain_indicator":
                raise ValueError("Routing field is outside the shared noise scope")
            table = model.embedding.embed_dict[str(column)]
            self.fields[f"embedding.embed_dict.{column}.weight"] = dict(
                field=name, column=column, embedding_slice=list(span),
                table_shape=list(table.weight.shape),
                d0_touched_rows=int(x[x[:, -1] == 0, column].unique().numel()),
            )
        expected_tables = {
            f"embedding.embed_dict.{column}.weight"
            for column in model.embedding.embed_dict.keys() if int(column) != len(feature_names) - 1
        }
        if not self.fields or self.fields.keys() != expected_tables:
            raise ValueError("Perturbation slices and non-routing trainable sparse tables differ")

        self.named = tuple((name, param) for name, param in model.named_parameters() if param.requires_grad)
        self.params = tuple(param for _, param in self.named)
        self.order = sorted(range(len(self.named)), key=lambda i: self.named[i][0] not in self.fields)
        self.zeros = tuple(p.new_zeros(p.numel()) for p in self.params)
        self.device = self.params[0].device
        self.ranges = {}
        self.group_ranges = {}
        self.groups = {}
        self.shared_size = 0
        offset = 0
        # Pack shared tables first so precision and controls use a view of the same coordinates.
        for index in self.order:
            name, param = self.named[index]
            end = offset + param.numel()
            span = slice(offset, end)
            self.ranges[name] = span
            group = parameter_group(name, self.fields)
            self.groups[name] = group
            self.group_ranges.setdefault(group, []).append(span)
            if name in self.fields:
                self.fields[name]["dtype"] = str(param.dtype)
                self.shared_size = end
            offset = end
        if self.fields.keys() - self.ranges.keys():
            raise ValueError("Untrainable table in the registered shared scope")
        self.size = offset

    def reorder(self, parts):
        return torch.cat([parts[index] for index in self.order])

    def pack(self, gradient):
        parts = [g.flatten() if g is not None else zero for g, zero in zip(gradient, self.zeros, strict=True)]
        return self.reorder(parts).double()

    def noisy_gradient(self, clean, noise):
        return tuple(g + noise[span].reshape_as(g).to(g.dtype)
                     if name in self.fields and g is not None else g
                     for (name, _), g in zip(self.named, clean, strict=True)
                     for span in (self.ranges[name],))

    def summaries(self, mean, second, variance):
        individual = {name: [span] for name, span in self.ranges.items()}
        groups = {"all": [slice(0, self.size)], **self.group_ranges}
        return dict(groups=self.summarize_ranges(mean, second, variance, groups),
                    layers=self.summarize_ranges(mean, second, variance, individual))

    @staticmethod
    def summarize_ranges(mean, second, variance, ranges):
        values = []
        for spans in ranges.values():
            terms = []
            for span in spans:
                terms.append(torch.stack((mean[span].square().sum(), second[span].sum(), variance[span].sum(),
                                          (second[span] > 0).sum(), (variance[span] > 0).sum())))
            values.append(torch.stack(terms).sum(0))
        packed = torch.stack(values).cpu().tolist()
        result = {}
        for (name, spans), (mean_sq, raw, center, support, variance_support) in zip(ranges.items(), packed, strict=True):
            count = sum(span.stop - span.start for span in spans)
            result[name] = dict(coordinates=count, mean_squared_norm=mean_sq,
                                raw_second_energy=raw, centered_variance_energy=center,
                                residual_support=int(support), positive_variance_support=int(variance_support),
                                mean_fraction=mean_sq / (mean_sq + center) if mean_sq + center else None)
        return result

    def grad_schema(self, gradient):
        return {name: dict(group=self.groups[name], shape=list(param.shape), dtype=str(param.dtype),
                           none=g is None, explicit_zeros=int((g == 0).sum()) if g is not None else None)
                for (name, param), g in zip(self.named, gradient, strict=True)}


class Moments:
    """Streaming FP64 coordinate means and raw second moments."""

    def __init__(self, width, device):
        self.mean = torch.zeros(width, dtype=torch.float64, device=device)
        self.squares = torch.zeros_like(self.mean)
        self.centered = torch.zeros_like(self.mean)
        self.n = 0

    def add(self, value):
        self.n += 1
        centered = value - self.mean
        self.mean.add_(centered, alpha=1 / self.n)
        self.centered.addcmul_(centered, value - self.mean)
        self.squares.addcmul_(value, value)

    def statistics(self):
        return self.mean, self.squares / self.n, self.centered.clamp(min=0) / (self.n - 1)


class FitPrecision:
    """Retain shared sums and blockwise field energy for delete-block precision."""

    def __init__(self, layout):
        self.sums = torch.zeros((BLOCKS, layout.shared_size), device=layout.device, dtype=torch.float64)
        self.fields = {name: layout.ranges[name] for name in layout.fields}
        self.squares = torch.zeros((BLOCKS, len(self.fields)), device=layout.device, dtype=torch.float64)

    def add(self, draw, shared):
        block = draw % BLOCKS
        self.sums[block].add_(shared)
        squared = shared.square()
        self.squares[block].add_(torch.stack([squared[span].sum() for span in self.fields.values()]))

    def look(self, draws):
        def quantities(count, sums, squares):
            means = sums / count
            mean_energy = torch.stack([means[span].square().sum() for span in self.fields.values()])
            centered = (squares / count - mean_energy).clamp_(min=0).mul_(count / (count - 1))
            return torch.cat(((squares.sum() / (count * self.sums.shape[1])).sqrt().reshape(1),
                              centered.sum().reshape(1), centered))

        sums, squares = self.sums.sum(0), self.squares.sum(0)
        point = quantities(draws, sums, squares)
        deleted = torch.stack([quantities(draws - draws // BLOCKS, sums - self.sums[block],
                                          squares - self.squares[block]) for block in range(BLOCKS)])
        error = (((deleted - deleted.mean(0)).square().sum(0)) * ((BLOCKS - 1) / BLOCKS)).sqrt()
        items = []
        radius = float(t.ppf(.975, BLOCKS - 1))
        for value, se in torch.stack((point, error), dim=1).cpu().tolist():
            items.append(dict(point=value, se=se, ci95=[value - radius * se, value + radius * se],
                              relative_se=se / abs(value) if value else (0. if se == 0 else None)))
        rms, center, *field_items = items
        fields = dict(zip(self.fields, field_items, strict=True))
        for result in fields.values():
            result["shared_variance_fraction"] = result["point"] / center["point"] if center["point"] else 0.
        precise = (rms["relative_se"] <= .05 and center["relative_se"] <= .10
                   and all(result["relative_se"] <= .10 for result in fields.values()
                           if result["shared_variance_fraction"] >= .01))
        status = ("DEGENERATE" if center["point"] == 0 else
                  "PASS" if precise else "S1_UNRESOLVED")
        return dict(K=draws, status=status, shared_rms=rms, shared_centered_energy=center, fields=fields)


class FixedGradients:
    """EXP069 view gradients on a scratch model with locked natural dropout."""

    def __init__(self, model, layout, batch, context):
        self.model, self.layout, self.context = model, layout, context
        x, self.y = batch
        self.x = x.T
        self.domain = x[:, -1]
        self.mask = self.domain == 0
        self.rows = int(self.mask.sum())
        if self.rows == 0:
            raise ValueError("No d0 coverage in the fixed Train fit batch")
        if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
            raise ValueError("The registered M3 anchor has no running batch statistics")
        self.lock = rng_state(layout.device)
        self.counts = dict(fit_forwards=0, fit_backwards=0, readout_forwards=0)

    def grad(self, scalar, retain_graph=False):
        self.counts["fit_backwards"] += 1
        return torch.autograd.grad(scalar, self.layout.params, retain_graph=retain_graph,
                                   allow_unused=True)

    def run(self, purpose=None, draw=0, *, kappa=.1, mix_lambda=.5, tasks=False, check_domains=False):
        self.model.train()
        locked_device = self.layout.device
        natural_rng = rng_state(locked_device)
        try:
            restore_rng(self.lock, locked_device)
            active = purpose is not None and kappa != 0 and mix_lambda != 0
            kwargs = dict(mix_lambda=mix_lambda, kappa=kappa)
            if active:
                key = mc_key(self.context, purpose, draw)
                draw_view = views.draw_view(self.model, self.rows, "gaussian", key, locked_device)
                # The registered source runs natural forward before the d0 view.
                scalar, info = objectives.losses(
                    self.model, self.x, self.y, 0, VIEW_CONFIG, "kuairand",
                    self.context["seed"], self.context["global_step"], explicit_views=[draw_view], **kwargs,
                )
            else:
                scalar, info = gaussian_losses(
                    self.model, self.x, self.y, target_domain=0, seed=self.context["seed"],
                    step=self.context["global_step"], mix_lambda=mix_lambda,
                    kappa=0. if purpose is None else kappa,
                )
            self.counts["fit_forwards"] += info["forwards"]
            real = info["real"]
            if not torch.equal(info["mask"], self.mask):
                raise RuntimeError("EXP069 d0 rows differ from the fixed batch")
            if active:
                delta = info["augmented"][0] - real[self.mask]
                if check_domains:
                    self.check_domains(info["mask"], delta, real)
            else:
                delta = None
            gradient = self.grad(scalar, retain_graph=tasks)
            task_gradients = []
            if tasks:
                for task in range(2):
                    task_sum = real[:, task].sum()
                    if delta is not None:
                        task_sum = task_sum + mix_lambda * delta[:, task].sum()
                    task_gradients.append(self.grad(task_sum / real.numel(), retain_graph=task == 0))
            loss = float(scalar.detach())
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite EXP069 loss")
            return loss, gradient, tuple(task_gradients), info["forwards"]
        finally:
            restore_rng(natural_rng, locked_device)

    def check_domains(self, mask, delta, real):
        for domain in (1, 2):
            other = .5 * delta[self.domain[mask] == domain].sum() / real.numel()
            other_grad = self.grad(other, retain_graph=True)
            if float(other.detach()) != 0. or any(g is not None and bool(g.count_nonzero()) for g in other_grad):
                raise RuntimeError(f"EXP069 view residual reached non-target domain {domain}")


def check_clean(probe):
    loss, clean, clean_tasks, _ = probe.run(tasks=True)
    checks = {}
    for name, kwargs in (("kappa_zero", {"kappa": 0.}), ("lambda_zero", {"mix_lambda": 0.})):
        other_loss, other, _, forwards = probe.run("fit", **kwargs)
        if loss != other_loss or forwards != 1 or not same_gradients(clean, other):
            raise RuntimeError(f"{name} differs from the EXP069 clean loss or gradient")
        checks[name] = dict(loss=other_loss, forwards=forwards, exact_gradient_match=True)
    return loss, clean, clean_tasks, checks


def same_gradients(left, right):
    return all(a is b if a is None or b is None else torch.equal(a, b)
               for a, b in zip(left, right, strict=True))


class ReusableAdam:
    """Copy the live Adam once, then restore its exact per-parameter state per action."""

    def __init__(self, model, optimizer):
        self.model, self.optimizer = copy.deepcopy((model, optimizer))
        old_names = dict(model.named_parameters())
        new_names = dict(self.model.named_parameters())
        if old_names.keys() != new_names.keys():
            raise RuntimeError("Scratch named parameters differ")
        self.pairs = tuple((old, new_names[name]) for name, old in old_names.items())
        mapped = dict(self.pairs)
        self.original_buffers = tuple(model.buffers())
        self.scratch_buffers = tuple(self.model.buffers())
        self.live = optimizer
        for old_group, scratch_group in zip(optimizer.param_groups, self.optimizer.param_groups, strict=True):
            expected = [mapped[p] for p in old_group["params"]]
            if any(p is not q for p, q in zip(expected, scratch_group["params"], strict=True)):
                raise RuntimeError("Scratch Adam parameter mapping differs")
        self.schema = []
        for group in optimizer.param_groups:
            names = {param: name for name, param in old_names.items()}
            settings = {key: value for key, value in group.items() if key != "params"}
            settings["params"] = [names[p] for p in group["params"]]
            self.schema.append(settings)
        self.clocks = {name: self.state_schema(optimizer.state.get(p)) for name, p in old_names.items()}

    @staticmethod
    def state_schema(state):
        if not state:
            return None
        return dict(step=state["step"].item(), tensors={
            key: dict(dtype=str(value.dtype), shape=list(value.shape), device=str(value.device))
            for key, value in state.items()
        })

    @torch.no_grad()
    def reset_model(self):
        torch._foreach_copy_([new for _, new in self.pairs], [old for old, _ in self.pairs])
        if self.scratch_buffers:
            torch._foreach_copy_(self.scratch_buffers, self.original_buffers)
    @torch.no_grad()
    def run(self, layout, gradient, diagonal=None):
        self.reset_model()
        reset_values, original_values = [], []
        for old, new in self.pairs:
            source = self.live.state.get(old)
            if not source:
                self.optimizer.state.pop(new, None)
                continue
            dest = self.optimizer.state[new]
            for key, value in source.items():
                reset_values.append(dest[key])
                original_values.append(value)
        if reset_values:
            torch._foreach_copy_(reset_values, original_values)
        # Adam uses a separate coupled-WD gradient buffer and native moment operations.
        for param, grad in zip(layout.params, gradient, strict=True):
            param.grad = grad
        if diagonal is None:
            self.optimizer.step()
        else:
            step_with_diagonal(self.optimizer, diagonal)
        for (name, param), grad in zip(layout.named, gradient, strict=True):
            before = self.clocks[name]
            after = self.optimizer.state.get(param)
            if grad is None and before is None:
                if after is not None:
                    raise RuntimeError(f"Adam initialized a missing gradient for {name}")
            elif after["step"].item() != (before["step"] if before else 0) + (grad is not None):
                raise RuntimeError(f"Adam clock differs for {name}")
            param.grad = None

    @torch.no_grad()
    def diffs(self, layout):
        updates, first, second = [], [], []
        for old, new in self.pairs:
            if not new.requires_grad:
                continue
            updates.append(new.detach().flatten().double() - old.detach().flatten().double())
            old_state = self.live.state.get(old, {})
            new_state = self.optimizer.state.get(new, {})
            for key, pieces in (("exp_avg", first), ("exp_avg_sq", second)):
                pre, post = old_state.get(key), new_state.get(key)
                if post is None:
                    value = torch.zeros_like(new, dtype=torch.float64)
                elif pre is None:
                    value = post.double()
                else:
                    value = post.double() - pre.double()
                pieces.append(value.flatten())
        return tuple(layout.reorder(parts) for parts in (updates, first, second))


def rank_coordinates(variance, groups):
    """Select a reproducible SHA order among fit-positive coordinates per group."""
    import heapq

    positive = (variance > 0).cpu().numpy()
    result = {}
    for name, spans in groups.items():
        indices = (int(span.start + index) for span in spans
                   for index in np.flatnonzero(positive[span]))
        picks = heapq.nsmallest(
            128, indices, key=lambda index: hashlib.sha256(f"{name}|{index}".encode()).digest(),
        )
        result[name] = torch.as_tensor(picks, device=variance.device, dtype=torch.long)
    return result


def correlation_summary(rows, selection):
    values = np.asarray(rows, dtype=np.float64)
    valid = values.var(0) > 0
    count = int(valid.sum())
    result = dict(selected_coordinates=len(selection), variable_coordinates=count,
                  coordinate_hash=state_digest(selection))
    if count > 1:
        matrix = np.corrcoef(values[:, valid], rowvar=False)
        pairs = matrix[np.triu_indices(count, k=1)]
        result.update(pairs=len(pairs), mean=float(pairs.mean()), mean_abs=float(np.abs(pairs).mean()),
                      rms=float(np.sqrt(np.square(pairs).mean())),
                      max_abs=float(np.abs(pairs).max()),
                      p95_abs=float(np.quantile(np.abs(pairs), .95)))
    return result


def b2_prediction(model, batch, counts):
    model.eval()
    with torch.inference_mode():
        counts["readout_forwards"] += 1
        return model(batch[0].T)


def b2_response(batch, pred, original, clean):
    x, y = batch
    domain = x[:, -1].long()
    delta, vs_clean = pred - original, pred - clean
    quantities = torch.stack((y, pred, F.binary_cross_entropy(pred, y, reduction="none"),
                              delta, delta.square(), vs_clean, vs_clean.square()), dim=2)
    masks = F.one_hot(domain, num_classes=3).transpose(0, 1).to(dtype=quantities.dtype)
    sums = (masks @ quantities.flatten(1)).reshape(3, 2, -1)
    totals = torch.cat((masks.sum(dim=1, keepdim=True), sums.flatten(1)), dim=1).cpu().tolist()
    response = {}
    for d, row in enumerate(totals):
        rows = int(row[0])
        for task in range(2):
            cell = f"d{d}t{task}"
            left = 1 + 7 * task
            positives, p, ll, dx, dx2, dclean, dclean2 = row[left:left + 7]
            response[f"{cell}_rows"] = rows
            response[f"{cell}_positives"] = int(positives)
            if rows:
                response.update({
                    f"{cell}_probability_mean": p / rows,
                    f"{cell}_logloss": ll / rows,
                    f"{cell}_probability_delta_mean": dx / rows,
                    f"{cell}_probability_delta_rms": math.sqrt(dx2 / rows),
                    f"{cell}_probability_vs_clean_mean": dclean / rows,
                    f"{cell}_probability_vs_clean_rms": math.sqrt(dclean2 / rows),
                })
    return response


def update_summary(layout, diffs, clean):
    keys = ("parameter", "exp_avg", "exp_avg_sq")
    values = []
    for spans in layout.group_ranges.values():
        terms = []
        for actual, baseline in zip(diffs, clean, strict=True):
            terms.extend((
                sum(actual[span].square().sum() for span in spans).sqrt(),
                sum((actual[span] - baseline[span]).square().sum() for span in spans).sqrt(),
            ))
        values.append(torch.stack(terms))
    return {group: {f"{name}_{kind}_l2": row[2 * index + offset]
                    for index, name in enumerate(keys)
                    for offset, kind in enumerate(("delta", "vs_clean"))}
            for group, row in zip(layout.group_ranges, torch.stack(values).cpu().tolist(), strict=True)}


def validation_metrics(evaluate, model):
    model.eval()
    values = {key: float(value) for key, value in evaluate(model).items()}
    required = ("macro_auc", "macro_logloss", *CELL_METRICS)
    if any(key not in values for key in required) or not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError("S2 requires six finite full-Validation cells")
    for stat in ("auc", "logloss"):
        values[f"d1_two_task_{stat}"] = .5 * (values[f"d1t0_{stat}"] + values[f"d1t1_{stat}"])
    return values


def mean_records(records):
    return {key: math.fsum(record[key] for record in records) / len(records) for key in records[0]}


def mc_interval(values, resamples):
    blocks = np.asarray(values, dtype=np.float64).reshape((-1, BLOCKS)).mean(0)
    average = float(blocks.mean())
    se = float(blocks.std(ddof=1) / math.sqrt(BLOCKS))
    radius = float(t.ppf(.975, BLOCKS - 1)) * se
    return dict(mean=average, se=se, ci95=[average - radius, average + radius],
                block_bootstrap_ci95=np.quantile(blocks[resamples].mean(1), [.025, .975]).tolist())


class AnchorAudit:
    def __init__(self, model, optimizer, train_batches, context, stop):
        self.context, self.stop = context, stop
        self.phase, self.draw, self.action = "setup", None, None
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.s1 = {}
        self.raw = {action: [] for action in ACTIONS}
        self.validation_calls = 0
        self.validation_seconds = {action: 0. for action in ACTIONS}
        self.phases = {}
        self.source = view_source(type(model))
        self.scratch = ReusableAdam(model, optimizer)
        self.b1, self.b2 = train_batches
        self.layout = Layout(self.scratch.model, list(context["feature_names"]), self.b1[0])
        self.device = self.layout.device
        self.probe = FixedGradients(self.scratch.model, self.layout, self.b1, context)
        self.phases["before_s1"] = resources(self.device, sample_process=True)
        self.s1.update(
            fit_split="train", fit_batch="epoch1_batch1",
            field_scope=self.layout.fields, train_examples=len(self.b1[0]), d0_rows=self.probe.rows,
            d0_coverage=self.probe.rows / len(self.b1[0]),
            domain_task_support=self.domain_task_support(self.b1),
            fit_precision="float64", views="EXP069 original single-domain Gaussian",
            kappa=.1, mix_lambda=.5, looks=[], fit_draws=0,
        )

    @staticmethod
    def domain_task_support(batch):
        x, y = batch
        return {f"d{d}t{task}": {"rows": int(mask.sum()), "positives": int(y[mask, task].sum()),
                                 "negatives": int(mask.sum() - y[mask, task].sum())}
                for d in range(3) for mask in (x[:, -1] == d,) for task in range(2)}

    def fit(self):
        self.phase = "s1_fit"
        start = time.perf_counter()
        if self.stop():
            return None
        loss, clean, clean_tasks, zeros = check_clean(self.probe)
        self.s1.update(clean_loss=loss, zero_checks=zeros, clean_gradient=self.layout.grad_schema(clean))
        base = self.layout.pack(clean)
        base_tasks = tuple(self.layout.pack(g) for g in clean_tasks)
        fit = Moments(self.layout.size, self.device)
        task_moments = tuple(Moments(self.layout.size, self.device) for _ in range(2))
        precision = FitPrecision(self.layout)
        fit_losses = []

        for draw in range(LOOKS[-1]):
            self.draw = draw
            if self.stop():
                return None
            draw_loss, gradient, tasks, _ = self.probe.run("fit", draw, tasks=True, check_domains=draw == 0)
            residual = self.layout.pack(gradient) - base
            if draw == 0:
                self.s1["first_true_gradient"] = self.layout.grad_schema(gradient)
                self.s1["covered_domain_check"] = {"d0": "active", "d1": "zero", "d2": "zero"}
                self.phases["s1_allocated"] = resources(self.device, sample_process=True)
            if fit.n == 0:
                self.s1["none_mask_changes"] = {name: 0 for name, _ in self.layout.named}
            for (name, _), g, c in zip(self.layout.named, gradient, clean, strict=True):
                self.s1["none_mask_changes"][name] += (g is None) != (c is None)
            fit.add(residual)
            fit_losses.append(draw_loss - loss)
            precision.add(draw, residual[:self.layout.shared_size])
            for moments, task, task_base in zip(task_moments, tasks, base_tasks, strict=True):
                moments.add(self.layout.pack(task) - task_base)
            self.s1["fit_draws"] = fit.n
            if fit.n in LOOKS:
                look = precision.look(fit.n)
                if not bool(fit.squares.isfinite().all()) or not all(
                    bool(moments.squares.isfinite().all()) for moments in task_moments
                ):
                    raise FloatingPointError("Nonfinite S1 gradient residual statistics")
                if not bool(fit.centered[:self.layout.shared_size].count_nonzero()):
                    look["status"] = "DEGENERATE"
                self.s1["looks"].append(look)
                self.s1["status"] = look["status"]
                if look["status"] in ("PASS", "DEGENERATE"):
                    break

        elapsed = time.perf_counter() - start
        statistics = fit.statistics()
        self.s1.update(
            fit=self.layout.summaries(*statistics),
            tasks={f"d0t{task}": self.layout.summaries(*moments.statistics())
                   for task, moments in enumerate(task_moments)},
            domain_residual={"d0": "full_gradient_fit_and_task_components",
                             **{f"d{d}": dict(loss=0., mean_squared_norm=0., raw_second_energy=0.,
                                              centered_variance_energy=0.)
                                for d in (1, 2)}},
            fit_loss_delta_mean=math.fsum(fit_losses) / len(fit_losses),
            fit_seconds=elapsed, fit_model_calls=self.probe.counts.copy(),
        )
        self.phases["after_s1"] = resources(self.device, sample_process=True)
        return clean, statistics

    def action_result(self, action, gradient, evaluate, original, clean_prediction, clean_diffs, variance=None):
        self.action = action
        self.scratch.run(self.layout, gradient, diagonal=variance)
        diffs = self.scratch.diffs(self.layout)
        prediction = b2_prediction(self.scratch.model, self.b2, self.probe.counts)
        if action == "CLEAN":
            clean_prediction, clean_diffs = prediction, diffs
        elif action == "V-EXACT" and not all(torch.equal(d, c) for d, c in zip(diffs[1:], clean_diffs[1:], strict=True)):
            raise RuntimeError("V-EXACT canonical moments differ from CLEAN")
        result = dict(draw=self.draw, train_b2=b2_response(self.b2, prediction, original, clean_prediction),
                      optimizer_updates=update_summary(self.layout, diffs, clean_diffs))
        started = time.perf_counter()
        result["validation"] = validation_metrics(evaluate, self.scratch.model)
        self.validation_seconds[action] += time.perf_counter() - started
        self.validation_calls += 1
        self.raw[action].append(result)
        return prediction, diffs, result

    def compare(self, clean, statistics, evaluate):
        self.phase, self.draw = "s2", None
        layout, device = self.layout, self.device
        n = self.s1["fit_draws"]
        base = layout.pack(clean)
        mean, _, variance = statistics
        shared = slice(0, layout.shared_size)
        self.s2_started = time.perf_counter()
        diagonal = {parameter: variance[layout.ranges[name]].reshape_as(parameter)
                    for name, parameter in layout.named if name in layout.fields}
        original = b2_prediction(self.scratch.model, self.b2, self.probe.counts)
        if self.stop():
            return False
        clean_prediction, clean_diffs, _ = self.action_result(
            "CLEAN", clean, evaluate, original, None, None,
        )
        self.phases["s2_first_validation"] = resources(device, sample_process=True)
        if self.stop():
            return False
        self.action_result("V-EXACT", clean, evaluate, original, clean_prediction, clean_diffs, variance=diagonal)
        if not bool(variance[shared].count_nonzero()) and self.raw["CLEAN"][0]["validation"] != self.raw["V-EXACT"][0]["validation"]:
            raise RuntimeError("Zero variance failed to recover native Adam")
        ref = Moments(layout.size, device)
        diag = Moments(layout.size, device)
        scale = variance.sqrt()
        groups = {**layout.group_ranges,
                  **{name: [layout.ranges[name]] for name in layout.fields}}
        coordinates = rank_coordinates(variance, groups)
        ref_samples = {name: [] for name in coordinates}
        diag_samples = {name: [] for name in coordinates}
        # Transfer only the selected correlation coordinates per draw.
        sample_indices = torch.cat(tuple(coordinates.values()))
        offsets = np.cumsum([0, *(len(v) for v in coordinates.values())])
        for draw in range(n):
            self.draw = draw
            if self.stop():
                return False
            self.action = "TRUE"
            self.scratch.reset_model()
            loss, actual, _, _ = self.probe.run("g_ref", draw)
            residual = layout.pack(actual) - base
            ref.add(residual)
            true_center_norm = (residual[shared] - mean[shared]).norm()
            _, _, result = self.action_result("TRUE", actual, evaluate, original, clean_prediction, clean_diffs)
            result.update(train_gd0_loss=loss, true_shared_center_residual_l2=float(true_center_norm))
            sampled = residual[sample_indices].cpu().numpy()
            for index, name in enumerate(ref_samples):
                ref_samples[name].append(sampled[offsets[index]:offsets[index + 1]])
            if self.stop():
                return False
            iso = torch.randn(layout.shared_size, device=device, dtype=torch.float64,
                              generator=device_generator(self.context, "iso", draw, device))
            iso.mul_(true_center_norm / iso.norm())
            _, _, result = self.action_result(
                "ISO", layout.noisy_gradient(clean, iso), evaluate, original, clean_prediction, clean_diffs,
            )
            result["injected_shared_l2"] = float(iso.norm())
            if self.stop():
                return False
            noise = torch.randn(layout.size, device=device, dtype=torch.float64,
                                generator=device_generator(self.context, "diag", draw, device)).mul_(scale)
            diag.add(noise)
            sampled = noise[sample_indices].cpu().numpy()
            for index, name in enumerate(diag_samples):
                diag_samples[name].append(sampled[offsets[index]:offsets[index + 1]])
            _, _, result = self.action_result(
                "DIAG", layout.noisy_gradient(clean, noise[shared]), evaluate, original, clean_prediction, clean_diffs,
            )
            result["injected_shared_l2"] = float(noise[shared].norm())

        ref_stats = ref.statistics()
        diag_stats = diag.statistics()
        self.s1.update(
            correlation_selection="ascending SHA-256 of group name and packed index within fit-positive support",
            true_correlations={name: correlation_summary(ref_samples[name], ids)
                               for name, ids in coordinates.items()},
            diag_correlations={name: correlation_summary(diag_samples[name], ids)
                               for name, ids in coordinates.items()},
            diag=layout.summaries(*diag_stats),
        )
        reference = layout.summaries(*ref_stats)
        self.s2_reference = dict(fit=self.s1["fit"]["groups"]["shared_embedding"],
                                 reference=reference,
                                 comparison=variance_comparison(variance, ref_stats[2], groups))
        self.phases["after_s2"] = resources(device, sample_process=True)
        self.s2_seconds = time.perf_counter() - self.s2_started
        return True

    def s2_payload(self, complete):
        actions = {name: mean_records([row["validation"] for row in draws])
                   for name, draws in self.raw.items() if draws}
        payload = dict(status="COMPLETE" if complete else "INCOMPLETE", actions=actions, draws=self.raw,
                       validation_scope="full_Validation", train_response_scope="epoch1_batch2",
                       b2_support=self.domain_task_support(self.b2), validation_calls=self.validation_calls,
                       validation_seconds=self.validation_seconds, K=self.s1["fit_draws"])
        if not complete:
            return payload
        clean = actions["CLEAN"]
        payload["deltas_vs_clean"] = {name: {key: value - clean[key] for key, value in metrics.items()}
                                      for name, metrics in actions.items()}
        payload["train_b2_actions"] = {name: mean_records([row["train_b2"] for row in draws])
                                        for name, draws in self.raw.items()}
        payload["optimizer_actions"] = {
            name: {group: mean_records([row["optimizer_updates"][group] for row in draws])
                   for group in self.layout.group_ranges} for name, draws in self.raw.items()
        }
        rng = np.random.default_rng(protocol.derive_seed(mc_key(self.context, "bootstrap", 0)))
        resamples = rng.integers(0, BLOCKS, size=(4096, BLOCKS))
        payload["delta_monte_carlo"] = {
            name: {key: mc_interval([row["validation"][key] - clean[key] for row in self.raw[name]], resamples)
                   for key in clean} for name in RANDOM_ACTIONS
        }
        payload["control_monte_carlo"] = {
            name: {key: mc_interval(
                [row["validation"][key] - ref["validation"][key]
                 for row, ref in zip(self.raw[name], self.raw["TRUE"], strict=True)], resamples,
            ) for key in clean} for name in ("ISO", "DIAG")
        }
        payload["v_exact_vs_true_monte_carlo"] = {
            key: mc_interval([actions["V-EXACT"][key] - row["validation"][key] for row in self.raw["TRUE"]], resamples)
            for key in clean
        }
        payload["independent_true_variance"] = self.s2_reference
        payload["s2_seconds"] = self.s2_seconds
        return payload

    def receipt(self, status):
        n = self.s1["fit_draws"]
        return dict(
            status=status, s1_status=self.s1.get("status"), anchor=dict(
                seed=self.context["seed"], epoch=self.context["epoch"], global_step=self.context["global_step"],
                row_digest=self.context["row_digest"], row_digest_b2=self.context["row_digest_b2"],
            ),
            source_files=self.source, torch_version=str(torch.__version__), device=str(self.device),
            source_identity={key: self.context.get(key) for key in (
                "arm", "config_hash", "data_hash", "source_hash", "init_hash", "trajectory_id",
                "row_order_hash", "model_hash", "rng_hash",
            )},
            fixed_batches=self.context.get("fixed_batches"),
            worker_optimizer_flags=self.context.get("optimizer_flags"),
            adam_param_groups=self.scratch.schema, adam_per_parameter=self.scratch.clocks,
            canonical_v_exact_moments_equal_clean=bool(self.raw["V-EXACT"]),
            counts=dict(**self.probe.counts, validation_evaluations=self.validation_calls,
                        s2_steps={name: len(draws) for name, draws in self.raw.items()}),
            elapsed_seconds=time.perf_counter() - self.started, cpu_seconds=time.process_time() - self.cpu_started,
            resources={"stages": self.phases, "exit": resources(self.device)},
            rng=dict(
                key_template="scheme2-v1|kuairand|seed|epoch|global_step|row_digest|purpose|draw",
                derivation="SHA-256 first eight bytes interpreted little-endian and masked to 63 bits",
                dropout_rng_hash=state_digest(self.probe.lock), dropout_lock="anchor train RNG restored before each draw",
                purposes={purpose: dict(first=mc_key(self.context, purpose, 0),
                                        last=mc_key(self.context, purpose, max(0, n - 1) if purpose != "bootstrap" else 0))
                          for purpose in ("fit", "g_ref", "diag", "iso", "bootstrap")},
            ),
            progress=dict(phase=self.phase, action=self.action, draw=self.draw, fit_draws=n),
            raw_draws={"s2.json": "draws"}, test_access_count=0,
        )


def variance_comparison(fit, reference, groups):
    values = []
    for spans in groups.values():
        fit_energy = sum(fit[span].sum() for span in spans)
        ref_energy = sum(reference[span].sum() for span in spans)
        abs_error = sum((fit[span] - reference[span]).abs().sum() for span in spans)
        values.append(torch.stack((fit_energy, ref_energy, abs_error)))
    return {name: dict(fit_energy=f, reference_energy=r, absolute_coordinate_error_l1=e,
                       relative_error_to_fit=e / f if f else None)
            for name, (f, r, e) in zip(groups, torch.stack(values).cpu().tolist(), strict=True)}


def audit_anchor(model, optimizer, shadows, train_batches, evaluate_validation, context, emit, stop_requested):
    """Evaluate the two diagnostics and publish scalar receipts for one real WD anchor."""
    device = next(model.parameters()).device
    before = live_hashes(model, optimizer, shadows, device)
    natural_rng = rng_state(device)
    audit = None
    status = "TECHNICAL_UNRESOLVED"
    error = None
    try:
        if STEP_BY_EPOCH[context["epoch"]] != context["global_step"] or context["seed"] not in range(2022, 2027):
            raise ValueError("Unexpected seed or anchor clock")
        for x, y in train_batches:
            if (
                x.shape != (1024, len(context["feature_names"])) or y.shape != (1024, 2)
                or x.dtype != torch.float32 or y.dtype != torch.float32 or x.device != device or y.device != device
            ):
                raise ValueError("The diagnostic requires two complete fixed FP32 Train batches")
        if not context["row_digest"] or not context["row_digest_b2"]:
            raise ValueError("Missing fixed E1 ordered row digests")
        audit = AnchorAudit(model, optimizer, train_batches, context, stop_requested)
        fit = audit.fit()
        if fit is None:
            status = "STOPPED"
        else:
            clean, statistics = fit
            status = "COMPLETE" if audit.compare(clean, statistics, evaluate_validation) else "STOPPED"
        emit("s1.json", audit.s1)
        emit("s2.json", audit.s2_payload(status == "COMPLETE"))
    except BaseException as failure:
        status = "TECHNICAL_UNRESOLVED"
        error = dict(code=type(failure).__name__, message=str(failure))
        if audit is not None and not isinstance(failure, torch.OutOfMemoryError):
            emit("s1.json", audit.s1)
            emit("s2.json", audit.s2_payload(False))
        raise
    finally:
        # Scratches are isolated, and the process RNG is the only live state restored.
        restore_rng(natural_rng, device)
        after = live_hashes(model, optimizer, shadows, device)
        receipt = audit.receipt(status) if audit is not None else dict(
            status=status, anchor={key: context.get(key) for key in ("seed", "epoch", "global_step")},
            test_access_count=0,
        )
        receipt.update(before=before, after=after, state_equal=(before == after), error=error)
        if before != after:
            receipt.update(status="TECHNICAL_UNRESOLVED",
                           error=dict(code="LiveStateMutation", message="Live anchor identity changed"))
        emit("receipt.json", receipt)
        if before != after:
            raise RuntimeError("Live anchor identity changed")
    return receipt
