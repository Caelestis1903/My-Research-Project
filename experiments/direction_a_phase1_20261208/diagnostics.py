"""Train-token and streaming Validation-gate diagnostics."""
import numpy as np
import torch

from experiments.kuairand_diagnosis_20261205 import train as baseline

from .models import D2

TOKEN_GROUPS = ("d1_high_frequency", "d2_exclusive", "d2_low_frequency")


class EmbeddingGroups:
    def __init__(self, model, bundle):
        self.fields = []
        self.groups = {name: [] for name in TOKEN_GROUPS}
        domain = bundle.train_x[:, -1].astype(np.int64)
        for j, field in enumerate(bundle.features.columns[:-1]):
            width = model.embedding.embed_dict[str(j)].num_embeddings
            token = bundle.train_x[:, j].astype(np.int64)
            counts = np.bincount(domain * width + token, minlength=3 * width).reshape(3, width)
            d0, d1, d2 = counts
            mask_high = np.zeros(width, dtype=bool)
            observed = np.flatnonzero(d1[1:]) + 1
            ordered = observed[np.lexsort((observed, -d1[observed]))]
            mask_high[ordered[:(len(ordered) + 9) // 10]] = True
            masks = (mask_high, (d2 > 0) & (d0 == 0) & (d1 == 0),
                     (d2 > 0) & (counts.sum(axis=0) <= 10))
            self.fields.append(dict(index=j, field=field, vocab_size=width, oov_by_domain=counts[:, 0].tolist()))
            for name, mask in zip(TOKEN_GROUPS, masks, strict=True):
                mask[0] = False
                self.groups[name].append((mask, baseline.bytes_sha(mask)))

    @torch.inference_mode()
    def summarize(self, model, arm):
        tables = model.embedding.embed_dict
        views = [tables[str(j)].weight.detach().cpu().numpy().astype(np.float64)
                 for j in range(len(self.fields))]
        squared = [np.square(weights).sum(axis=1) for weights in views]
        groups = {}
        for name, masks in self.groups.items():
            fields = []
            total_count = 0
            total_squared = 0.
            for info, (mask, mask_hash), norms in zip(self.fields, masks, squared, strict=True):
                count = int(mask.sum())
                norm_squared = float(norms[mask].sum())
                fields.append(dict(**info, **norm_stats(count, norm_squared), mask_sha256=mask_hash))
                total_count += count
                total_squared += norm_squared
            groups[name] = dict(
                **norm_stats(total_count, total_squared),
                mask_sha256=baseline.digest([field["mask_sha256"] for field in fields]),
                fields=fields,
            )
        domain_table = tables[str(len(self.fields))].weight.detach().cpu().numpy().astype(np.float64)
        domains = [dict(domain=d, l2=float(np.linalg.norm(row))) for d, row in enumerate(domain_table)]
        star_type = "low_rank_modulation" if arm == D2 else "slot_weight"
        star = [model.modulation(d) if arm == D2 else model.slot_weight[d] for d in range(3)]
        norms = [float(matrix.double().norm()) for matrix in star]
        return dict(embedding_groups=groups, domain_embedding=domains,
                    star=dict(type=star_type, frobenius_l2_by_domain=norms))


def norm_stats(count, squared):
    return dict(count=count, frobenius_l2=squared ** .5 if count else None,
                rms_id_l2=(squared / count) ** .5 if count else None)


class GateMoments:
    """Keep domain counts and component-wise first and second moments on device."""
    @torch.inference_mode()
    def add(self, domain, embedding, biases, fusion):
        layers = ([] if embedding is None else [embedding]) + list(biases) + list(fusion)
        values = torch.cat(layers, dim=1).double()
        domain_mask = (torch.arange(3, device=domain.device)[:, None] == domain).double()
        count = domain_mask.sum(dim=1)
        sums = domain_mask @ values
        square_sums = domain_mask @ values.square()
        if not hasattr(self, "count"):
            self.count, self.sums, self.square_sums = count, sums, square_sums
            self.embedding_width = embedding.shape[1] if embedding is not None else 0
            self.bias_widths = [layer.shape[1] for layer in biases]
        else:
            self.count += count
            self.sums += sums
            self.square_sums += square_sums

    @torch.inference_mode()
    def summarize(self, expected_counts):
        counts = tuple(int(n) for n in self.count.tolist())
        if counts != tuple(expected_counts):
            raise ValueError(f"Gate diagnostic Validation coverage differs: {counts}")
        mean = (self.sums / self.count[:, None]).cpu().numpy()
        mean_square = (self.square_sums / self.count[:, None]).cpu().numpy()
        sd = (mean_square - np.square(mean)).clip(min=0.) ** .5
        domains = []
        for d, count in enumerate(counts):
            start = 0
            embedding = compact_moments(mean[d], mean_square[d], sd[d], 0, self.embedding_width, 1.)
            start += self.embedding_width
            biases = []
            for width in self.bias_widths:
                biases.append(compact_moments(mean[d], mean_square[d], sd[d], start, width, 0.))
                start += width
            fusion = [dict(task=t, expert_mean=mean[d, start + t * 4:start + (t + 1) * 4].tolist(),
                           expert_population_sd=sd[d, start + t * 4:start + (t + 1) * 4].tolist())
                      for t in range(2)]
            domains.append(dict(
                domain=d, rows=count,
                domain_gate=dict(disabled=not self.embedding_width, statistics=embedding),
                biasing_gate=dict(disabled=not self.bias_widths, statistics=biases or None),
                fusion_gate=dict(disabled=False, statistics=fusion),
            ))
        return dict(gate_by_domain=domains)


def compact_moments(mean, mean_square, sd, start, width, neutral):
    if not width:
        return None
    sl = slice(start, start + width)
    deviation = np.maximum(mean_square[sl] - 2 * neutral * mean[sl] + neutral ** 2, 0.)
    return dict(mean=float(mean[sl].mean()), mean_population_sd=float(sd[sl].mean()),
                neutral_rms=float(deviation.mean() ** .5))
