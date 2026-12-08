"""Local interventions on the frozen fixed1 and HyperGate A2 backbones."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.kuairand_diagnosis_20261205._hypergate import (
    HyperGateAdapter, _masked_mean, _task_targets,
)

D1 = "D1_M3_NO_EMB_WD"
D2 = "D2_M3_LOWRANK_STAR"
D3 = "D3_M3_SHARED_HEAD"
D4 = "D4_HG_NO_AUX"
D5 = "D5_HG_FUSION_ONLY"
GATES = {D4: (True, True, True), D5: (False, False, True)}
GATE_KEYS = ("enable_embedding_gate", "enable_biasing_gate", "enable_fusion_gate")


class Phase1M3(baseline.views.MDMTRec):
    def forward(self, x, test_flag=False):
        masks = [(x[-1, :].detach() == d) for d in range(self.domain_num)]
        input_emb = self.embedding(x, self.features, squeeze_dim=True)
        emb = self.star(input_emb, masks)

        # Follow fixed1's gate, expert and task-major head order.
        gates = [gate(emb.detach()).unsqueeze(1) for gate in self.gate]
        shared = torch.stack([expert(emb) for expert in self.expert], dim=1)
        domains = self.mix_experts([expert(emb) for expert in self.domain_expert], self.bal_d)
        tasks = self.mix_experts([expert(emb) for expert in self.task_expert], self.bal_t)

        result = emb.new_zeros((len(emb), self.task_num))
        for t in range(self.task_num):
            for d in range(self.domain_num):
                fused = (torch.bmm(gates[t * self.domain_num + d], shared).squeeze(1)
                         + self.exp_d * domains[d] + self.exp_t * tasks[t])
                probability = self.head(fused, t, d).squeeze(1).sigmoid()
                result[:, t] = torch.where(masks[d], probability, result[:, t])
        return result

    @staticmethod
    def mix_experts(experts, own_weight):
        other_weight = (1 - own_weight) / (len(experts) - 1)
        mixtures = []
        for i, expert in enumerate(experts):
            mixture = own_weight * expert
            for j, other in enumerate(experts):
                if i != j:
                    mixture += other_weight * other
            mixtures.append(mixture)
        return mixtures

    def star(self, input_emb, masks):
        skip = self.skip_conn(input_emb)
        emb = input_emb.new_zeros((len(input_emb), self.star_dim[1]))
        for d, bias in enumerate(self.slot_bias):
            output = input_emb @ self.star_weight(d) + bias + self.shared_bias
            emb = torch.where(masks[d].unsqueeze(1), output, emb)
        return self.star_mlp(emb) + skip

    def star_weight(self, domain):
        return torch.multiply(self.slot_weight[domain], self.shared_weight)

    def head(self, fused, task, domain):
        return self.tower[task * self.domain_num + domain](fused)


class LowRankSTAR(Phase1M3):
    def star_weight(self, domain):
        return self.shared_weight * (1 + self.modulation(domain))

    def modulation(self, domain):
        return self.star_u[domain] @ self.star_v[domain]


class SharedHead(Phase1M3):
    def head(self, fused, task, domain):
        return self.shared_tower[task](self.film(fused, domain))

    def film(self, fused, domain):
        return (1 + self.gamma[domain]) * fused + self.beta[domain]


class Phase1HyperGate(HyperGateAdapter):
    def _forward_terms(self, x, domain=None, labels=None, mask=None, *, moments=None):
        if self.gates == GATES[D4] and moments is None:
            return super()._forward_terms(x, domain, labels, mask)
        batch, d = self._batch(x, domain, labels)
        core = self.network
        model_cfg = core.config["model"]
        emb = core.embedding(batch).flatten(1)
        anchor_ids = d + 1

        domain_aug = core.domain_aug_module(emb.detach())
        domain_anchor = core.domain_anchor_embedding(anchor_ids)
        domain_control = torch.cat((domain_aug, domain_anchor.detach()), dim=-1)
        task_aug = core.task_aug_module(emb.detach())
        task_anchor = core.task_anchor_embedding.weight
        aux_domain = F.cross_entropy(domain_aug @ core.domain_anchor_embedding.weight[1:].T, d)

        expert_input = torch.cat((emb, core.domain_embedding(anchor_ids)), dim=-1)
        embedding_enabled, biasing_enabled, _ = self.gates
        embedding_weights = None
        if embedding_enabled:
            expert_input, embedding_weights = core.domain_gate(
                domain_control, expert_input, return_weights=moments is not None,
            )
        if biasing_enabled:
            biases = [gate(domain_control) for gate in core.biasing_gate]
        else:
            biases = [expert_input.new_zeros(width) for width in model_cfg["expert_mlp_layer"]]
        experts = torch.stack([expert(expert_input, biases) for expert in core.experts], dim=1)

        logits, weights_by_task, task_aux_values = [], [], []
        for t, task_name in enumerate(core.frating):
            task_anchor_i = task_anchor[t].unsqueeze(0).expand(len(x), -1)
            task_control = torch.cat((task_aug, task_anchor_i.detach(), domain_control), dim=-1)
            weights = core.fusion_gates[task_name](task_control)
            weights_by_task.append(weights)
            fused = (weights.unsqueeze(-1) * experts).sum(1)
            logits.append(core.towers[task_name](fused).squeeze(-1))
            if labels is not None:
                targets, valid = _task_targets(labels[:, t], None if mask is None else mask[:, t])
                raw = F.binary_cross_entropy_with_logits(
                    task_aug @ task_anchor[t], targets, reduction="none",
                )
                task_aux_values.append(_masked_mean(raw, valid))

        if moments is not None:
            moments.add(d, embedding_weights, biases if biasing_enabled else (), weights_by_task)
        output = torch.stack(logits, dim=1)
        task_aux = sum(task_aux_values, output.new_zeros(()))
        return output, dict(domain_aux=aux_domain * model_cfg["lambda_d"],
                            task_aux=task_aux * model_cfg["lambda_t"],
                            domain_id=d, anchors=anchor_ids)

    def forward(self, x, domain=None, *, moments=None):
        return self._forward_terms(x, domain, moments=moments)[0]


def validate_gates(arm, gates):
    if arm not in GATES or len(gates) != 3 or any(type(gate) is not bool for gate in gates):
        raise ValueError(f"Invalid HyperGate gates for {arm}: {gates}")
    if tuple(gates) != GATES[arm]:
        raise ValueError(f"{arm} requires HyperGate gates {GATES[arm]}")


def build_model(bundle, arm, seed, gates=None):
    if arm in GATES:
        gates = GATES[arm] if gates is None else gates
        validate_gates(arm, gates)
        model = baseline.build_model(bundle, baseline.HG)
        model.__class__ = Phase1HyperGate
        model.gates = tuple(gates)
        switches = dict(zip(GATE_KEYS, gates, strict=True))
        model.config.update(switches)
        model.network.config["model"].update(switches)
        model.network.enable_domain_gate, model.network.enable_biasing_gate, model.network.enable_fusion_gate = gates
        if arm == D4:
            model.config.update(lambda_d=0., lambda_t=0.)
            model.network.config["model"].update(lambda_d=0., lambda_t=0.)
        return model

    if arm not in (D1, D2, D3) or gates is not None:
        raise ValueError(f"Invalid fixed1 configuration for {arm}")
    model = baseline.build_model(bundle, baseline.A1)
    if arm == D2:
        model.__class__ = LowRankSTAR
        in_width, out_width = model.shared_weight.shape
        rng = torch.Generator(device="cpu").manual_seed(seed)
        model.star_u = nn.ParameterList([
            nn.Parameter(nn.init.kaiming_uniform_(torch.empty(in_width, 16), generator=rng))
            for _ in range(model.domain_num)
        ])
        model.star_v = nn.ParameterList([
            nn.Parameter(torch.zeros(16, out_width)) for _ in range(model.domain_num)
        ])
        del model.slot_weight
        model.star_mlp.domain_specific.append(nn.Dropout(.3))
    elif arm == D3:
        model.__class__ = SharedHead
        model.shared_tower = nn.ModuleList([model.tower[t * 3] for t in range(model.task_num)])
        del model.tower
        width = model.shared_tower[0][0].in_features
        model.gamma = nn.Parameter(torch.zeros(model.domain_num, width))
        model.beta = nn.Parameter(torch.zeros(model.domain_num, width))
        model.bal_d = .5
    return model


def make_optimizer(model, arm, config):
    if arm != D1:
        return baseline.make_optimizer(model, config)
    embedding = [param for param in model.embedding.parameters() if param.requires_grad]
    embedding_ids = {id(param) for param in embedding}
    other = [param for param in model.parameters() if param.requires_grad and id(param) not in embedding_ids]
    return torch.optim.Adam(
        [{"params": embedding, "weight_decay": 0.}, {"params": other, "weight_decay": config["weight_decay"]}],
        lr=config["lr"], betas=tuple(config["betas"]), eps=config["eps"], **config["adam_backend"],
    )
