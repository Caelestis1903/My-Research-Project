"""EXP088 MGOE with configurable aggregation scale and cold-user lookup."""

import torch
from torch.nn import functional as F

from ...MGOE.model import MGOE as OriginalMGOE, product_logits


class MGOE(OriginalMGOE):
    def __init__(self, arrays, receipt, config):
        super().__init__(arrays, receipt, config["architecture"])
        self.source_count = config.get("attention_scale", "normalized") == "source_count"
        self.snapshot_oov = config.get("cold_user_embedding", "entity") == "snapshot_oov"

    def macro(self, attention, centers, neighbors, valid, weights):
        values = attention.macro(centers, neighbors, valid, weights)
        if self.source_count:
            count = valid.sum(dim=-1, keepdim=True)
            values = tuple(value * count for value in values)
        return values

    def history(self, attention, centers, neighbors, valid):
        values = attention.history(centers, neighbors, valid)
        if self.source_count:
            values = values * valid.sum(dim=-1, keepdim=True)
        return values

    def micro_user_ids(self, user, version):
        if self.snapshot_oov:
            return user.masked_fill(~self.u_seen[version, user], len(self.u_vocab) + 1)
        return user

    def forward(self, batch, *, diagnostics=False):
        user, item, version = self.batch_keys(batch)
        u_micro = self.user_embed(self.micro_user_ids(user, version)).split(self.dim, dim=-1)
        i_micro = self.item_embed(item).split(self.dim, dim=-1)
        u_macro = self.u_macro_embed.weight.split(self.dim, dim=-1)
        i_macro = self.i_macro_embed.weight.split(self.dim, dim=-1)

        u_valid, i_valid = self.u_active[version], self.i_active[version]
        u1, u2 = self.u_1[version, user], self.u_2[version, user]
        i1, i2 = self.i_1[version, item], self.i_2[version, item]
        macro_experts = []
        for slot, (u_attention, i_attention) in enumerate(zip(self.user_attention, self.item_attention)):
            u1_emb, i2_emb = self.macro(i_attention, i_micro[slot], i_macro[slot], i_valid, (u1, i2))
            u2_emb, i1_emb = self.macro(u_attention, u_micro[slot], u_macro[slot], u_valid, (u2, i1))
            macro_experts.append(torch.cat((u1_emb, u2_emb, i1_emb, i2_emb), dim=-1))
        stacked_macro = torch.stack(macro_experts, dim=1)

        u_history_ids = self.u_recent[version, user]
        i_history_ids = self.i_recent[version, item]
        inputs = []
        for task in range(2):
            gate = self.macro_gates[task](macro_experts[task]).softmax(dim=-1)
            macro = torch.bmm(gate.unsqueeze(1), stacked_macro).squeeze(1)
            mu1, mu2, mi1, mi2 = macro.split(2 * self.dim, dim=-1)

            slot = slice(task * self.dim, (task + 1) * self.dim)
            u_ids, i_ids = u_history_ids[:, task], i_history_ids[:, task]
            u_history = self.history(self.item_attention[task], i_micro[task],
                                     F.embedding(u_ids, self.item_embed.weight[:, slot]), u_ids.ne(0))
            i_history = self.history(self.user_attention[task], u_micro[task],
                                     F.embedding(i_ids, self.user_embed.weight[:, slot]), i_ids.ne(0))
            inputs.append(torch.cat((u_micro[task], mu1, mu2, u_history,
                                     i_micro[task], mi1, mi2, i_history), dim=-1))

        first, last, _ = self.fusion(*inputs)
        z0 = self.towers[0](first).squeeze(-1)
        z1 = self.towers[1](last).squeeze(-1) + self.cascade * torch.sigmoid(z0)
        count = self.correction_count(user, item, version)
        base = torch.stack((z0, z1), dim=1)
        logits = product_logits(base, torch.stack((torch.full_like(z0, 10), count.to(z0.dtype)), dim=1))
        if diagnostics:
            return logits, base, self.u_seen[version, user], count
        return logits
