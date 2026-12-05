"""Small source-identity and numerical checks without an experiment trajectory."""
import argparse
import copy
import json

import numpy as np
import torch
from torch import nn

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.protocol import equal
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import views
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.protocol import view_key

from . import train
from ._gaussian_objectives import losses, update_ema
from .provenance import LOCK, bytes_sha, load_inputs, verify_local_sources

B1 = "B1_GD0_DETACH_EMB"
B2 = "B2_GD02_DETACH_EMB"


def check_first_draws(bundle, device):
    for seed in train.SEEDS:
        train.setup(seed, B2, device)
        model = train.build_model(bundle, B2).to(device)
        generator = torch.Generator().manual_seed(seed + 11000)
        order = train.epoch_order(seed, len(bundle.train_y), 1, generator)
        rows = order[:40960]
        x, ids = bundle.train_x[rows], bundle.train_row_ids[rows]
        init_hash = train.state_digest(model.state_dict())
        order_hash = bytes_sha(bundle.train_row_ids[order])
        batch_hash = bytes_sha(ids)
        for arm, reference in ((B1, "G-D0"), (B2, "G-D02")):
            historical = LOCK["gaussian_first_batches"][reference][str(seed)]
            target_views = []
            for domain in train.ARMS[arm]:
                key = view_key("kuairand", seed, "train", 1, "gaussian", 1)
                size = int((x[:, -1] == domain).sum())
                drawn = views.draw_view(model, size, "gaussian", key, device)
                target_views.append(train.trace_view(dict(drawn, domain=domain, rows=size), x, ids))
            assert init_hash == historical["init_hash"]
            assert order_hash == historical["order_hash"]
            assert batch_hash == historical["original_row_hash"]
            assert historical["global_step"] == 1 and historical["batch"] == 1
            for actual, expected in zip(target_views, historical["views"], strict=True):
                if device.type == "cpu":
                    expected = {**expected, "noise_hash": actual["noise_hash"]}
                assert actual == expected, (seed, arm, actual, expected)


def check_detach(bundle, device):
    train.setup(2022, B2, device)
    detached = train.build_model(bundle, B2).to(device)
    attached = copy.deepcopy(detached)
    attached.__class__ = views.MDMTRec
    order = train.epoch_order(2022, len(bundle.train_y), 1, torch.Generator().manual_seed(13022))
    x = torch.as_tensor(bundle.train_x[order[:256]], device=device).T
    y = torch.as_tensor(bundle.train_y[order[:256]], device=device)
    for domains in ((0,), (0, 2)):
        forwards = []
        for model in (attached, detached):
            logits = []
            hook = model.register_forward_hook(lambda module, inputs, out: logits.append(out))
            scalar, info = losses(model, x, y, domains, seed=2022, step=1)
            hook.remove()
            named = dict(model.named_parameters())
            names = tuple(named)
            params = tuple(named.values())
            assert len(info["augmented"]) == len(domains)
            clean_grads = torch.autograd.grad(info["real"].sum(), params, retain_graph=True,
                                              allow_unused=True)
            aug_grads = torch.autograd.grad(sum(term.sum() for term in info["augmented"]), params,
                                            allow_unused=True)
            forwards.append((logits, scalar, clean_grads, aug_grads))
        left, right = forwards
        assert equal(left[:3], right[:3])
        nonzero_attached, nonzero_upper = False, False
        for name, attached_grad, detached_grad in zip(names, left[3], right[3], strict=True):
            if name.startswith("embedding."):
                assert detached_grad is None or torch.count_nonzero(detached_grad) == 0
                nonzero_attached |= attached_grad is not None and bool(torch.count_nonzero(attached_grad))
            else:
                assert equal(attached_grad, detached_grad), name
                nonzero_upper |= detached_grad is not None and bool(torch.count_nonzero(detached_grad))
        assert nonzero_attached and nonzero_upper

        arm = B1 if domains == (0,) else B2
        cfg = train.config_for(arm)
        online = copy.deepcopy(detached)
        optimizer = train.make_optimizer(online, cfg)
        shadow = train.Shadow(online, cfg["rho"]["fixed_ema"])
        scalar_shadow = copy.deepcopy(shadow.model)
        _, traced = train.update(online, optimizer, {"fixed_ema": shadow}, x.T, y, arm, cfg, 2022, 1)
        assert [value["domain"] for value in traced] == list(domains)
        assert set(float(state["step"]) for state in optimizer.state.values()) == {1}
        update_ema(scalar_shadow, online, .995)
        assert equal(shadow.model.state_dict(), scalar_shadow.state_dict())


def rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def check_a_protocol(bundle, device):
    cfg = train.config_for(train.HG)
    assert cfg["rho"] == {"ema_equiv": .995 ** (49 / 1959), "ema_fast": .999}
    result = []
    for with_shadow in (False, True):
        train.setup(2026, train.HG, device)
        model = train.build_model(bundle, train.HG).to(device)
        optimizer = train.make_optimizer(model, cfg)
        shadow = {name: train.Shadow(model, rho) for name, rho in cfg["rho"].items()} if with_shadow else {}
        scalar_copies = {name: copy.deepcopy(model).requires_grad_(False) for name in shadow}
        for name, copy_model in scalar_copies.items():
            assert equal(shadow[name].model.state_dict(), copy_model.state_dict())
        order = train.epoch_order(2026, len(bundle.train_y), 2, None)
        expected = np.random.default_rng(np.random.SeedSequence([2026, 1, 1, 1, 2])).permutation(len(order))
        assert np.array_equal(order, expected)
        for start in (0, 32):
            rows = order[start:start + 32]
            x = torch.as_tensor(bundle.train_x[rows], device=device)
            y = torch.as_tensor(bundle.train_y[rows], device=device)
            train.update(model, optimizer, shadow, x, y, train.HG, cfg, 2026, start + 1)
            for name, copy_model in scalar_copies.items():
                update_ema(copy_model, model, cfg["rho"][name])
                assert equal(shadow[name].model.state_dict(), copy_model.state_dict()), name
        result.append((model.state_dict(), optimizer.state_dict(), rng_state(device), bytes_sha(order)))
    assert equal(*result), "Shadow updates changed the online trajectory"

    train.setup(2026, train.A1, device)
    m3 = train.build_model(bundle, train.A1).to(device)
    dropouts = [module for module in m3.modules() if isinstance(module, nn.Dropout)]
    assert len(dropouts) == 15 and all(dropout.p == .3 for dropout in dropouts)
    assert all(isinstance(network.domain_specific[-2], nn.ReLU)
               and isinstance(network.domain_specific[-1], nn.Dropout)
               for network in (*m3.expert, *m3.domain_expert, *m3.task_expert))
    assert all(isinstance(tower[2], nn.ReLU) and isinstance(tower[3], nn.Dropout)
               and isinstance(tower[4], nn.Linear) for tower in m3.tower)
    aligned = ("batch_size", "epochs", "lr", "weight_decay", "rho", "dropout", "expected_updates")
    a1 = train.config_for(train.A1)
    assert {key: a1[key] for key in aligned} == {key: cfg[key] for key in aligned}
    assert [row["epoch"] for row in train.best_by_readout(
        [dict(readout="online", epoch=1, macro_auc=.8),
         dict(readout="online", epoch=3, macro_auc=.9),
         dict(readout="online", epoch=2, macro_auc=.9)]).values()] == [2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    verify_local_sources()
    bundle = load_inputs()
    check_first_draws(bundle, device)
    check_detach(bundle, device)
    check_a_protocol(bundle, device)
    print(json.dumps(dict(frozen_inputs="pass", source_files="pass", first_draws="pass",
                          historical_cuda_hashes_verified=device.type == "cuda",
                          detach_gradient="pass", dual_shadow="pass", dropout="pass",
                          tie_selection="pass", device=str(device), test_access_count=0)))


if __name__ == "__main__":
    main()
