"""Check worker contracts on the frozen inputs and a six-row synthetic batch."""
import argparse
import copy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import config, source
from .readouts import Shadow, ValidationReadouts, average_parameters, forward_with_logits, validation_metrics
from .worker import e1_batches, rng_hash

baseline = source.baseline
CPU = torch.device("cpu")


def check_configuration():
    for arm, (model, wd, eval_batch, sensitivity) in config.ARMS.items():
        args = SimpleNamespace(arm=arm, model=model, weight_decay=wd, eval_batch_size=eval_batch,
                               epochs=50, batch_size=1024, lr=.001, dropout=.3, rho_fast=.999,
                               rho_slow=.999875, alpha=.5, data_root=config.INPUT_ROOT)
        resolved = config.configuration(args)
        assert resolved["sensitivity"] == sensitivity and resolved["steps_per_epoch"] == 1960
        args.eval_batch_size += 1
        try:
            config.configuration(args)
        except ValueError:
            pass
        else:
            raise AssertionError("CLI accepted a changed frozen Validation batch")


def check_initial_identity(bundle):
    for arm, base in ((config.M3_ARM, baseline.A1), (config.HG_WD0, baseline.HG)):
        for seed in config.SEEDS:
            baseline.setup(seed, base, CPU)
            model = baseline.build_model(bundle, base).to(CPU)
            reference = source.historical_run(arm, seed)
            assert baseline.state_digest(model.state_dict()) == reference.manifest["init_hash"]
            order = baseline.epoch_order(seed, len(bundle.train_y), 1, None)
            assert baseline.bytes_sha(bundle.train_row_ids[order]) == reference.epochs[1]["online"]["row_order_hash"]
            assert len(order) == (config.UPDATES-1)*config.BATCH_SIZE+config.TAIL_BATCH
            batches, receipts = e1_batches(bundle, order, CPU)
            for i, ((x, y), receipt) in enumerate(zip(batches, receipts, strict=True)):
                assert x.dtype == y.dtype == torch.float32
                assert x.shape == (1024, 34) and y.shape == (1024, 2)
                ids = bundle.train_row_ids[order[i*1024:(i+1)*1024]]
                assert receipt["row_digest"] == baseline.bytes_sha(ids)


def check_shadows():
    model = nn.Linear(2, 1)
    model.register_buffer("integer_buffer", torch.tensor(1))
    fast, slow = Shadow(model, config.RHO_FAST), Shadow(model, config.RHO_SLOW)
    scratch = nn.Linear(2, 1)
    scratch.register_buffer("integer_buffer", torch.tensor(0))
    fast_params = [parameter.clone() for parameter in fast.model.parameters()]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(.5)
        model.integer_buffer.add_(3)
    fast.update()
    with torch.no_grad():
        for prior, online, result in zip(fast_params, model.parameters(), fast.model.parameters(), strict=True):
            prior.mul_(config.RHO_FAST).add_(online, alpha=1-config.RHO_FAST)
            assert torch.equal(prior, result)
    assert fast.updates == 1 and fast.model.integer_buffer.item() == 4
    average_parameters(scratch, fast.model, slow.model, model)
    assert scratch.integer_buffer.item() == 4 and slow.model.integer_buffer.item() == 1
    for p, f, s in zip(scratch.parameters(), fast.model.parameters(), slow.model.parameters(), strict=True):
        assert torch.equal(p, .5*f+.5*s)


def check_native_readouts(bundle):
    x = np.zeros((6, len(bundle.features.columns)), dtype=np.float32)
    x[:, -1] = np.arange(6) % 3
    y = np.array([[0, 1]] * 3 + [[1, 0]] * 3, dtype=np.float32)
    synthetic = SimpleNamespace(val_x=x, val_y=y)
    for base in (baseline.A1, baseline.HG):
        paired = []
        hypergate = base == baseline.HG
        for with_readouts in (False, True):
            baseline.setup(2022, base, CPU)
            model = baseline.build_model(bundle, base)
            spec = baseline.config_for(base)
            spec["weight_decay"] = 0. if hypergate else 1e-5
            spec["regularizer"] = "none"
            optimizer = baseline.make_optimizer(model, spec)
            initial_rng = rng_hash(CPU)
            shadows = {"fast": Shadow(model, config.RHO_FAST), "slow": Shadow(model, config.RHO_SLOW)}
            evaluator = ValidationReadouts(model, shadows, dict(eval_batch_size=3, alpha=.5, sensitivity=True),
                                           CPU, hypergate)
            assert initial_rng == rng_hash(CPU)
            xt, yt = torch.from_numpy(x), torch.from_numpy(y)
            for step in (1, 2):
                if hypergate:
                    baseline.update(model, optimizer, shadows, xt, yt, base, spec, 2022, step)
                else:
                    source.exp086.update(model, optimizer, shadows["fast"], xt, yt, spec,
                                         None, None, 2022, step)
                    shadows["slow"].update()
                if with_readouts and step == 1:
                    before = rng_hash(CPU)
                    model_digest = baseline.state_digest(model.state_dict())
                    readings, _ = evaluator.evaluate(synthetic)
                    assert model.training and before == rng_hash(CPU)
                    assert model_digest == baseline.state_digest(model.state_dict())
                    for name in ("online", "ema_fast"):
                        expected = baseline.evaluate(evaluator.models[name], synthetic, base,
                                                     dict(eval_batch_size=3), CPU)
                        assert all(readings[name][metric] == value for metric, value in expected.items())
                    manual = {"ms_logit": [], "ms_logit_07": []}
                    fast = copy.deepcopy(shadows["fast"].model).eval()
                    slow = copy.deepcopy(shadows["slow"].model).eval()
                    with torch.inference_mode():
                        for rows in (xt[:3], xt[3:]):
                            f = forward_with_logits(fast, rows, hypergate)[1]
                            s = forward_with_logits(slow, rows, hypergate)[1]
                            manual["ms_logit"].append((.5*f+.5*s).sigmoid().numpy())
                            manual["ms_logit_07"].append((.7*f+.3*s).sigmoid().numpy())
                    for name, values in manual.items():
                        expected = validation_metrics(synthetic, np.concatenate(values))
                        assert all(readings[name][metric] == value for metric, value in expected.items())
            paired.append(baseline.state_digest((model.state_dict(), optimizer.state_dict(),
                                                 [(shadow.model.state_dict(), shadow.model.training)
                                                  for shadow in shadows.values()],
                                                 rng_hash(CPU))))
        assert paired[0] == paired[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle, _ = source.preflight(config.INPUT_ROOT)
    check_configuration()
    check_initial_identity(bundle)
    check_shadows()
    check_native_readouts(bundle)
    print("Passed frozen source, input and curve bindings, five-seed initialization and first order, "
          "shadow updates, source probabilities, logit blends, and no-feedback checks.")


if __name__ == "__main__":
    main()
