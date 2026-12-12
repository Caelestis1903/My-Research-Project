import torch

from common.ema import FastEMA


def test_ema_uses_updated_parameters_and_declared_buffers():
    online = torch.nn.Linear(2, 1)
    online.register_buffer("fixed", torch.tensor([1, 2]))
    online.register_buffer("average", torch.tensor([1.0, 2.0]))
    ema = FastEMA(online, rho=0.999, average_buffers=("average",))
    initial = online.weight.detach().clone()
    assert torch.equal(initial, ema.model.weight)
    assert not ema.model.training and not ema.model.weight.requires_grad
    with torch.no_grad():
        online.weight.add_(5)
        online.fixed.add_(5)
        online.average.add_(5)
    ema.update()
    assert torch.equal(ema.model.weight, initial.mul(0.999).add(online.weight, alpha=1 - 0.999))
    assert torch.equal(ema.model.fixed, online.fixed)
    torch.testing.assert_close(ema.model.average, torch.tensor([1.005, 2.005]))
    assert ema.updates == 1
