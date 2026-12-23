"""CPU-only lease, process residency, finite-gradient and prefix verification checks."""
import math

import pytest
import torch

from experiments.mdmt_t1_selective_history import provenance as p, train


def test_no_lease_fails_before_cuda(monkeypatch):
    monkeypatch.delenv("MDMT_GPU_LEASE_ID", raising=False)
    monkeypatch.delenv("MDMT_STUDY_ID", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA touched before lease"))
    with pytest.raises(Exception, match="gpu_broker"):
        train.cuda_device()


def test_monitor_filters_process_and_gpu(monkeypatch):
    monkeypatch.setattr(p, "require_lease", lambda *args: {"gpu_uuid": "GPU-example"})
    monkeypatch.setattr(train.os, "getpid", lambda: 123)
    samples = iter([
        "123,GPU-example,1024\n456,GPU-example,4096\n123,GPU-other,100\n",
        "123,GPU-example,2048\n",
        "123,GPU-example,512\n",
    ])
    monkeypatch.setattr(train.subprocess, "check_output", lambda *args, **kwargs: next(samples))
    monitor = train.ProcessMemory()
    monitor.sample()
    monitor.sample()
    monitor.sample()
    record = monitor.record(sample=False)
    assert record["peak_process_gpu_mib"] == 2048
    assert record["process_gpu_mib"] == 512
    assert record["process_gpu_resident_samples"] == 3


def test_nonfinite_gradient_guard():
    parameter = torch.nn.Parameter(torch.tensor([1.]))
    optimizer = torch.optim.Adam([parameter])
    parameter.grad = torch.tensor([2.])
    train._gradient_guard(optimizer, (), {})
    parameter.grad = torch.tensor([math.nan])
    with pytest.raises(Exception, match="Nonfinite parameter"):
        train._gradient_guard(optimizer, (), {})
    parameter.grad = torch.tensor([math.inf])
    with pytest.raises(Exception, match="Nonfinite parameter"):
        train._gradient_guard(optimizer, (), {})


def test_replay_prefix_differs_even_if_final_metric_matches():
    def epoch(prefix="same", order="order"):
        return dict(epoch=4, train={"row_order_hash": order, "diagnostics": {
            "action_prefix_digest": prefix, "source_prefix_digest": "source",
            "total_slots": 20, "action_slots": 2}},
            evaluation_kernel="forward_clean_logits", evaluations={"ema_fast": {"macro_auc": .7, "model_hash": "hash"}})
    train._compare_replay_epoch(epoch(), epoch())
    with pytest.raises(Exception, match="action_prefix_digest"):
        train._compare_replay_epoch(epoch("different"), epoch())
    with pytest.raises(Exception, match="row order"):
        train._compare_replay_epoch(epoch(order="different"), epoch())
