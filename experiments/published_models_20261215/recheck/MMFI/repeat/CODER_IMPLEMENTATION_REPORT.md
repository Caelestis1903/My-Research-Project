# CODER IMPLEMENTATION REPORT · MMFI KuaiRand 单步复现诊断

## 实现

[probe.py](probe.py) 实现了 [89ff00e4d 设计](DESIGN.md) 中的 GPU1、seed 2022、`tower_dropout` 诊断。入口对照 EXP068 冻结身份校验现有 KuaiRand manifest 和三个 Train 数组，使用原 runner 构建一个 FP32 MDMT 成员。每个满批按原始 shuffle 顺序取一次，最多三个批。严格模式关闭和开启各重放两次，逐次校验批输入与起始状态，并从首个关闭严格模式的副本继续推进。

前向 hook 记录成对嵌入、各塔 dropout 输入、输出及保留位置、BatchNorm 缓冲。成对 bottom 的输入 tensor hook 捕获流向成对张量的完整梯度，包含直接读出路径。JSONL 记录 RNG、logits、两任务 BCE、平均 BCE、成对梯度、参数梯度及 Adam 更新的摘要，以及同模式和跨模式的逐阶段字节差异。局部探针冻结选定批的真实操作数，左右各模式独立执行八次 `index_select` 反向。严格模式算子异常保留原文、阶段和可识别算子，诊断继续完成关闭严格模式的对照及可执行的局部探针。

`run_7pl_ykdk` 在设计时已中断，`run_b8hfalir` 当时仍在运行。两次正式命令的 CUBLAS workspace 记录为 `unknown`。诊断进程的两个模式共用 `:4096:8`。

## Reviewer 通过后的运行入口

从仓库根目录在当前会话由 runner 前台执行。每次调用使用新的诊断 JSONL 路径。

```bash
env -u PYTORCH_NO_CUDA_MEMORY_CACHING \
  CUDA_VISIBLE_DEVICES=GPU-2a59fb49-6bef-5320-74ab-ffb24d056908 \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
  PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 \
  /home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env/bin/python -B -m \
  experiments.published_models_20261215.recheck.MMFI.repeat.probe \
  --train-cache-dir /tmp/exp088-recheck-20261217/cache/4424a20a2b8edc3301a32d915c59d538741dc40e798e7219d913cbc4077084d0 \
  --output /tmp/exp088-recheck-20261217/mmfi_repeat/probe-01.jsonl
```

- 等待 GPU1 的正式任务可用窗口。诊断使用现有 GPU UUID 锁，与正式启动互斥，已运行的 worker 继续执行。进程在持锁后使用已审查 launcher 的即时 sample。锁繁忙或 admission 未通过时以状态码 75 退出。
- 目标卡需有至少 3328 MiB 可用预留空间。正式 worker 的驻留与未兑现预留合计最多 4864 MiB，当前会话驻留低于 6963.2 MiB，主机 RAM 低于 90%，且正式 worker 驻留均满足 launcher 的已知值及预留规则。当前 launcher 同时检查物理容量。诊断在构建模型前设置 2304 MiB 原生 PyTorch 分配上限，完整进程预留另含 1024 MiB。
- `probe-01.resources.jsonl` 登记独立任务标签、admission、实际 Python PID 的 NVML 驻留及退出状态。CUDA 进程退出时释放共享锁。峰值驻留来自周期采样，PyTorch 峰值来自分配器计数。前台调用返回实际进程状态。

## 检查与待验证项

在指定环境隐藏 CUDA 完成语法编译、CLI 帮助、候选及源码收据解析、原始字节比较、全路径 tensor 梯度 hook、合成状态恢复和模拟 NVML 记账检查。真实 CUDA 单步、现场 admission 和 PID 驻留留给独立审查通过后的 runner。
