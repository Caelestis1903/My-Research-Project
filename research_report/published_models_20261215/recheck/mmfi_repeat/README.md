# MMFI KuaiRand 同种子数值复现

**STRONG · 短程数值证据。** MMFI `tower_dropout` 的三批重放将同种子数值分叉定位到成对嵌入输出的反向。切换为严格确定性模式后，三批的同模式副本逐字节一致。 [重放原始日志](probe-01.jsonl)

## 两次中断尝试

两次尝试的 seed 均为 2022，GPU1 UUID、启动参数、候选配置、CUDA 训练代码摘要和 Train 指纹均一致。`run_7pl_ykdk` 先在 `tower_dropout` 第 8 轮后中断。`run_b8hfalir` 在诊断设计时仍在运行，完成 `tower_dropout`、`soft_pair` 及 `paper_recipe` 的前两轮后中断。两次均在 Test 授权前中断，记录只用于诊断。 [启动参数与环境](../resources/launches.jsonl) · [第一次轨迹](../raw/MMFI/kuairand/seed_2022_attempts/run_7pl_ykdk/candidates/tower_dropout/events.jsonl) · [第二次轨迹](../raw/MMFI/kuairand/seed_2022_attempts/run_b8hfalir/candidates/tower_dropout/events.jsonl)

共同的 8 轮中，Validation 指标完全相同的轮数为 0。Macro AUC 首轮为 0.6300388 和 0.6304402，第 3 轮为 0.6622664 和 0.6834768，差距最大，为 0.0212104。同轮 Macro LogLoss 为 0.4369615 和 0.4305619。第 3 轮两任务 Macro AUC 差分别为 0.02146 和 0.02097，六格差距从域 2 任务 1 的 0.00029 到域 0 任务 1 的 0.04625。同期 KuaiRand 重复记录中，MGOE 的 12 个共同 Validation 点和 MPT-Rec 的 51 个共同点各自逐项相同。 [MGOE 记录](../raw/MGOE/kuairand/seed_2022_attempts/) · [MPT-Rec 记录](../raw/MPT-Rec/kuairand/seed_2022_attempts/)

## 单步重放与算子对照

诊断沿用同一 GPU1、seed 和 `tower_dropout` 配置，保留完整 Train 人口与原 shuffle 规则，重放首三个满批的单步更新（每批 2048 行）。每批恢复同一模型、Adam 和 RNG 状态，两种模式各执行两次，下一批从普通模式首份更新继续。两种模式共用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，切换 `torch.use_deterministic_algorithms(False)` 与 `torch.use_deterministic_algorithms(True, warn_only=False)`。四份重放的输入、RNG 和所记录的前向结果逐字节相同，含 dropout 掩码、logits 和 BCE。 [诊断设计](../../../../experiments/published_models_20261215/recheck/MMFI/repeat/DESIGN.md) · [实现与执行命令](../../../../experiments/published_models_20261215/recheck/MMFI/repeat/CODER_IMPLEMENTATION_REPORT.md#reviewer-通过后的运行入口) · [运行前独立复核](../../../../experiments/published_models_20261215/recheck/MMFI/repeat/PREFLIGHT_REVIEW.md)

| 读出 | 普通模式 | 严格模式 |
| --- | --- | --- |
| 完整单步，同模式双副本 | 3/3 批从 `dL/dE` 开始分叉，最大绝对差 `1.82e-12`，均传播至 Adam 更新 | 3/3 批前向、反向和更新逐字节一致 |
| 局部 `index_select` 反向，固定首批真实余切，左右各 8 次 | 左右各 8 个不同输出，相对各自首试的最大绝对差均为 `9.09e-13` | 左右各 1 个输出，8 次逐字节一致 |

普通模式两份副本传入成对乘积的上游梯度一致，差异出现在 `dL/dE`，随后传到嵌入权重的梯度和 Adam 矩估计。局部反向固定成对嵌入、索引和真实余切，每次独立建图。重复索引最多向同一位置累加 32 项，观测符合浮点梯度按不同顺序累加的解释。PyTorch 2.9 将 CUDA `index_select` 的反向列为可切换到确定性实现的操作。跨模式比较首份局部输出时，左侧最大绝对差为 `1.14e-12`，右侧为 `5.68e-13`。这些差值对应两种实现之间的数值变化，同模式的重复一致性见表。 [重放原始日志](probe-01.jsonl) · [PyTorch 2.9 文档](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html)

诊断耗时 33.4768 秒，实际 Python PID 3573932 在 29/29 次 NVML 驻留采样中可见，峰值 1938 MiB。 [资源账本](probe-01.resources.jsonl)

**WEAK · 历史 AUC 差距的归因。** 两次启动记录的仓库提交分别为 `f5cb5bb8` 和 `c988d09a`，数据缓存分别未命中和命中，cuBLAS workspace 均无记录。完整训练中的累积效应及其对 Validation AUC 的贡献仍待配对全程验证。后续可在同一源码、缓存和 workspace 条件下预先固定两种模式，按完整轨迹检验模式内的逐轮 AUC、LogLoss 和选点能否复现。正式比较以原协议下获授权的完整运行及冻结状态为准。 [中断记录](../tables/interrupted_attempts.csv) · [正式复查协议](../../../../experiments/published_models_20261215/recheck/DESIGN.md#候选选择与正式组)
