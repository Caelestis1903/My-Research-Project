# 随机输入视图梯度噪声结构：研究与执行入口

**状态：PLANNED_NOT_EXECUTED。** 本目录只包含研究设计、数学审查与 Codex 执行规范；未修改模型代码、未启动训练、未访问 Test。

## 研究结论

EXP075 已经建立 AXIS-EVEN 与 AXIS-IID2 的同条件期望目标比较。AXIS-EVEN 没有稳定的 selected AUC 增益；AXIS-IID2 在 KuaiRand 有 +0.001269552 的弱正均值，但仅 2/5 seeds 为正且区间跨零。此前没有完成“从随机视图梯度残差到 Adam 实际更新”的分层匹配诊断。因此，本计划不重复设计新的输入增强，也不再次研究 EMA 收益，而是识别随机视图梯度噪声的最低充分统计结构。

**核心问题：** 在固定模型状态、固定 batch 和固定 Adam 状态下，随机输入视图诱导的梯度残差中，哪些统计结构对 Adam 的实际更新有可测影响？最低复杂度的独立噪声控制能否复现 IID2 的更新响应？

## 阅读顺序

1. [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)：冻结主张、实验块、准入与执行顺序
2. [CODEX_EXECUTION_SPEC.md](CODEX_EXECUTION_SPEC.md)：Codex 工程交付合同
3. [00_MASTER_PLAN.md](00_MASTER_PLAN.md)：研究方向精炼与完整方法论
2. [01_EXISTING_EXPERIMENT_DEDUPLICATION.md](01_EXISTING_EXPERIMENT_DEDUPLICATION.md)：既有实验排重
3. [02_LITERATURE_AND_EVIDENCE.md](02_LITERATURE_AND_EVIDENCE.md)：论文证据
4. [03_HYPOTHESES_AND_MATHEMATICS.md](03_HYPOTHESES_AND_MATHEMATICS.md)：竞争假设与公式
5. [04_IDENTIFIABILITY_ANALYSIS.md](04_IDENTIFIABILITY_ANALYSIS.md)：可识别性边界
6. [05_EXPERIMENT_MATRIX.md](05_EXPERIMENT_MATRIX.md)：阶段、实验臂与决策门
7. [06_CODEX_IMPLEMENTATION_SPEC.md](06_CODEX_IMPLEMENTATION_SPEC.md)：实现要求
8. [07_EXECUTION_RUNBOOK.md](07_EXECUTION_RUNBOOK.md)：执行流程
9. [08_METRICS_AND_DECISION_RULES.md](08_METRICS_AND_DECISION_RULES.md)：统计与晋级标准
10. [09_RISK_AND_ALTERNATIVES.md](09_RISK_AND_ALTERNATIVES.md)：风险和替代解释

## 冻结约束

- 仓库：`Caelestis1903/My-Research-Project`，只以 main 为正式上下文。
- 数据：MovieLens-1M、KuaiRand-Pure；模型 M3oE fixed1；自然划分、Sample objective。
- 正式性能实验：seeds 2022–2026、50 epochs、FP32、batch 40960；保持原 Adam 与 EMA 协议。
- Validation 六格 Macro AUC 独立选点，严格并列取最早；同一检查点报告 Macro LogLoss 和六格。
- 新机制相对基础模型 AUC 门槛 +0.002；若是已明确父方法上的改进，门槛 +0.001；六格保护线 −0.001。LogLoss 独立裁定。
- Test 保持封存，只有 Validation 决策冻结并获得明确授权后才允许访问。
- 不将域规模作为困难度代理；不转向选择性知识共享。
- 不修改模型架构、数据划分、监督目标或基础优化器；不进行自动后台循环。

## 研究阶段

S0 历史与实现审计 → S1 固定状态梯度诊断 → S2 虚拟 Adam 反事实 → 条件触发 S3 最小噪声控制训练。Affinity–Diversity 因素分析仅作为独立、条件触发的后续方向，不自动启动。

