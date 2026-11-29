# EXPERIMENT_PLAN｜RV-GNSA 梯度噪声充分性实验路线

**状态：PLANNED_NOT_EXECUTED。** 本文对应 research-iteration-toolkit 的 experiment-plan 交付物；具体数学和排重见 00、01、03、04。

## 1. 冻结主张

- **Primary claim：** 给定固定模型状态、Train batch 与 Adam 状态，随机输入视图产生的梯度残差中，存在可通过分层匹配识别的最低充分统计结构，决定其对 Adam 实际更新的主要影响。
- **Supporting claim：** 若低复杂度、独立生成的零均值噪声控制能复现 IID2 的主要 shadow Adam 更新特征，则随机视图的部分优化作用可以由更低成本的噪声过程近似。
- **Alternative explanations：** 梯度期望关系在实际代码中不成立；额外 forward/RNG/模型状态变化造成差异；Adam state 恢复不完整；只匹配单步边际而遗漏时间依赖。
- **Minimum convincing evidence：** 实现审计通过；Monte Carlo 梯度均值与 EVEN 兼容；噪声匹配层次可重复；真实 Adam state 的 shadow update 在独立对照下接近 IID2；若进入训练，selected Validation AUC 达到对应准入门且六格保护通过。

## 2. 实验块

| Block | 优先级 | 内容 | 决策 |
|---|---|---|---|
| S0 source/state audit | MUST-RUN | EXP075 source、配置、模型、batch、随机符号、checkpoint 和 Adam state 身份 | 状态缺失则限制后续结论 |
| S1 fixed-state MC | MUST-RUN | 固定 θ/B，重复 IID2 view draws，估计梯度均值与噪声统计 | 均值偏差超容差先修实现 |
| S2 shadow Adam | MUST-RUN（真实 state 可用） | EVEN、IID2 与 global/group/coordinate 噪声的虚拟更新对照 | 识别最低充分层，足够即停止 |
| S3 minimal training | OPTIONAL | EVEN、IID2（复用历史优先）、最低充分噪声控制 | 仅在 S2 有明确可干预差异时启动 |
| S4 Affinity–Diversity | OPTIONAL | 历史增强结果离线因素分析 | 因素可预测且可干预时才设计算法 |
| full covariance / task covariance optimizer / EMA adaptation / pair memory | OMIT | 不进入本轮主线 | 已有研究或缺乏可识别性依据 |

## 3. 数据与固定协议

MovieLens-1M、KuaiRand-Pure；自然 Train/Validation 划分；M3oE fixed1；Sample objective；seeds 2022–2026；50 epochs；FP32；batch 40960；复用原 Adam 与固定 EMA 协议。S0–S2 只使用 Train 数据与历史训练快照，不访问 Validation 来估计噪声，也不访问 Test。S3 仅用 Validation 选点，Test 需另行授权。

## 4. 比较与指标

- S1：梯度均值相对误差、global residual RMS、参数组/逐坐标方差、边际分布统计、必要时的时间相关。
- S2：Adam m/v 响应、update RMS、cosine、relative L2、参数组更新距离、局部函数变化。
- S3：每个 seed/arm/readout 独立选 Validation 六格 Macro AUC 最早最高点；Macro LogLoss 取同一轮；报告六格。
- 新机制相对基础模型门槛 +0.002；直接父方法上的改进门槛 +0.001；六格保护线 −0.001。LogLoss 单独评价。

## 5. 执行顺序和停止条件

S0 → S1 → S2 →（条件触发）S3 →（独立条件触发）S4。S2 中按 global RMS → parameter-group variance → coordinate variance → low-rank/high-order → temporal 顺序逐层扩展；任何一层达到预先冻结的 update-match 容限即停止后续复杂度。真实 Adam state 缺失时只做梯度诊断，不重训 EXP075 补状态。S3 不通过性能门则关闭算法晋级，不继续扫参。

## 6. 输出物

每阶段生成 source/state manifest、gradient statistics、shadow update table、决策 JSON、成本记录和 Markdown 报告。最终报告明确区分经验梯度分布、Adam 更新、训练轨迹和最终 Validation 性能，不以某层证据替代下一层结论。
