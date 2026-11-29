# 08｜指标、统计与决策规则

## 1. 梯度诊断指标

| 层次 | 指标 | 目的 |
|---|---|---|
| 均值 | `||mean(g_I)-g_E|| / (||g_E||+eps)` | 检验条件均值一致性 |
| 幅度 | global residual RMS、relative RMS | H1 |
| 参数组 | 各组 residual RMS/variance、稀疏率、missing-grad ratio | H2 |
| 坐标 | per-coordinate variance 的分位数/直方图/组内摘要 | Adam 的逐坐标二阶矩输入 |
| 分布 | 偏度、峰度、分位数、tail probability、sign agreement | H3 |
| 时间 | lag-k autocorrelation、moment response correlation | H4 |
| Adam | m/v change、update RMS、cosine、relative L2 | 从 raw gradient 走向实际更新 |
| 函数 | 六格 logit/probability shift、局部 pair-order flip proxy | 局部作用，不替代 Validation |

## 2. 统计单位与区间

- 正式性能单位：同一数据集内配对 seed 2022–2026，n=5。
- 梯度 MC 单位：每个 seed/checkpoint 的随机视图重复，用于估计该条件分布；不是新的训练 seed。
- 参数维度、batch、epoch、view replica 不是独立性能样本。
- 报告配对差均值、样本 SD、双侧 95% 配对 t 区间、正向 seed 数；n=5 时明确区间不确定性，不将区间跨零写成“无效应证明”。
- MC 误差单独报告，不能和 seed 间方差混为一谈。

## 3. 正式选点与性能指标

每个 seed、arm、readout 独立以 Validation 六格 Macro AUC 最高点选 checkpoint；精确并列取最早。Macro LogLoss 取同一 checkpoint，同时报告六格 AUC/LL。分析顺序：
1. Selected Macro AUC 与同 checkpoint Macro LogLoss；
2. 达到 selected 前的训练表现；
3. E10/E50 等共同 epoch；
4. 最后才解释梯度统计。

Test 只有在 Validation 决策冻结并获得明确授权后才访问。

## 4. AUC 准入

| 比较类型 | 门槛 |
|---|---:|
| 新机制相对基础模型 | ΔMacro AUC ≥ +0.002 |
| 改进机制相对直接父方法 | ΔMacro AUC ≥ +0.001 |
| 六格保护 | 每格 ΔAUC ≥ −0.001 |

门槛应用时必须明确父对照。LogLoss 独立评价：AUC 过门但 LL 明显恶化时，标记为排序收益与校准/概率质量 trade-off，不得合并成“全面提升”。若 AUC 未过门但 LL 改善，保留为辅助现象，不晋级排序机制。

## 5. S1/S2 统计匹配停止条件

建议起始 K=64。若关键统计量 MC SE 达标，停止采样；建议全局 RMS 相对 MC SE ≤5%，主要参数组方差相对误差 ≤10%，梯度均值偏差置信区间包含零并位于预先冻结的数值容差内。若 K=256 仍不稳定，停止并报告估计不可精确，不以无限采样补救。

S2 的“复现”误差阈值应在读取 IID2 的 MC 分布后、正式比较前冻结；建议对 update RMS 相对误差、update cosine 与 relative L2 同时设容限，并用 bootstrap over view draws 估计不确定性。不要在看到结果后反复调阈值。

## 6. 研究决策

- H1 成立：只保留全局 RMS 控制，停止更复杂匹配。
- H1 不足、H2 成立：保留参数组/逐坐标方差机制，停止全协方差探索。
- 二阶统计不足、H3 成立：报告经验分布形状的增量解释；只有独立控制可行时才考虑 S3。
- 单步边际不足、H4 成立：只对可验证的连续序列做时间块控制。
- H5 成立：修复数学/实现差异，重新定义梯度对象，不进行噪声机制晋级。
- 所有控制都无法形成有用的更新或性能增量：关闭当前路线，不追加无决策价值的统计量。
