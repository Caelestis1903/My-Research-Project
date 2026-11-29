# 05｜实验矩阵、执行顺序与准入门

| 阶段 | 类型 | 内容 | 进入条件 | 输出/决策 |
|---|---|---|---|---|
| S0 | MUST-RUN | main 上下文、EXP075 source、checkpoint、Adam state、随机状态和实现身份审计 | 立即 | 若源身份或状态不完整，明确可用诊断范围 |
| S1 | MUST-RUN | 固定 θ/B 的 IID2 多视图梯度重复采样；验证期望关系 | S0 通过 | 若均值偏差超 MC 容差，先修正实现/公式 |
| S2 | MUST-RUN（有完整 Adam state 才执行） | EVEN、IID2 与低复杂度噪声的 shadow Adam 更新 | S1 通过 | 找到最低充分匹配层次；若 L1 已足够，停止 |
| S3 | OPTIONAL / 条件触发 | EVEN+NOISE-SIMPLE 或 EVEN+NOISE-STRUCTURED 正式训练 | S2 显示更新差异有稳定且可干预结构，且噪声臂独立生成 | 仅验证能否在训练轨迹和 selected 性能上复现 |
| S4 | OPTIONAL | Affinity–Diversity 离线因素分析 | S3 或现有增强结果提供独立、可操作因素差异 | 若因素不能预测收益，关闭，不设计自适应增强 |
| S5 | OMIT | 全协方差估计、任务协方差算法、EMA 自适应、配对监督、Test 搜索 | 不适用 | 本轮明确排除 |

## S0：历史和实现审计

必须读取 main 的 EXP075 报告、CODEX_EXECUTION_PLAN、DESIGN_COMPLETENESS_ADDENDUM、EXP075 原始 manifest/配置/source receipt，以及 02/03 对应章节。核验 EXP075 的模型、batch、seed、随机符号键、每任务 loss、参数作用域、优化器和 EMA 更新顺序。优先检查 E10、E50、selected；重复/相近状态可删减，但必须保留训练早期与后期至少两个可比较阶段。

检查可用文件是否真实包含 optimizer.state 的 exp_avg、exp_avg_sq、step。缺失则不能构造“真实状态”的 Adam 虚拟更新。

## S1：固定状态梯度诊断

- 固定训练状态、batch row IDs、数据顺序、模型模式和非视图随机状态。
- 先计算 canonical EVEN 梯度。
- IID2 每次使用全新独立符号；K 从 64 pilot 起，按 MC 精度增加至最多 256，除非报告了明确理由。
- 按参数组、任务贡献、全局及必要的逐坐标估计统计量。
- 不用验证/测试样本估计噪声；仅使用 Train batch。
- 任务交叉协方差仅在符号独立性审计失败或经验估计显示非零时才追加。

输出：每 seed/checkpoint 的梯度均值差、残差 RMS、参数组方差、逐坐标方差摘要、分布诊断、MC CI/SE、计算成本和源 hash。

## S2：Shadow Adam 反事实

在相同 θ、m、v、step、lr、Adam 超参下，依次比较：
1. EVEN 原始梯度；
2. IID2 原始随机梯度样本；
3. 独立全局 RMS 高斯残差；
4. 参数组尺度匹配高斯残差；
5. 逐坐标方差匹配残差（若 L2 不足）；
6. 低秩/块结构、经验残差和时间块残差（逐级触发）。

每个候选使用独立 RNG，不将原始 IID2 残差直接复制进噪声臂。每次 shadow step 复制同一 optimizer state，更新后丢弃 shadow state，不写回真实 checkpoint。

比较更新 RMS、余弦、相对 L2 距离、参数组更新距离、m/v 变化、局部预测 logit/probability 变化和六格排序代理。局部代理只用于诊断，不替代正式 Validation。

## S3：条件触发的最小训练矩阵

仅当 S2 找到明确结构时启动。优先 3 臂：
- EVEN：确定性均值视图基准；
- IID2：已有随机视图机制（只有确实需要新的持续轨迹时才补跑）；
- EVEN+NOISE-SIMPLE：独立合成、匹配最低充分统计的噪声控制。

若 H1 失败而 H2 通过，才将 SIMPLE 换成 STRUCTURED。不要把 SIMPLE 与 STRUCTURED 全部预先训练。每数据集五 seeds 2022–2026，50 epochs，配置与现有协议一致；已有有效轨迹优先复用。任何新训练只在 Validation 端评价，Test 继续封存。

**新机制准入：** 相对 CLEAN 或相应基础模型 ΔMacro AUC ≥ +0.002，六格均 ≥ −0.001。若只是在 IID2 直接父方法上做低成本实现改进，则相对 IID2 的门槛 +0.001。LogLoss 独立报告；不得用 LL 改善替代 AUC 主门。

## S4：Affinity–Diversity（独立后续）

优先对 CLEAN、Gaussian D0、AXIS-EVEN、AXIS-IID2 等合法历史结果做离线分析。需要定义适用于 CTR 的模型相关 Affinity（预测/排序监督保持）和 Diversity（新增有效训练信息，不等同噪声方差或视图数量）。若因素无法预测增强收益，停止；只有存在可干预设计空间才考虑 model-conditioned augmentation allocation。该方向不属于 S0–S3 必须执行部分。
