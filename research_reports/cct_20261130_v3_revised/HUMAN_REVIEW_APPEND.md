
## EXP084 · CCT 在两自然数据集上的 Validation

**研究判断。** 本轮停止推进 CCT 家族，保留 C02（匹配 PAIR、fixed EMA）作为两数据集共同参照。相对 C02，原始 CCT 的五 seed selected AUC 在 MovieLens 为 +.000045 [−.000192, +.000281]，在 KuaiRand 为 −.001351 [−.005024, +.002322]，两数据均 2/5 提高。KuaiRand 的 d0t1 为 −.011877，低于 −.001 保护线。MovieLens 相对 M3oE Online 有 5/5 seed 提高（均值 +.002893），相对 Gaussian EMA 有 5/5 seed 降低 LL（均值 −.002039）。两项分别回答相对发表参照的总排序效果和相对 Gaussian 的概率损失。KuaiRand 相对 HyperGate AUC −.003536。 [正式报告](../research_reports/cct_20261130_v3_revised/FINAL_REPORT.md)

**可保留的机制证据。** 格内 shuffle 改变同状态历史梯度方向，selected 排序差仍有不确定性。γ=1 的非负配对权重在两数据各 5/5 下降，竞争选择均关闭该项。KuaiRand 的自然质量对照中，加入历史后 AUC +.003598（4/5）、LL −.001668（5/5），最差格 −.002367，且 AUC 低于 C02。相对 Clean EMA，原始 CCT 与普通 PAIR 都出现小域 AUC 正、大域和流量 AUC 负的权衡。对严格匹配 PAIR 后，CCT 在小域 d0 的宏 AUC 转负。域大小、标签支持和基线 AUC 需分别记录。 [配对统计](../research_reports/cct_20261130_v3_revised/PAIRED_SUMMARY.csv) · [同状态梯度探针](../research_reports/cct_20261130_v3_revised/HISTORY_GRADIENT_PROBE.csv)

**研究处置。** KuaiRand 的 Gaussian × 历史在 EMA 上触发增强 margin 试验，条件对照依然未通过逐格保护。修订、匹配 M 和跨骨干扩展均未触发。Validation 已冻结，Test 待授权且访问数为 0。 [冻结决策](../artifacts/cct_20261130_v3_revised/FINAL_CANDIDATE.json) · [条件门](../artifacts/cct_20261130_v3_revised/CONDITIONAL_GATES.json) · [冻结清单](../artifacts/cct_20261130_v3_revised/VALIDATION_FREEZE.json)
