# 04｜假设、机制与可证伪预测

| 假设 | 预测 | 区分实验 | 否定条件 |
|---|---|---|---|
| H1：聚合后 Adam 遗失来源尺度信息 | cell-wise Adam 更新与 global Adam 更新在共享参数上有可重复差异；差异不只由全局范数解释 | 固定模型/Adam 状态，计算六格梯度与真实 shadow updates；逐参数组比较 cosine、norm、六格函数响应 | 来源梯度闭合成立但更新差异极小，或 CAA 不产生可测变化 |
| H2：域和任务两轴提供互补更新信息 | DTH-PU 的域项、任务项、交互项至少有一项带来超 CAA 的 selected AUC 增量 | λD/λT/λDT 全因子消融，逐项关闭 | DTH-PU 不优于 CAA，或最优 λ 退化为 cell-only/global |
| H3：层级共享比六格独立状态更稳 | 相同训练预算下 DTH-PU 比 CAA 在六格保护和 seed 波动方面更好 | DTH-PU vs CAA，逐格配对结果和状态 fallback 记录 | CAA 性能相同或更好，或层级项只提升少数格且破保护 |
| H4：参数 EMA 与来源优化器历史可互补 | 新算法 online 与 EMA 的差异可分开，算法增量不完全由 EMA 读出解释 | 每臂同时记录 online/fixed EMA；比较算法×EMA交互 | DTH-PU 只在 EMA 读出下有增量时，结论标为 EMA-dependent optimizer component |
| H5：域任务二因素结构优于任务单轴 | 域项或交互项在 task-only 之外带来稳定收益 | global/task-only/domain-only/full-factorial | task-only 等价或优于 full DTH-PU，则贡献收窄为 task-level update optimization |

参数 EMA 已知有效；H4 检验的是交互与独立增量，不重证 EMA 本身。所有诊断只负责解释计算路径，算法效力由完整训练 selected endpoint 决定。
