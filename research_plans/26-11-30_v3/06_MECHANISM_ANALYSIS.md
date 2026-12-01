# 06｜轻量训练诊断与原生 MDMT 分析

## 1. 定位与精简原则

本实验的核心目标是验证 **CCT 算法实现是否正确** 以及 **能否切实提升 Validation/Test 的 AUC 与 LogLoss**。诊断服务于性能验证和算法选型，不建立高成本机制发现系统。M02 保留有限的同状态梯度探针，因为仅看损失和 AUC 不能确认随机置换是否改变了历史项的更新方向。

已明确移除原过度防御规划中的以下高开销、低决策价值组件：
- **L2 同状态 Adam shadow counterfactual**（含全锚点模型/优化器深拷贝、6 来源格 × 多参数组 leave-one-out、5 替代等范数/原范数反事实、`torch.autograd.functional.jvp`、4096 行 Train/Val 面板前向）；
- **Selected-prestep 状态全周期暂存与训练后重放**（`SELECTED_PRESTEP_L2.json`）；
- **Train 6×2048 关系翻转探针**（`relationship_probe`）；
- **奇/偶半样本诊断矩**（`halves`）、**滞后预测缓存**（`lagged`）、**投影保真度面板**（`projection_fidelity`）及**完整特征谱分解**（`eigvalsh`）；
- **4 张 Parquet 机制表导出器**（`mechanism_tables.py`）；
- **防御性实验臂**：`H10–H13/H20`（252 位置分块路由与格内协方差分解）及 `P01–P05`（参数组梯度 mask）。

上述删除不包括本节规定的 M02 梯度探针。探针只对 M02 记录实际 C05 signed 历史项与系数置换后的 M02 项梯度，不执行 Adam shadow、参数组 leave-one-out 或验证面板前向。

## 2. 保留的轻量流式标量记录（零额外前向/反向开销）

每个训练 step 在正常前向/反向过程中顺手记录廉价标量，写入对应 epoch 的 `step_log`：

| 字段 | 含义与作用 |
|---|---|
| `total_loss`, `bce_loss`, `pair_loss`, `cct_loss` | 确认损失项数值有限、尺度合理、无发散 |
| `total_gradient_norm` | 监控梯度有限性与数值健康 |
| `effective_cells`, `history_events` | 记录每格有效事件计数 `old_clock -> new_clock`，核验读旧写新时序 |
| `cells[c].rms_a`, `cells[c].mean_a`, `cells[c].pair_hash` | 确认传输系数非零、格内零和成立、配对身份跨臂严格一致 |
| `projection_solve_seconds`, `replay_seconds`, `step_seconds` | 真实计算开销核算 |

训练结束后按 epoch 汇总到 `RESOURCE.csv` 与 `BUDGET_LEDGER.json`，不增加任何额外的网络前向、反向传播或模型深拷贝。

### 2.1 M02 有限同状态梯度探针

M02 的目标是确定随机置换系数 $a$ 后，历史 signed 项相对原始同状态 C05 signed 项如何改变梯度。对同一模型参数状态、自然batch、有效格、已采样的pair/margin及格权重，分别计算含相同 $\lambda$ 的 M02 置换系数项和 C05 原系数项的 loss 与完整可训练参数梯度。探针仅调用 `autograd.grad` 取得向量范数和余弦，不执行 optimizer step，不写模型/Adam/EMA/历史状态，不改变训练 RNG；shuffle 使用既有独立 keyed stream。$\lambda=0$ 时不运行此探针。

每条轨迹最多记录五个锚点：`global_step=2`，以及 epoch `1、10、25、50` 的最后一个训练 batch。日志对象 `history_gradient_probe` 含 `status, anchor_kind, actual_loss, reference_loss, actual_l2, reference_l2, actual_over_reference_l2, cosine, active_cells, pair_hashes`。其中 `actual` 是当前 run 实际执行的 $\lambda$ 加权历史项（`M02` 为系数置换项，`C05` 为未置换项并记 `ACTUAL_ONLY`），`reference` 是 `M02` 同状态下的未置换 `C05` signed 项，因此 `actual_over_reference_l2` 表示 `||grad(M02)|| / ||grad(C05)||`；状态包括 `ACTUAL_ONLY, COMPLETE, NO_ACTIVE_HISTORY, NO_GRADIENT_GRAPH, REFERENCE_NO_GRADIENT_GRAPH`。真实零范数记录为0；无梯度图时数值记null，reference梯度范数为零时比值与余弦均为null，任一梯度向量为零时余弦为null。按有效格记录pair identity hashes，探针不得重采样pair或重算不同状态的logits。

## 3. 原生四粒度 MDMT 历史组织分析（`C05` vs `H01–H03`）

直接比较四种原生历史组织方式的五 seed Validation selected AUC、同点 LogLoss、六格最差格差与训练耗时：

| 实验 | 历史分组 | 状态数 | 更新方式 |
|---|---|---:|---|
| `C05` | `CELL`（域×任务格独立） | 6 | 本格有效时以其 $M=256$ 配对矩更新一次 |
| `H01` | `GLOBAL`（全局共享） | 1 | 当前所有有效格原始事件矩等权平均，更新一次 |
| `H02` | `DOMAIN`（域内共享） | 3 | 同域有效任务原始事件矩等权平均，更新一次 |
| `H03` | `TASK`（任务内共享） | 2 | 同任务有效域原始事件矩等权平均，更新一次 |

决策规则简洁明确：
- 若 `CELL` 显著优于粗粒度且通过六格保护，则保留域任务条件化；
- 若 `GLOBAL/DOMAIN/TASK` 持平或更优，则直接采用更简单的历史粒度，不强行保留细粒度复杂度。

## 4. Gaussian × CCT × EMA 三因子交互分析

在 `G00/G01` 完成后，对每个 seed 直接用各自独立 selected 的 AUC 与 LogLoss 计算二阶/三阶交互（导出至 `FACTORIAL_SEED.csv` 和 `FACTORIAL_SUMMARY.csv`）：

$$
I_{G,H}^{(r)} = [\mathrm{AUC}(G+H, r) - \mathrm{AUC}(G, r)] - [\mathrm{AUC}(H, r) - \mathrm{AUC}(\text{Base}, r)]
$$

- **完整套件表**：`C00 / C01 / C05 / G00` × Online/EMA；
- **历史组件表**：`C02 / G01 / C05 / G00` × Online/EMA。

以组合后的净 selected AUC、同点 LogLoss 和六格保护决定最终方法是否叠加 Gaussian 与固定 EMA。
