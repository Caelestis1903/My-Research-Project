# CODEX_EXECUTION_SPEC｜RV-GNSA 工程交付规范

**状态：PLANNED_NOT_EXECUTED。** 本文件是给 Codex 的实现与执行 handoff；本轮不执行代码或训练。

## 1. 必读材料

- `AGENTS.md`
- `mdmt_research_context/01_AI_EXPERIMENT_INDEX.md`
- `mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md`（仅相关 EXP063、069–083 章节）
- `mdmt_research_context/03_EXPERIMENT_RESULTS.md`（EXP075/083 数值）
- 本目录 00–09 文件
- `research_reports/task_axis_even_views_20261116/REPORT.md`
- `research_plans/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/CODEX_EXECUTION_PLAN.md`
- `research_plans/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/DESIGN_COMPLETENESS_ADDENDUM.md`
- `research_reports/three_directions_20261128/FINAL_REPORT.md` 及 A1/B1/C0/C1 分析

## 2. 代码路径

已核对：
- `m3oe/MDMTRec/models/multi_domain/model.py`
- `m3oe/MDMTRec/basic/layers.py`
- `m3oe/MDMTRec/trainers/ctr_trainer.py`

但 `ctr_trainer.py` 是通用旧 trainer，不能假定为 EXP075 canonical trainer。Codex 必须从 EXP075 source receipt、训练 manifest、EXP083 canonical v3 factory/runner report 中定位真实入口，并报告精确路径、函数、行号、blob SHA 和调用链；不得猜测命令或新增训练入口替代原入口。

## 3. 实现模块

建议建立独立、只读的诊断实现：
- SnapshotLoader
- FixedBatchGradientSampler
- NoiseStatistics（流式 Welford/分块）
- ShadowAdam（精确复刻真实 Adam state 与参数组配置）
- NoiseControls（global/group/coordinate；更复杂层条件触发）
- AuditReport

不改模型架构、目标、数据划分、基础 optimizer 或 EMA 时钟。对照噪声独立生成，不原样回放 `g_I-g_E`。

## 4. 状态与张量合同

输入至少包含 `theta, exp_avg, exp_avg_sq, step, lr, betas, eps, weight_decay` 及源 optimizer 的其他实际 flags。梯度对象至少包括 full aggregate、per-task contribution（若源码可独立分解）和参数组视图。每个参数唯一归组。输出包含 m/v next、bias correction、delta theta、更新统计和局部函数响应。

若历史 checkpoint 无真实 Adam m/v/step，则 S2 标记不可执行，不允许用零状态替代。

## 5. RNG 与复现

每个视图采样用私有 RNG，不消耗 dataloader/global RNG。记录 RNG algorithm/key/version、batch row-ID digest、model/optimizer/EMA state hashes、source/config/data hashes、seed、epoch、global step、环境版本和参数组 mapping hash。

## 6. 验收测试

1. EVEN/IID2 零扰动与 canonical clean identity。
2. Monte Carlo 梯度均值检查。
3. autograd/有限差分检查。
4. 私有 RNG 可复现且不影响 loader。
5. ShadowAdam 单步与 PyTorch 源 optimizer 一致。
6. shadow state 不污染真实模型/optimizer/EMA。
7. 噪声统计匹配误差检查。
8. checkpoint 恢复与 step 计数检查。
9. 小 batch smoke test（Train only）。
10. 独立 reviewer PASS 或 PASS WITH FIXES，blocking fixes 全部完成。

## 7. 运行约束

- 未获用户授权前不训练、不访问 Test、不创建后台 driver/agent。
- 任何正式训练沿用 seeds 2022–2026、50 epochs、batch 40960、FP32、M3oE fixed1、自然划分、Sample objective 和原 Adam/EMA。
- 运行命令未知时，先定位并报告仓库 canonical 命令，不臆造。
- Test 只有 Validation 决策冻结并获得授权后才可访问。

## 8. 交付

提交源代码（仅在授权后）、测试报告、source/state manifest、梯度统计、shadow update 结果、运行成本、阶段决策和最终报告。更新 01 index 时将本计划状态从 `PLANNED_NOT_EXECUTED` 改为真实状态，不改写历史实验结论。
