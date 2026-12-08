# Direction A Phase 1 · 显存预算独立复审

## 1. 裁定

**PASS。** 用户明确 8 GiB 仅计本次会话任务占用。本裁定更新执行规格第 7 节及发布复审第 6 节的 8 GiB 准入与运行期回收口径。 [执行规格](DESIGN_SPECIFICATION.md#7-实施并发与前置条件) · [发布复审](REVIEW_R1.md#6-运行准入) · [编码报告](CODER_BUDGET_REPORT.md)

## 2. 逐项核验

| 要求 | 核验结果 |
| --- | --- |
| 逐卡准入 | 仅累加该卡本会话 worker 的实测 PID 驻留、到各自峰值的剩余增量及候选进程需求。合计 8,192 MiB 可准入，8,193 MiB 暂缓。整卡当前显存和功率均低于 85%、整机当前及预估 RAM 均低于 90%、新增驻留能装入驱动物理空余，三组条件共同生效。 |
| 运行期回收 | 每卡本会话 PID 合计超过 8,192 MiB 时，仅回收该卡最新 worker，再重新采样。整机 RAM 达 90% 时执行原有回收。首轮探测、按原配置重试和停止控制沿用发布版。 |
| 原始运行及精确闭包 | 从 `5ba645fcf` 的 Git blob 重算两个变动文件的 SHA-256，复现已发布 M3oE 33 项与 HyperGate 37 项闭包。15 份原始 `attempt1` 清单及复审时已有的两份 `attempt2` 清单均以原始 `source_hash` 和 `trajectory_id` 通过校验。Stage 1A 逐条接受完整发布版或完整现版，拒绝混合文件摘要及篡改引用摘要。 |
| 补种门控 | Stage 1B 重验全部 15 条 Stage 1A 轨迹，再按 Fast 门控为命中臂追加 2025、2026。补种的来源须匹配完整现版。临时目录中，两类模型的混合版本 Stage 1A 完成回执通过验收，两臂触发补种并通过五种子验收。将一个补种回执替换为完整旧版后，验收在源码闭包处拒绝。 |
| 研究协议 | 与发布提交的程序差异限于调度、来源验收和对应检查。五臂算法、梯度路径、训练命令、冻结参照、Validation 选点、配对和门槛均经差异核对。复审使用冻结 Validation 标量及合成轨迹，读取到的运行清单均记录 `test_access_count = 0`。 |

版本环境中的 `check_dispatch.py`、`check_tables` 和 `git diff --check 5ba645fcf` 均通过。 [调度实现](../../experiments/direction_a_phase1_20261208/dispatch.py#L148) · [闭包验收](../../experiments/direction_a_phase1_20261208/build_tables.py#L64) · [阶段汇总](../../experiments/direction_a_phase1_20261208/build_tables.py#L432)

## 3. 偏差与修正

- **MINOR。** 新调度按本会话驻留从低到高检查两张卡。两卡同时可准入时，卡序可能改变任务投放顺序和分配位置，各项资源门槛继续逐卡执行。 [卡序](../../experiments/direction_a_phase1_20261208/dispatch.py#L321)
- 审查通过现有实现，复审仅新增本报告。

## 4. 剩余风险与运行准入

GPU 进程驻留及物理空余以运行期遥测为准。原调度进程继续执行其启动时加载的规则。现有 Stage 1A 可沿用原始回执完成验收。更新后的前台调度可用于后续 Stage 1A 重试，以及通过 Fast 门控的 Stage 1B。
