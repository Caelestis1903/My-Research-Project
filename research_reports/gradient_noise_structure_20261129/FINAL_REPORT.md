# RV-GNSA 执行报告｜2026-11-29

**`STOPPED_AT_S0_MISSING_EXP075_STATE`。** S0 完成了 EXP075 源码、数据和历史状态审计，独立复核给出 `PASS`。在核验的归档和原存储中，可恢复且身份可信的 EXP075 在线模型状态为 **0**，同一更新边界的真实 Adam 状态为 **0**。按预定条件止于 S0。状态缺失结论在核验范围内的证据等级为 **STRONG**。新增固定状态前向、梯度抽样、shadow Adam 更新、训练轨迹、模型评估及 GPU 训练时间均为 0。Test 保持封存，访问次数为 0。 [设计规范](DESIGN_SPECIFICATION.md) · [S0 独立复核](S0_REVIEW.md) · [阶段裁定](DECISION.json) · [执行手册](../../research_plans/26-11-29_gradient_noise_structure/07_EXECUTION_RUNBOOK.md)

## 可核验的来源与停点

| 核验项 | 证据 |
| --- | --- |
| EXP075 实际训练路径 | bootstrap 与正式源码各复核 79 个文件，30 条正式轨迹均绑定同一正式源码身份。最终调度器调用 `experiments/task_axis_even_views_20261116/runner.py` 的 `schedule`（350 行，438–441 行启动 `_worker`），worker（211–337 行）经 v3/GA31 factory 建立 M3oE fixed1，随后调用 `core.py::train_step`（119–151 行）及 NDP-A probe。该 runner 的 Git blob 为 `caa2b4401136df4d7bc184c7d7bff177b98dafee`。完整调用链及 blob、SHA-256 见清单。 [训练入口](../../experiments/task_axis_even_views_20261116/runner.py#L350) · [正式源码收据](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/RESOURCE_1_SUPERSESSION.json) · [源码与状态清单](S0_SOURCE_STATE_MANIFEST.json) |
| 数据与协议 | MovieLens-1M（`ml-1m.csv`）有 800,167 条 Train 记录，KuaiRand-Pure（`kuai_rand.csv`）有 2,006,132 条。两份原始 CSV 的 SHA-256 及 Train 特征、标签、行 ID 和有序行指纹均与收据吻合。两数据沿用 original 自然划分、M3oE fixed1、Sample objective、FP32、40,960 batch（保留自然尾批）和 50 轮。数组核验限于 Train。 [MovieLens 数据收据](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/movielens_data_manifest.json) · [KuaiRand 数据收据](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/kuairand_data_manifest.json) · [源码与状态清单](S0_SOURCE_STATE_MANIFEST.json) |
| 轨迹与归档 | 两数据均覆盖 seeds 2022、2023、2024、2025、2026。50 条归档轨迹包括 30 条正式 AXIS/ISOTROPIC 轨迹及 20 条复用 CLEAN/NDP-A 对照。审计复核了 11 个归档分片和 4,768 个归档成员，并交叉核验 30 条正式轨迹的 60 份 E10/E50 收据、1,500 次提交及各 51,750 次历史 Adam/EMA 更新。归档保存数值、日志及状态指纹。 [归档清单](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/RAW_RUNS_MANIFEST.json) · [EXP075 数据可用性](../task_axis_even_views_20261116/DATA_AVAILABILITY.md) |
| 状态留存与当前可恢复量 | 原 RAM 服务以每轮新状态替换前一轮完整续跑状态，E50 完成后仅留 Validation 选点的 online/EMA 模型、轮次和指标。30 组历史选点模型共 286,526,880 字节。E10 的 online/EMA 选中数均为 0，E50 两种读出各为 3。11 月 29 日核验时，两代原存储进程及其 Unix socket 均已不存在，退出原因未确认。本次核验恢复到的在线张量和 Adam 状态各为 0。 [历史存储验收](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/RESOURCE_1_PARENT_STORAGE_ACCEPTANCE.json) · [S0 独立复核](S0_REVIEW.md) |
| EXP083 来源与 Test | EXP083 冻结 A/B runner 在提交 `70455ed0ebc898ae80275d17f14e7be80f8cfd57` 的 144/184 行加载 Train/Validation 并调用同源 v3/GA31 factory。EXP083 的模型状态对应其自身轨迹与存储身份。本次检查中现存的 220 个共享内存条目均属于 EXP083。其 Validation 冻结记录 Test 封存且访问量为 0。 [A/B 源码快照](../../artifacts/three_directions_20261128/A_B_SOURCE_SNAPSHOT.json) · [EXP083 运行报告](../three_directions_20261128/A1_RUNNER_REPORT.md) · [Validation 冻结](../../artifacts/three_directions_20261128/VALIDATION_FREEZE.json) |

历史 coder 收据第 44 行及配套 JSON 的 `parent_handoff.run_command` 记录了最终调度器的获审启动命令，执行目录为当时的 EXP075 工作树。调度策略和 worker 启动账本确认了最终调度器身份与派发记录。最终进程的实际完整外层 argv 未恢复。清单中带 `-u` 的实录 argv 属于第一版 overlay。 [历史启动命令](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/CODER_PHYSICAL_CAPACITY_REPORT.md#L44) · [命令 JSON](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/CODER_PHYSICAL_CAPACITY_REPORT.json) · [调度策略账本](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/attempt1/CURRENT_UTILIZATION_EXECUTION_POLICY.jsonl)

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B -m orchestration.task_axis_even_views_current_utilization_20261116 run --devices 0,1 --review artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/IMPLEMENTATION_REVIEW_PHYSICAL_CAPACITY.json --worker-review artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/IMPLEMENTATION_REVIEW_RESOURCE.json
```

| 阶段 | 本次裁定 |
| --- | --- |
| DESIGN / S0 | 设计完成。历史来源和状态审计完成，独立复核 `PASS`。 |
| S1 固定状态梯度诊断 | 缺少可认证的 EXP075 在线模型张量，未执行。 |
| S2 shadow Adam | 缺少 S1 通过结果及同一更新边界的模型和真实 `exp_avg`、`exp_avg_sq`、逐参数 `step`，未执行。 |
| S3 正式训练 / S4 Affinity–Diversity | S3 缺少可独立生成的稳定噪声结构证据。S4 缺少独立且可操作的因素差异。两阶段均未触发。 |
| S5 | 按方案排除。 |

设计和 S0 复核交付了来源证明与运行资格裁定。诊断实现、实现评审和实验运行均未进入。按执行手册，历史续跑收据仅用于核验当时的状态沿用。本轮没有重训、模型文件写入或 checkpoint 恢复。 [阶段矩阵](../../research_plans/26-11-29_gradient_noise_structure/05_EXPERIMENT_MATRIX.md) · [执行手册](../../research_plans/26-11-29_gradient_noise_structure/07_EXECUTION_RUNBOOK.md) · [历史恢复收据](../../artifacts/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/PHYSICAL_CAPACITY_RECOVERY_RECEIPT.json)

## 机制判断与历史效应

在共同在线状态、Train batch、非视图随机状态和 detached probe 下，源损失使用权重 0.75 的 clean BCE 和权重 0.25 的任务视图 BCE。EVEN 对两个符号端点取平均，IID2 对每个视图独立等概率采样，故按源码反传语义，IID2 的条件期望梯度等于 EVEN。对相同的更新前 Adam 状态，若残差 $e=g_{\mathrm{IID2}}-g_{\mathrm{EVEN}}$ 均值为零，下一步二阶矩 $v$ 的逐坐标期望增加 $(1-\beta_2)\operatorname{Var}(e)$。Adam 的归一化是非线性的，联合更新和局部预测响应仍需实测。该关系来自源码和代数，RV-GNSA 的 H1–H5 均待实证检验。 [源损失与反传](../../experiments/task_axis_even_views_20261116/core.py#L67) · [识别方案](../../research_plans/26-11-29_gradient_noise_structure/04_IDENTIFIABILITY_ANALYSIS.md) · [S0 独立复核](S0_REVIEW.md)

下表为 EXP075 归档的 selected fixed-EMA Validation 结果。差值按种子配对，区间为 95% 配对区间，LogLoss 取各臂相应的 AUC 选点。 [EXP075 主报告](../task_axis_even_views_20261116/REPORT.md#主终点seed一致性与损失)

| 数据集 | 比较 | Δ六格 Macro AUC（95% CI） | AUC 正向种子 | ΔMacro LogLoss |
| --- | --- | --- | --- | --- |
| MovieLens-1M | AXIS-EVEN − CLEAN | −0.000237520 [−0.000476287, +0.000001248] | 0/5 | +0.001264852 |
| KuaiRand-Pure | AXIS-EVEN − CLEAN | −0.003540710 [−0.011933378, +0.004851958] | 1/5 | −0.000386070 |

**MEDIUM｜阶段、读出与局部退化。** EXP075 的 MovieLens EVEN−CLEAN fixed-EMA AUC 在 E10 为 +0.000229898（2/5 正向），到 E50 转为 −0.000262661。EXP083 的 A1 配对损失、B1 的 KuaiRand A21 比较也出现早晚端点反转，C1 的记忆臂在 E50 的收益到各自选点时缩小。MovieLens selected EMA 的下降集中在 task0（−0.000570378，5/5 为负）。KuaiRand selected EMA 的两个任务 AUC 均值均下降，Macro LogLoss 则改善。证据范围为历史 Validation 和 M3oE fixed1，两研究干预各异。 [EXP075 分阶段与逐域逐任务结果](../task_axis_even_views_20261116/REPORT.md) · [EXP083 Validation 报告](../three_directions_20261128/FINAL_REPORT.md)

**WEAK｜域规模归因与 IID2 排序收益。** MovieLens 最小域 d0 的 CLEAN 域 AUC 最高（0.767958341），EVEN 后降幅最大。KuaiRand 两个较小域 d0、d2 的 AUC 差分别为 −0.014842276、+0.004471575，最大域 d1 近零（−0.000251429）。同协议 CLEAN 的 AUC 与 LogLoss 有助于描述基线难度。域规模、域身份、任务及训练阶段在现有结果中共同变化，证据未呈现跨数据集一致的小域增益与大域损失。KuaiRand AXIS-IID2−CLEAN 的 selected fixed-EMA Macro AUC 均值为 +0.001269552（2/5 正向，95% CI [−0.005028929, +0.007568033]），两数据集的 EVEN−IID2 区间均跨零。局部随机残差经 Adam 放大或衰减、长期轨迹分化、EMA 与各臂独立选点、种子波动仍是竞争解释。 [EXP075 机制、域与任务比较](../task_axis_even_views_20261116/REPORT.md) · [EXP075 逐域逐任务数表](../task_axis_even_views_20261116/DOMAIN_TASK_PAIRED.csv) · [EXP083 适用范围](../three_directions_20261128/FINAL_REPORT.md#适用范围与可判别的机制)

按冻结设计，最有区分力的检验需要每个数据集和种子的可认证早期、晚期 EXP075 在线状态，并预先固定共同 Train batch 规则与均值容差。S1 用 IID2 重复采样检验与 EVEN 的条件均值一致性。精度达标且出现超容差偏差时，优先核对支持范围、权重归约、detach 和非视图状态。S1 通过且同一边界的真实 Adam 状态可用时，S2 依次用独立生成的全局、参数组、逐坐标噪声匹配 IID2 单步更新。精确的失配否证该层的充分性，首个达标层界定该状态下所需的最低匹配层次。 [设计规范](DESIGN_SPECIFICATION.md) · [统计与裁定规则](../../research_plans/26-11-29_gradient_noise_structure/08_METRICS_AND_DECISION_RULES.md)
