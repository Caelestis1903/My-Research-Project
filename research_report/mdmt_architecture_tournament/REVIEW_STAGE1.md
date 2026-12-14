# 方案 3 第一阶段独立事后复核

**复核结论 PASS。** 核验版本为 `d55137db59e55bc81332fad72d4bfe6558fa0d15`。第一阶段执行状态为 `COMPLETE`，门控判定为 `STOPPED`，第二阶段为 `NOT_LAUNCHED`。已到达的正式实验全部完成，方案内待运行的正式实验为 0。[筛选收据](stage_1_screening_summary.json) · [最终判定](final_decision.json)

## 逐项核验

| 共同规范 §5 事后检查 | 复核结果 |
|---|---|
| 记录完整性与训练预算 | 第一阶段新跑 20 条轨迹，复用 20 条基线轨迹，40 个物理轨迹 ID 各异。每条轨迹的 50 个 epoch 连续且可解析，共核对 2,000 份逐轮 JSON 和 2,160 个原始文件摘要。新跑 `_SUCCESS.json` 绑定验证 CSV、诊断 CSV 和全部 50 份逐轮 JSON。KR 每轮 1,862 次更新、尾批 161 行，ML 每轮 782 次更新、尾批 423 行。逐轮训练、反传和 EMA 更新计数匹配。 |
| 五种子配对与数据身份 | 两个数据集各含主臂、耦合对照及两个基线臂，每臂覆盖 2022–2026。KuaiRand 使用 `kr_holdout_20261212`，MovieLens 使用 `official`。同数据集、同种子的四臂逐轮行序哈希一致，拟合和验证行哈希、有效单元支持数及输入锁与 Stage 0 证据一致。20 个基线导入绑定均与锁定的方案 2 提交一致，每份绑定下的 54 个文件与方案 1 原始产物逐字节一致。 |
| 在线选轮、EMA 与有效单元 | 从未舍入的在线 Macro AUC 复算最早最大值，40 条轨迹均与收据一致。所选轮的 EMA 与在线视图来自同一轮，E10、E50 均齐全。逐轮验证 CSV 与 JSON 一致。KR 六格和 ML 五格的 AUC、LogLoss 完整，ML `d0t1` 保持空值。复算了单元支持数加权的 Traffic、有效单元等权的 Macro、分域和分任务均值，以及由各任务 pooled 指标得到的汇总。 |
| 训练诊断与告警 | 逐轮校准样本和标签分母、成对损失分母、采样覆盖率和有限梯度计数通过核对。每步额外计分行数最大为 KR 192、ML 160。主臂校准对 ranker 的梯度探针为零，耦合对照为正。由逐轮 JSON 复算 4 个五种子面板的 50 轮诊断及 144 项门控检查，结果全部通过。逐轨迹及五种子聚合告警均为 0。 |
| Test 封存与产物边界 | 正式轨迹、基线及汇总的 `test_access_count` 均为 0，输入锁限于 Train/Validation。第一阶段记录与日志均在允许范围内，核验目录中没有 Test 路径、Test 指标、模型权重或 checkpoint。 |
| 比较表与状态复现 | 从逐轮 JSON 重算 `paired_comparison.csv` 的 924 行，核对各臂自身选中轮及 E10/E50 的在线和 EMA 读出、配对均值、样本 SD、名义 95% 配对 t 区间、胜数和留一均值。五种子门槛与最终判定一致。 |

[共同规范 §5](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_plans/12-12/00_SHARED_HARNESS_AND_TOURNAMENT_SPEC.md#5-independent-reviewer-public-acceptance-gate) · [执行设计](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/scheme_3/DESIGN_SPECIFICATION.md) · [运行前纠正复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/scheme_3/REVIEW_FIXES.md) · [Stage 0 收据](stage_0_preflight.json) · [配对比较](paired_comparison.csv) · [告警表](diagnostic_alerts.csv)

## 五种子门控复算

下表为所选在线轮的五种子等权配对差，方向均为主臂减参照。同协议基线按各数据集的五种子平均选中在线 Macro AUC 选取。

| 数据集 | 对耦合对照 ΔMacro AUC，要求 ≥ +0.0010 | 对耦合对照最小单元 ΔAUC，要求 > −0.0010 | 最强同协议基线 | 对该基线 ΔMacro AUC，要求 ≥ +0.0005 |
|---|---:|---:|---|---:|
| KuaiRand | −0.006198070 | `d0t1` −0.008107136 | `BASE_HYPERGATE_WD` | −0.013492229 |
| MovieLens | +0.000023395 | `d0t0` −0.002542205 | `BASE_M3_WD` | −0.003431372 |

两个数据集均未达到表中的三项门槛，也未达到至少一个数据集对耦合对照的 Macro AUC 增量 ≥ +0.0015 的门槛。KuaiRand 拟合支持数最少的两个单元为 `d2t0`、`d2t1`，各 84,979 行，对最强同协议基线的选中在线 ΔAUC 分别为 −0.018033503、−0.017148546。诊断门控通过，AUC 门槛未达到，按预注册规则结束正式运行。[配对比较](paired_comparison.csv) · [最终判定](final_decision.json)

## 控制器连续性

调度收据记录同一调度目录下的一次排队、20 次唯一启动、20 次完成和一次 `COMPLETE` 关闭。20 个启动 PID 各异，每条轨迹均在 `attempt1` 完成。启动记录与执行日志逐一对应，期间没有失败、重试或重复调度。启动采样符合各卡显存与功耗低于 85%、主机 RAM 低于 90% 和单卡本会话 8,192 MiB 上限。[调度收据](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_report/mdmt_architecture_tournament/dispatch/stage1-pd6ji0mt/dispatch.json) · [调度事件](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_report/mdmt_architecture_tournament/dispatch/stage1-pd6ji0mt/events.jsonl)

Runner 工具流中断一次。交接记录显示，原前台 shell 和原调度进程在 14:08:05（UTC+8）仍运行。该时点的磁盘事件独立对上 12 条完成、8 条在训。调度于 14:27:20 关闭，交接记录显示原 shell 随后进入第一阶段汇总。磁盘收据覆盖整个调度窗口，工具流中断本身由交接记录提供。[调度事件](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_report/mdmt_architecture_tournament/dispatch/stage1-pd6ji0mt/events.jsonl)

## 偏差、修正与运行决定

CRITICAL、MAJOR、MINOR 执行偏差均为 0，无需修正收据或补跑。第一阶段执行和筛选已完成。第二阶段及其消融由 `ADVANCE` 条件约束，本次保持 `NOT_LAUNCHED`。Test 保持封存。[最终判定](final_decision.json)
