# Scheme 2 Stage 1 运行验收

**验收判定 PASS。** Stage 1 执行状态为 `COMPLETE`，筛选判定为 `STOPPED`。Stage 2 未获准启动，本次运行目录和调度记录均无 Stage 2 条目。 [决策记录](final_decision.json)

## 核验结果

- **矩阵与轮次。** 20 条 Scheme 2 正式轨迹和 20 条共享基线轨迹均有完成回执，覆盖 KuaiRand Train 内部留出集和 MovieLens 官方 Validation。每个数据集的每个实验臂均覆盖 2022–2026。40 条轨迹的 2,000 条 epoch 记录完整可解析，每条恰为 E1–E50。前一批暂停的尝试未进入完成清单。 [筛选明细](stage_1_screening_summary.json) · [原始运行记录](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12_v2/experiments/mdmt_architecture_tournament/scheme_2/runs) · [调度记录](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12_v2/research_report/mdmt_architecture_tournament/dispatch)
- **选点、配对与来源。** 按未舍入的在线 Macro AUC 最大值复算选点，并列时取最早 epoch。选中轮次及 E10、E50 的在线与 EMA 读数均与回执一致。KuaiRand 六格和 MovieLens 五个有效格的 AUC、LogLoss 齐全，MovieLens `01` 为 null。数据、拟合及评估行 ID、每轮行序、源代码、配置和产物哈希均通过校验。按注册 seed 配对的行序一致，20 条共享基线副本与锁定的生产者记录逐文件一致。 [设计规范](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/experiments/mdmt_architecture_tournament/scheme_2/DESIGN_SPECIFICATION.md) · [筛选明细](stage_1_screening_summary.json)
- **Test 与告警。** 完成清单及汇总中的 `test_access_count` 均为 0，训练与验证输入白名单及交付指标均无 Test 条目。告警 CSV 保留 480 条原始告警和 2 条五 seed 聚合告警。两个数据集主臂的平均在线路由熵均在 E1–E3 连续高于 0.999，于 E3 触发门槛，各项塌缩检查的适用轮次均有数值。 [告警清单](diagnostic_alerts.csv)

## 路由复算

以下均为选中轮次在线 AUC 的五 seed 等权配对均值差，方向为主臂减参照。

| 数据集 | 对宽单模型 Macro | 对宽单模型最小有效格 | 最强同协议基线 | 对最强基线 Macro |
| --- | ---: | ---: | --- | ---: |
| KuaiRand | −0.014496 | −0.037549 | `BASE_HYPERGATE_WD` | −0.010376 |
| MovieLens | −0.000306 | −0.002019 | `BASE_M3_WD` | +0.000309 |

两个数据集均未达到对宽单模型的 Macro 门槛 `≥ +0.0010`、逐格门槛 `> −0.0010` 和对最强同协议基线的 Macro 门槛 `≥ +0.0005`。至少一个数据集对宽单模型达到 `+0.0015` 的条件及无塌缩条件也未满足。用 CSV 和 JSON 独立复算得到 `STOPPED`。从原始记录回放生成的决策 JSON、配对 CSV 和告警 CSV 与保存版本逐字节一致。 [配对表](paired_comparison.csv) · [决策记录](final_decision.json)

验收未发现交付缺陷，无需修正。
