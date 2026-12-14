# Scheme 1 最终执行决定

**Stage 1 已完成，筛选决定为 STOP。Stage 2 未启动，正式确认轨迹为 0。** 本次判定使用 KuaiRand 固定 Train 留出集和 MovieLens 官方 Validation，两个数据集的四个实验臂均完成 2022–2026 五个种子、每条 50 轮。Test 访问计数为 0。[执行协议](00_TOURNAMENT_PROTOCOL.md) · [机器判定回执](final_decision.json)

| 筛选条件 | 五种子配对均值或诊断记录 | 判定 |
| --- | --- | --- |
| 两个数据集相对匹配对照的 ΔMacro AUC 均 ≥ +0.0010 | KuaiRand +0.008387876，MovieLens +0.000100516 | MovieLens 未通过 |
| 至少一个数据集相对匹配对照的 ΔMacro AUC ≥ +0.0015 | KuaiRand +0.008387876 | 通过 |
| 每个有效单元相对匹配对照的 ΔAUC > −0.0010 | KuaiRand 最小 +0.004727194，MovieLens 最小 −0.000624694 | 通过 |
| 两个数据集相对最强同协议基线的 ΔMacro AUC 均 ≥ +0.0005 | KuaiRand 对 HyperGate WD 为 −0.003807220，MovieLens 对 M3 WD 为 −0.000454049 | 两者均未通过 |
| 方案实验臂无意外模块塌缩标记 | 共享流交互能量告警 169 条，条件流交互能量告警 288 条 | 未通过 |

Stage 2 的官方划分确认、去条件流消融及已发表基线资格比较均记为未执行。Stage 1 的 40 条轨迹含 20 条一次性基线，共计 2,000 个正式轮次。[筛选记录](stage_1_screening_summary.md) · [完整配对值](paired_comparison.csv) · [告警明细](diagnostic_alerts.csv) · [独立复核](REVIEW_STAGE1.md)
