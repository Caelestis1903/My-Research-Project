# Scheme 1 · Stage 1 筛选记录

**40 条正式轨迹均完成 50 轮，筛选结果为 STOP。** MovieLens 相对匹配对照的 Macro AUC 增量和两个数据集相对最强同协议基线的增量均低于门槛。方案实验臂也触发了交互能量占比告警。[执行回执](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/RUNNER_STAGE1_RESUMED.md) · [完整筛选数据](stage_1_screening_summary.json)

## 运行与耗时

2026 年 12 月 12 日 14:59:02 至 15:01:41（UTC+8），首次调度因主机 RAM 达到 90% 压力阈值暂停。已启动的 25 个进程全部回收，完整轨迹为 0。保留的两个首轮记录属于中断尝试。调度器增加主机内存余量检查，经 Stage 0 重新测量和复核后，从初始化重新启动已中断的 25 条轨迹，并启动其余 15 条。[首次调度回执](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/RUNNER_STAGE1.md) · [恢复前复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/REVIEW_STAGE0_RAM.md)

正式调度于 15:31:29 至 21:12:39（UTC+8）完成，队列墙钟用时 **5 小时 41 分 10 秒**。两个数据集上，每个实验臂各完成 5 条轨迹。主模型和匹配对照共 20 条，M3 WD 和 HyperGate WD 两项一次性基线共 20 条。40 份成功回执对应 2,000 个正式轮次，每轮各验证在线和 EMA 一次。逐轮训练计时跨并发进程合计 91.00 进程小时，验证计时合计 7.06 进程小时。全部正式记录的 Test 访问计数为 0。[成功调度记录](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/RUNNER_STAGE1_RESUMED.md) · [调度事件与逐轨迹日志索引](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12/research_report/mdmt_architecture_tournament/dispatch/stage1-7vybaalg)

## 选定轮次的在线结果

表中为 2022、2023、2024、2025、2026 五个种子的等权均值。每条轨迹分别选取在线 Validation Macro AUC 最大的最早轮次。

| 数据集 | 实验臂 | Macro AUC | Macro LogLoss | Traffic AUC |
| --- | --- | ---: | ---: | ---: |
| KuaiRand | 乘性交互主模型 | 0.712861 | 0.455142 | 0.749095 |
| KuaiRand | 加性交互匹配对照 | 0.704473 | 0.458369 | 0.743340 |
| KuaiRand | M3 WD | 0.715533 | 0.455039 | 0.746211 |
| KuaiRand | HyperGate WD | 0.716668 | 0.454636 | 0.743885 |
| MovieLens | 乘性交互主模型 | 0.753689 | 0.540001 | 0.753330 |
| MovieLens | 加性交互匹配对照 | 0.753589 | 0.544418 | 0.753225 |
| MovieLens | M3 WD | 0.754143 | 0.538382 | 0.753765 |
| MovieLens | HyperGate WD | 0.752202 | 0.539393 | 0.751979 |

基线按在线 Macro AUC 的五种子均值选定。KuaiRand 对应 HyperGate WD，MovieLens 对应 M3 WD。下表差值均为主模型减该行参照。[四臂完整端点](stage_1_screening_summary.json)

| 数据集 | 参照 | ΔMacro AUC | ΔMacro LogLoss | ΔTraffic AUC | ΔMacro AUC 门槛 |
| --- | --- | ---: | ---: | ---: | --- |
| KuaiRand | 匹配对照 | +0.008387876 | −0.003226982 | +0.005754907 | ≥ +0.0010，通过 |
| MovieLens | 匹配对照 | +0.000100516 | −0.004417129 | +0.000104879 | ≥ +0.0010，未通过 |
| KuaiRand | HyperGate WD | −0.003807220 | +0.000506333 | +0.005209287 | ≥ +0.0005，未通过 |
| MovieLens | M3 WD | −0.000454049 | +0.001619239 | −0.000435190 | ≥ +0.0005，未通过 |

相对匹配对照，KuaiRand 六个单元中最低的配对平均 ΔAUC 为 +0.004727194（d1t1），MovieLens 五个有效单元中最低值为 −0.000624694（d2t1），均通过严格大于 −0.0010 的门槛。KuaiRand 的 ΔMacro AUC 达到了至少一个数据集 ≥ +0.0015 的要求。[五种子配对明细](paired_comparison.csv)

## 模块诊断与记录索引

共享流（G）及条件流（C）逐轮记录交互分量在交互与线性分量总平方能量中的占比。低于 0.0001 或高于 0.95 时记录对应告警。导出表共 457 条，分布于 16 条轨迹的 429 个轨迹轮次，同一轮可触发两类告警。457 条均标为意外模块塌缩，未通过该项检查。[逐轮告警](diagnostic_alerts.csv)

| 数据集 | 实验臂 | G_CROSS_ENERGY | C_CROSS_ENERGY |
| --- | --- | ---: | ---: |
| KuaiRand | 主模型 | 126 | 59 |
| KuaiRand | 匹配对照 | 0 | 98 |
| MovieLens | 主模型 | 43 | 85 |
| MovieLens | 匹配对照 | 0 | 46 |
| 合计 | | 169 | 288 |

744 行配对表可按 `endpoint`（selected、e10、e50）、`view`（online、ema）及 `comparison`（匹配对照、最强同协议基线）筛选。各组合均含 Macro、逐域、逐任务、逐有效单元、按自然行数加权的 Traffic、分任务 pooled AUC 与 LogLoss，以及跨任务汇总。每行给出两臂的五种子原值、配对差、均值、样本标准差、95% t 区间、正差个数和留一均值。[配对全表](paired_comparison.csv) · [方案模型训练日志](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12/experiments/mdmt_architecture_tournament/scheme_1/runs) · [一次性基线训练日志](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12/experiments/mdmt_architecture_tournament/common/runs)
