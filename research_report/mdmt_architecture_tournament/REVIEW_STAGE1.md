# Scheme 1 · Stage 1 独立执行复核

**复核结论 PASS。** 在工作树 a2110bbba 对冻结产物执行只读回放，核验 40 条轨迹、2,000 个正式轮次。回放结果为执行 **COMPLETE**、筛选 **STOP**。两份 JSON 回执与重算结果一致，配对表、告警表及实验分支最终比较表与内存重建的 CSV 逐字节一致。[筛选回执](stage_1_screening_summary.json) · [最终判定](final_decision.json) · [最终比较表](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/tournament/final_comparison.csv)

## 逐项核验

| 项目 | 复核结果 |
| --- | --- |
| 登记范围与调度 | 两个数据集各四臂，每臂均覆盖种子 2022–2026，各 50 轮。40 个唯一轨迹 ID 与调度完成事件一一对应，含 20 条一次性基线。首次暂停的 25 个进程均已回收且无成功回执，正式收录 25 个 attempt2 和 15 个 attempt1。恢复调度的 40 次启动均满足对应 GPU 当时显存和功耗各低于 85%、主机 RAM 低于 90%。[调度事件](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/dispatch/stage1-7vybaalg/events.jsonl) |
| 轨迹身份与轮次 | 数据、行集、有效单元支持数、运行源码及配置指纹通过回放。2,000 个轮次的 PCG64 行序哈希与重算值一致。同数据集同种子的四臂逐轮行序一致，方案主臂和匹配对照的初始化哈希一致。KuaiRand 留出协议每轮 1,862 步，MovieLens 官方协议每轮 782 步，末批分别为 161 和 423 行。[设计规格](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md) |
| 选轮、掩码与配对 | 从原始逐轮记录独立复算全精度在线 Macro AUC 的最早最高轮，EMA 取同一轮。KuaiRand 计入六个单元，MovieLens 排除 d0t1 后计入五个，Traffic 指标按有效单元的自然行数加权。744 行覆盖所选轮、E10、E50 的在线和 EMA 端点，五个配对差各占 1/5。正差个数、区间和留一均值仅作描述。[配对表](paired_comparison.csv) |
| 告警 | 从逐轮诊断累加量复算出 457 条意外模块塌缩告警，涉及 16 条轨迹的 429 个轨迹轮次。共享流交互能量占比告警 169 条，条件流 288 条。告警均来自方案主臂或匹配对照，触发阈值为占比低于 0.0001 或高于 0.95。[告警表](diagnostic_alerts.csv) |
| Test | 40 份运行清单与 40 份成功回执的 Test 访问计数均为 0。核查了训练加载器的固定路径白名单，本次只读回放观测到的 15 个数据输入均在白名单内，Test 访问数为 0。[数据加载器](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/common/data_whitelist.py) |

## 筛选判定

差值为所选在线端点的五种子等权配对均值。各数据集按两项基线的五种子在线 Macro AUC 均值择高，KuaiRand 取 HyperGate WD，MovieLens 取 M3 WD。

| 登记条件 | 重算结果 | 判定 |
| --- | --- | --- |
| 两个数据集相对匹配对照的 ΔMacro AUC 均 ≥ +0.0010 | KuaiRand +0.008387876，MovieLens +0.000100516 | MovieLens 未通过 |
| 至少一个数据集相对匹配对照的 ΔMacro AUC ≥ +0.0015 | KuaiRand +0.008387876 | 通过 |
| 所有有效单元相对匹配对照的 ΔAUC > −0.0010 | 最低值分别为 +0.004727194（KuaiRand d1t1）和 −0.000624694（MovieLens d2t1） | 通过 |
| 两个数据集相对最强同协议基线的 ΔMacro AUC 均 ≥ +0.0005 | KuaiRand −0.003807220，MovieLens −0.000454049 | 两者均未通过 |
| 方案实验臂无意外模块塌缩标记 | 457 条告警 | 未通过 |

## 问题、修正与运行状态

复核发现的执行或路由偏差为 0，需修正项为 0。历史 Test 核验依据为运行回执及加载器白名单。Stage 2 的调度和正式运行记录均为 0，按 STOP 关闭本轮筛选，Test 保持封存。[筛选记录](stage_1_screening_summary.md) · [最终判定](final_decision.json)
