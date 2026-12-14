# 十月上旬至十八日分支审查 · 2/2

#### 4. 问题去向：旧 OQ001–OQ010 与新 Q1–Q53 统一追踪

**机器可读完整清单：[Experimental_Question_Disposition_20261018.json](../shared/SOURCES.md#s083)**。保留53条问题的历史状态、必要原结论、最后一次具体证据、未排除解释和最小后续判别；Q1–Q46 的源历史字段仍见 N17 branch 的 [QUESTION_REGISTRY_FINAL.json](https://github.com/Caelestis1903/My-Research-Project/blob/codex/execute-2026-10-17-run/research_plans/2026-10-17/execution_20261017/QUESTION_REGISTRY_FINAL.json)。主文件**不**把“某一轮已执行完所有触发实验”误认为“所有机制问题已解决”。

| 旧主报告问题 | 截至 10-18 的裁决 | 新证据或仍缺什么 |
| --- | --- | --- |
| OQ001 Sample 极端域比例仍否有少数域损伤 | **开放** | V8 mask/物理复制与自然独立新样本量不等价；不能以无新增极端自然比例终局解决 |
| OQ002 size 独立因果，还是身份/任务/曝光代理 | **未识别；拒绝以大小直接定义难度** | N2 只排除所测固定点 count-fluctuation 主导 trace，不识别真实新增 unique N 的性能因果 |
| OQ003 S5 Equal persistent history 的 m/v/共享/架构组成 | **未识别，历史身份不足** | v3/N17 的**新 Sample q** shadow state 不是原 S5 Equal 同θ/同 lineage |
| OQ004 Equal access/history 跨模型/target/数据集范围 | **开放** | 后续主要是固定 J 的 q，未完成 Equal access 的跨 backbone 因果复制 |
| OQ005 ML late DH overfit vs optimizer-policy | **边界缩窄，唯一机制未识别** | S8 原 best 不改善；v3/N17 提供阶段/绝对健康反例，未把 old DH 的每条路径单独归因 |
| OQ006 Domain×Task gradient 结构跨设置稳定 | **部分机制描述，普适性开放** | 完整定θ谱/任务方向及局部块支持，缺稳定 performance 中介 |
| OQ007 训练/测试人口或标签漂移 vs objective | **人口权重算术已解决，域内 shift 因果开放** | N0/N17 三权重同预测反号，无法解释域内 split 的因果来源 |
| OQ008 S5-ML 不同复现来自数据/阶段/结构哪一项 | **开放** | 跨环境改变配置束，无法从 ML vs KR 自然观测剥离单因素 |
| OQ009 S6-R2 val/test 反转及精确协议再现 | **依旧未解释；重建未稳定重现** | B1 新模型/lineage 不同，已识别 selection 部分但非充分原因 |
| OQ010 S6-R2 参数置换 collapse 的定位 | **开放** | 原 swap 不能定位；V7/N3 是新状态局部控制，不是原 intact DH 分区唯一中介 |

**Q1–Q53 新增/修订的状态分层（截至最新证据）：**

- **已解决事实/审计身份（但不许扩大外推）：** Q15 同图/同目标公式及 q 校正、Q26 D3/SAF 目标边界、Q29 实际参数支持、Q31 调参/确认seed独立、Q32 固定SGD旧读数口径更正、Q33 common/own LR估计对象、Q39 同轨迹前缀身份、Q43 ML固定subset 复制、Q45 本轮全H100端点完成；Q3 的“Adam对一切效应必需”原命题为 FALSIFIED，Q34 moment telemetry 的旧修复保留。**已解决的是精确定义的局部命题，不是整个研究线全关闭。**
- **在已测设置内观察到效应、但推广或独立解释受限：** Q1–Q2、Q7–Q8、Q10–Q11、Q12–Q14、Q16–Q18、Q23–Q25、Q28、Q30、Q35–Q38、Q40–Q42、Q44、Q46–Q50、Q52。要逐条看完整清单的原始状态和最新边界，而不是按“BOUNDARY”统一叫未完成。
- **当前方案不能唯一识别（应转为明确新辨别研究，而不是反复复核同批数据）：** Q4（m/v/history必要性）、Q5（重复/曝光/覆盖/顺序分解）、Q6/Q22（共享长期必要性）、Q9（域/任务独立因果）、Q19–Q21（重叠支持与谱shape vs trace）、以及 Q51（Adam即时均值更新，**INCONCLUSIVE**）。
- **证据精度明确不足：** Q53 KR SGD共同LR selected差的t95 [−.004309,+.005984] 同时跨±.003，既不能宣告为零、也不能宣告实用提升/损伤；不要把“增seed追显著”作为机械下一步，除非先固定效应界与统计精度目标。
- **新Q47–Q53 全数保留：** Q47评价权重/人口，Q48调LR和预算，Q49计数与quota，Q50共享C局部路径，Q51 Adam瞬时漂移，Q52 EMS/MIS先例，Q53 SGD精度。N17 对它们的状态分别是 **5个 BOUNDARY、2个 INCONCLUSIVE**；“本轮执行完成”不意味着理论问题解决。

问题不能因“数量限制”自动关闭；新增问题/未识别项不设数额上限。“未触发”必须和“已实验否定”分开。任何新的机制研究应写清将从哪篇 MDMT 方法的哪项假设、迁移边界或尚未解决的矛盾切入，而不是再以早已不主张的“小域必然困难”作为研究动机。

#### 5. 当前能成立的最终结论及行动边界

1. **存在条件效应：** 同一 Sample 经验目标下，改变域采样 q（配以 p/q 校正）能改变批梯度高阶统计、优化路径和某些配置/阶段的 AUC/LL；统计与泛化范围取决于 LR、optimizer、fusion、dataset、物理人口、时钟及 validation selection，**没有普遍收益/损伤定律**。
2. **采样效应可在无动量 SGD 下复现。** Equal/S5 的 Adam 历史作用在其受控设置下成立。固定点的域计数波动解释不了测得的 trace 差；谱形、域内噪声、重复、覆盖与共享 C 的长期作用尚未分离。
3. **不应以数据量代替困难度：** 三自然域的规模、输入、正例率、域任务分布、split、baseline 等高度共变，大小不是独立已识别原因。历史一开始就已拒绝“小域=困难域”；不应再把反复否定它算作新创新。
4. **评价是研究结论的一部分：** 报告必须绑定 macro vs train-p/test-p weighted cell AUC（均不是pooled AUC）、AUC vs LL、validation vs test、selected vs same-clock/E100/AULC、同q不同LR与独立seed；不能只看使单一方法显得有利的一组端点。
5. **方法化暂不成立：** 已测试静态 Balanced、历史 late rescue、局部 C/state 方案均不满足本项目的可用收益和全单元非劣/证据门。既有文献覆盖许多一般采样/优化机制；目前适合主张**条件边界与可证伪问题**，而不是新 MDMT 优化算法已获验证。**NO_GO 只针对本轮所测候选和当前证据**。
6. **最少必要的下一轮辨别**（不是本次合并自动新训）：优先预注册固定 ML 人口上的 **q×LR(.0003,.001) 完整2×2、独立 optimizer seed、相同外部进度和主要评价**，针对 ML own E100 +.021145 与 selected −.010875 这个最有研究价值的冲突；保留所有六cell和 LL保护，避免事后调主终点。是否进一步独立测 S5历史状态或共享C长期机制，必须以新的明确可区分反事实与可获得的原工件为前提，不做无止境的重复防御测试。

#### 6. 阅读路径和计数口径

1. 先读本文件（跨轮最终口径），再读 [Global Summary](../shared/SOURCES.md#s085)、[Stable Findings](../shared/SOURCES.md#s105)、[Evidence Ledger](../shared/SOURCES.md#s086)、[Contradiction Register](../shared/SOURCES.md#s084)。
2. 逐问题查 [53条问题去向 JSON](../shared/SOURCES.md#s083) 与 [Open Questions](../shared/SOURCES.md#s091)，识别“现象已证实 / 机制未识别 / 缺独立场景 / 科学NO / 条件未触发”。
3. 原始分支报告链接列于第1节；精确数字、置信区间、每seed和数据来源须回查各分支的 CSV/JSON/审计收据。**main 本次只汇总文字与提取后的问题清单，不复制所有原始数据、所有训练提交、状态 checkpoint 或试验算法。**
4. 新 EXP 编号作为**研究阶段索引**而非把每个派生分析都算新独立实验。B1、Stage2D、v2、v3、N17 之间的祖先共享、读取旧模型和派生统计不得重复加总；16/16 Stage2D、v2已核验子集、v3规定训练和 N17 的120条新H100分别按**自己协议**报告。

