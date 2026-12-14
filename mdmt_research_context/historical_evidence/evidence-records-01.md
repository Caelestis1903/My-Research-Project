# 证据记录 E001–E078 · 1/9

## 证据记录 E001–E078

[该记录历史版本](../shared/SOURCES.md#s086)

> **2026-11-15最新入口：** 已增补E070–E078，承接11/09 A0、11/09 PUB-MDMT、11/10 EMA因果归因和11/11 EMA_NEXT。证据条目记录的是研究证据组，不等于新增独立seed或外部样本；最新判断见[Global Summary](../shared/SOURCES.md#s085)。

> **2026-10-26 总证据增量：** 历史 E001–E043 保持原编号与观测；后文新增 E044–E057（N18/N19/CM19、自然比例审计、重加权/调幅、10-24/25/26方法）。10-09的STRONG/MEDIUM/WEAK计数表仅是旧快照，**不得把新增证据默认加为“更多独立seed”**。总研究结论、后期修订和原始阶段路径以 [2026-10-26跨阶段总报告](../shared/SOURCES.md#s087) 为准；RCF-v1仍为设计，非实验效果证据。



> **2026-10-18 增量:** 以下 E001–E032 是截至 2026-10-09 的历史证据，不被覆盖；本文件末尾新增 **E033–E043**。后续阶段主证据以[跨分支整合](../shared/SOURCES.md#s088)限定的数据集、样本、目标、训练协议、选择函数和统计检验为准。以下新编号代表**研究证据组**，不是每个原始训练的独立重复。


状态截至 2026-10-09。Evidence 只记录直接观察与审计事实；Interpretation、status 和可接受外推单独列出。AUC 差均注明方向；除非写明，跨 seed 的均值使用报告口径，不能把 cell/epoch 当作独立 seed。

#### E001 — MovieLens 梯度 SNR 不支持“小域必然更噪”

- **Observation:** P1 的共享参数诊断中，batch=40960 时 d0/d2 SNR 为 0.5085/0.5584；batch=4096 时为 0.0524/0.0511，大小差异消失并反向。梯度 cosine 为弱正。
- **Source Experiments:** EXP001。
- **Source Reports:** [`P1_diagnosis.md`](../shared/SOURCES.md#s001)；[`P6_ablation.md`](../shared/SOURCES.md#s014)（SNR 反推 γ 的后续 ablation）。
- **Dataset / Objective / Model:** MovieLens-1M；旧 as-published objective；M3oE。
- **Seeds:** 5（2022–2026）；SNR 汇总含 epoch×seed 配对观测。
- **Effect Direction / Magnitude:** Mixed / batch dependent；SNR 差约 −0.050（40960）與 +0.0013（4096），不支持稳定的小域劣势。
- **Robustness / Scope:** Weak；单数据集、单共享参数定义、两种 batch size。
- **Current Status:** TENTATIVE。
- **Current Interpretation:** 该测量条件下，小域较低 SNR 不是稳定现象；P6 的 SNR-derived momentum 未改善也不说明所有数据域都没有噪声差异。
- **Alternative Explanations:** batch size、样本组成、共享参数集合、梯度方差估计方式。
- **Evidence Strength:** WEAK。

#### E002 — 历史 comp1 增益随 ratio 并非单调，ratio 与总 N 曾混杂

- **Observation:** MovieLens 早期 comp1 相对 baseline 的 AUC 差随 downsample ratio 依次约为 +0.0064、+0.0034、−0.0012、+0.0053、+0.0166、+0.0202；后两档同时改变总训练样本量。P0-2 固定 N 设计仍观察到 ratio 对部分增益有贡献。
- **Source Experiments:** EXP003、EXP006。
- **Source Reports:** [`ML_P5_REPORT.md`](../shared/SOURCES.md#s002)、[`P0_2_STAGE_REVIEW.md`](../shared/SOURCES.md#s004)。
- **Dataset / Objective / Model:** MovieLens-1M；历史训练目标；M3oE。
- **Seeds:** P5 各 ratio 为 3 或 5；P0-2 为 4。
- **Effect Direction / Magnitude:** Mixed；P5 不是单调曲线；P0-2 ratio=50 的 L-role Δtransfer −0.015545 ± 0.010894。
- **Robustness / Scope:** Medium；旧实验与固定 N 复核方向不完全相同，且 role/ratio/样本结构不可视为单一变量。
- **Current Status:** SUPERSEDED（针对“ratio 单调解释”）。
- **Current Interpretation:** ratio 与 early comp1 表现有关，但不足以支持单调 ratio law 或 domain-size 单因果。
- **Alternative Explanations:** 总 N、域身份、有效 loss 权重、样本多样性、checkpoint、初始化方差。
- **Evidence Strength:** MEDIUM。

#### E003 — 大域角色上的旧退化不局限于 M3oE，但不识别 size 单因果

- **Observation:** 固定 N 角色轮换中，P0-1 的 L-role Δtransfer 为 −0.014557 ± 0.007439；P0-2 ratio=50 的 L-role 为 −0.015545 ± 0.010894。P0-3 的 MMoE 也出现 L-role 负 transfer（约 −0.0116），与 M3oE 同向。
- **Source Experiments:** EXP005–EXP007。
- **Source Reports:** [`P0_1_STAGE_REVIEW.md`](../shared/SOURCES.md#s003)、[`P0_2_STAGE_REVIEW.md`](../shared/SOURCES.md#s004)、[`P0_3_STAGE_REVIEW.md`](../shared/SOURCES.md#s005)。
- **Dataset / Objective / Model:** MovieLens；旧 objective；M3oE 与 MMoE。
- **Seeds:** 4 per matrix; role/cell 配对数见各报告。
- **Effect Direction / Magnitude:** L-role 负向；约 −0.01 AUC 量级。
- **Robustness / Scope:** Medium；跨两个骨干和多个 role 条件，但仍受 objective、有效权重、域身份、训练收敛共同影响。
- **Current Status:** SUPPORTED（限所测 fixed-N 配置）。
- **Current Interpretation:** 早期退化不是 M3oE 独有；角色轮换比某一个物理域的解释更可信，但域大小未被独立操纵。
- **Alternative Explanations:** Objective 权重、域身份与难度、样本多样性、gradient scale、训练收敛。
- **Evidence Strength:** MEDIUM。

#### E004 — Equal 与 Sample 是不同目标；Sample 在已测选点减轻 Large-cell 损伤

- **Observation:** P0-4 中，Equal-train / Equal-select 的 L-role Δ 为 −0.0155，Sample-train / Equal-select 为 −0.0012；P0-5 与 S2 的 Sample 条件也未达到预设 practical negative-transfer 门槛。S2 Equal−SD 有 8/24 组达到 −0.003 或更差，严格组合 gate 为 3/24；Sample−SD 为 0/24。
- **Source Experiments:** EXP008–EXP009、EXP022。
- **Source Reports:** [`P0_4_STAGE_REVIEW.md`](../shared/SOURCES.md#s006)、[`P0_5_STAGE_REVIEW.md`](../shared/SOURCES.md#s007)、[`stage_S2_analysis.md`](../shared/SOURCES.md#s019)。
- **Dataset / Objective / Model:** 主要为 MovieLens；S2 另含 KuaiRand；M3oE。
- **Seeds:** 4 per later stage; P0 summary uses paired role/seed blocks。
- **Effect Direction / Magnitude:** Sample 相对 Equal 缩小 L-role 损伤约 0.0143 AUC；S2 KuaiRand tab1 click Equal−SD −0.045006 ± 0.000602，4/4 同向、5/5 common epochs 为负。
- **Robustness / Scope:** Strong within tested objective, dataset, target, and checkpoint definitions；selected/common/final 并非同一 estimand。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** 目标加权会改变观察到的域级结果；Sample 减轻了所测 Large-cell selected 损伤，但不证明 Sample 对所有域/任务普遍最优或机制已识别。
- **Alternative Explanations:** Effective objective coefficient、采样 exposure、dataset split/label shift、checkpoint selection、task/domain interaction。
- **Evidence Strength:** STRONG。

#### E005 — comp1 的早期 residual 存在，但不证明 domain-conditioned momentum 独特

- **Observation:** P0-5 Sample+comp1 的 residual AUC 为 +0.005407 ± 0.000620（12 paired blocks）。S0 中 comp1 相对 sample Adam 有正差，但相对 validation-selected uniform EMA 的 macro AUC 差为 −0.003033 ± 0.000815，4-seed 均值支持统一 EMA。
- **Source Experiments:** EXP009、EXP018、EXP020。
- **Source Reports:** [`P0_5_STAGE_REVIEW.md`](../shared/SOURCES.md#s007)、[`P6_ablation.md`](../shared/SOURCES.md#s014)、[`stage_S0_analysis.md`](../shared/SOURCES.md#s016)。
- **Dataset / Objective / Model:** MovieLens；P0/P6 历史目标与 S0 Sample；M3oE。
- **Seeds:** P0-5 12 paired blocks；P6 5；S0 4 seeds × 3 rotations。
- **Effect Direction / Magnitude:** 历史 residual 为正；S0 comp1−uniform-EMA macro AUC −0.003033 ± 0.000815。
- **Robustness / Scope:** Medium；不同阶段协议不能把数值直接合并；S0 是机制特异性更强的匹配对照。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** 旧协议下 residual 确实出现；可接受的当前结论是它没有显示出相对可选 uniform-smoothing family 的独立优势，不是“EMA 在任何配置都无效”。
- **Alternative Explanations:** 训练 exposure、objective、验证集选点、平滑策略族、任务/域聚合。
- **Evidence Strength:** MEDIUM。

#### E006 — 已测 curriculum / schedule / adaptive calibration 未稳定胜过 Sample

- **Observation:** P1-2 forward curriculum−none overall AUC +0.000839 ± 0.001018（p=0.198）；E5 Forward 对 static Sample 的 fixed-final 正向 seed 为 1/4，未过预设 GO gate；E6 Adaptive-NoEMA 未过 margin，Adaptive-EMA 未过 remaining-domain safety gate；E7 因 E6 STOP 而 0 runs。
- **Source Experiments:** EXP010、EXP015–EXP017、EXP018（P6 component arms）。
- **Source Reports:** [`P1_2_STAGE_REVIEW.md`](../shared/SOURCES.md#s008)、[`stage_E5_analysis.md`](../shared/SOURCES.md#s009)、[`stage_E5_go_no_go.md`](../shared/SOURCES.md#s010)、[`stage_E6_analysis.md`](../shared/SOURCES.md#s011)、[`stage_E6_go_no_go.md`](../shared/SOURCES.md#s012)、[`stage_E7_gate_stop.md`](../shared/SOURCES.md#s013)。
- **Dataset / Objective / Model:** MovieLens 与 KuaiRand；M3oE；比较围绕 Sample baseline。
- **Seeds:** P1-2 为 4-seed 配对设计；E6 为 4 seeds、24 runs；E7 未运行。
- **Effect Direction / Magnitude:** Mixed / 未达到适用 gate；E6 Adaptive-EMA overall AUC +0.001584，但 Medium-domain safety gate 失败。
- **Robustness / Scope:** Strong against the claim that these tested variants passed their own gates；不覆盖所有 schedule/controller。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** 在报告覆盖的实现、预算与 gate 内，未建立课程或自适应方法稳定超过静态 Sample 的证据。
- **Alternative Explanations:** 预算、schedule 范围、域定义、selected vs common/final 指标、单个配置失配。
- **Evidence Strength:** STRONG。

