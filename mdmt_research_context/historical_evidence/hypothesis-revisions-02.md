# 历史假设及修订 · 2/3

#### H014 — current-target source 对 rescue 的贡献在数据集间恒为零或恒为主导

- **Initial Hypothesis:** S5 KuaiRand 中 DH≈F，可能说明 current-target contribution 很小；也可能该模式普遍。
- **Origin:** S5 history×current factorial。
- **Tests Performed:** S5ML Equal MovieLens；S6 Sample 2×2；S7/S8 trajectory controls。
- **Supporting Evidence:** E015 的 KuaiRand Equal DH≈F；E020 的 MovieLens Sample late DH−F。
- **Contradicting Evidence:** E017 MovieLens Equal selected/final 中 DH 有非零成分；E019 selected Sample contrasts 小。
- **Evolution:** KuaiRand 单一结果 → S5ML 显示数据/阶段不同 → S6 又显示 objective 与训练阶段交互。
- **Current Status:** PARTIALLY_SUPPORTED。
- **Current Allowed Claim:** current-source effect depends on dataset/objective/checkpoint; cannot assign a universal zero or universal positive effect。
- **Claims That Should No Longer Be Made:** “DH 一定等于 F”或“target current 一定带来 rescue”。

#### H015 — Equal 下 history rescue 在 Sample 下仍达到 practical selected magnitude

- **Initial Hypothesis:** S5/S5ML history-dominant rescue 可直接推广到 Sample。
- **Origin:** Equal objective 下两数据集的 F/T results。
- **Tests Performed:** S6 Phase A F/T；Phase B Sample F/T/HT/DH。
- **Supporting Evidence:** MovieLens common-late DH effects (E020)；但不满足 selected practical target gate。
- **Contradicting Evidence:** E018/E019 两数据集 selected target contrasts 均低于 +0.003；S8 selected continuation null。
- **Evolution:** 跨 objective 外推 → Phase A 双 STOP → Phase B 显示晚期 MovieLens residual 仍存在，但不是 selected target rescue。
- **Current Status:** FALSIFIED（针对已测 Sample selected practical rescue claim）。
- **Current Allowed Claim:** Sample 已测最大域 target selected gates 没有 practical rescue；这不是证明所有设置效应严格为零。
- **Claims That Should No Longer Be Made:** “Equal 机制已在 Sample 下同幅复现”或“Sample 完全没有任何 optimizer-policy trajectory effect”。

#### H016 — target-only / HT 是安全可部署方法

- **Initial Hypothesis:** 只更新 target shared gradients 可保留 target gain 并避免 non-target loss。
- **Origin:** S3 target rescue。
- **Tests Performed:** S3–S6 记录 target/non-target cells、macro/worst、AUC/LogLoss。
- **Supporting Evidence:** 部分 Equal target cells 有大幅提升；S5 HT 对 KuaiRand d0 selected cost 有平均缓解。
- **Contradicting Evidence:** E014/E016 non-target penalties与 stage reversals；S5ML d0 cost/d1 gain pattern；E019–E021 Sample under threshold；没有部署型比较。
- **Evolution:** 诊断 intervention 被误写成 candidate method → trade-off、objective dependence 明确 → 仅保留诊断身份。
- **Current Status:** FALSIFIED（作为“已验证安全方法”的主张）。
- **Current Allowed Claim:** target-only/HT 是用于识别更新来源的诊断臂。
- **Claims That Should No Longer Be Made:** “target-only/HT 已解决负迁移”或“没有 non-target cost”。

#### H017 — late DH/history effect 能提高最终会选择的模型性能

- **Initial Hypothesis:** S6 late-stage DH gain 可能代表 optimizer-history 方法改善整体性能。
- **Origin:** MovieLens common/final gain 与 S6 trajectory reanalysis。
- **Tests Performed:** S7-A/B、S8 full-state continuation，以及 S6-R2 对 KuaiRand / MovieLens 保存 checkpoint 的 selected-solution 评估。
- **Supporting Evidence:** E020/E022 的固定 late checkpoint observations；E028 显示 KuaiRand R0-selected checkpoints 的 test non-target 与 macro 优势。
- **Contradicting Evidence:** E019 的 Sample selected-target gates 未过；E026/E027 的 S8 selected-best 对照；E029 的 validation/test 方向反转；E030 的 MovieLens selected-checkpoint null。
- **Evolution:** MovieLens late fixed-epoch gain → S8 未提高 MovieLens 原始 selected best → S6-R2 在 KuaiRand 发现 test-side selected gain，但 validation 同期不占优且 MovieLens 未复现。
- **Current Status:** PARTIALLY_SUPPORTED。
- **Current Allowed Claim:** KuaiRand Sample/M3OE 的 R0-selected DH 相对 F 有 test non-target mean +0.0068（4/4）和 macro mean +0.0044；target mean 为 −0.0004，validation non-target mean 为 −0.0039。该结果限于特定 dataset、objective、selection rule 和 test layer；S8 的 MovieLens null 仍成立。
- **Claims That Should No Longer Be Made:** “late DH 在所有数据集都提高正常选点性能”或“late DH 在任何 setting 都没有 selected test-side gain”；test-side observation 也不证明 validation optimum 或 optimizer mechanism。

#### H018 — negative validation-gradient utility 是独立且充分的性能退化原因

- **Initial Hypothesis:** late negative U_k/harmful contribution 造成 MovieLens 性能下降，可作为梯度方法干预靶点。
- **Origin:** S7-A 的 late MovieLens alignment。
- **Tests Performed:** KuaiRand negative-U counterexample、S7-B same-θ current intervention、S8 effective-update continuation。
- **Supporting Evidence:** E024 的 MovieLens late 时序关联；E025 的同 θ 梯度层响应。
- **Contradicting Evidence:** KuaiRand negative U_k 但 AUC 继续升；S7-B utility 改善后 validation 未改善；S8 effective alignment 与 rescue seed 不对应。
- **Evolution:** 相关性 → same-θ 改变 gradient geometry → 未见 validation benefit，过拟合/Adam 轨迹为更强解释。
- **Current Status:** WEAKENED。
- **Current Allowed Claim:** U_k 是条件性局部一阶统计，在 MovieLens late overfit regime 与下降同步。
- **Claims That Should No Longer Be Made:** “negative U_k 必然造成性能下降”或“修复 U_k 就会改善 validation”。

#### H019 — Sample 在极端 ratio 下存在 selected minority-domain under-optimization

- **Initial Hypothesis:** 当前自然比例下无 practical residual NT，但更极端不均衡可能出现 minority-domain gap。
- **Origin:** S8 之后的研究问题陈述；不是已观测事实。
- **Tests Performed:** S1/S2 的已测自然设置；未见本问题的 extreme-ratio selected test。
- **Supporting Evidence:** 目前无直接 evidence。
- **Contradicting Evidence:** E009 的自然设置 Sample joint-vs-SD 无 practical NT。
- **Evolution:** 作为 open question 保留；不得把小域/困难域等同，也不得当作已有问题。
- **Current Status:** OPEN。
- **Current Allowed Claim:** 现有资料没有建立该 gap；问题在未测 ratio/target 设置中仍开放。
- **Claims That Should No Longer Be Made:** “Sample 已知存在 minority under-optimization”或“它必然存在”。

#### H020 — Domain×Task gradient structure 可普遍跨模型/数据集推广

- **Initial Hypothesis:** S7-A 的结构可能是普遍 MDMT 梯度规律。
- **Origin:** 两数据集 Domain×Task probe。
- **Tests Performed:** S7-A 两数据集、S7-B same-θ 对照；未有相同 probe 的跨 backbone 扩展。
- **Supporting Evidence:** E023 的两数据集 domain-organized cosine observation。
- **Contradicting Evidence:** E024 的 utility/performance 差异；KuaiRand 对照与 MovieLens 不同；P7 不是相同机制 probe。
- **Evolution:** 局部结构被观察到 → 可推广性未检验，性能机制解释被后续结果收窄。
- **Current Status:** OPEN。
- **Current Allowed Claim:** 所测模型与数据中可见 Domain×Task 结构；跨骨干、数据、域任务不确定。
- **Claims That Should No Longer Be Made:** “已证明普遍梯度机制”或“P7 组件迁移等于机制复制”。

#### H021 — KuaiRand DH selected-test gain 只是选择规则或单点尖峰造成

- **Initial Hypothesis:** S6-R2 的 KuaiRand R0 test non-target gain 可能只依赖 canonical selection rule，或由单个窄 validation peak 偶然产生。
- **Origin:** R0-selected test 对照中观察到 DH−F non-target AUC 提升。
- **Tests Performed:** S6-R2 Part A 的 R0–R4 validation selection 与 A-grid sensitivity；Part C 的 selected-window 分类。
- **Supporting Evidence:** E028/E031 中存在边界：R1/R3/R4 的 exact reselected test 指标不完整，A-grid 仅限六个保存点；seed 2025 对 alternative-rule gain 有反向响应；DH seed 2023 是 narrow spike。
- **Contradicting Evidence:** E028 的 R0 test ΔN 为 +0.0068、4/4 正；R1/R3/R4 A-grid ΔN 均值为正且各 3/4 正；E031 的 DH windows 3/4 为 moderate，而 F 为 3/4 narrow spike。
- **Evolution:** 单一 R0 观察引出 selection/peak artifact 解释 → 多规则 sensitivity 与 window 分类削弱“完全由单点/单规则造成” → exact alternative-rule test 缺失与 seed caveats 保留不确定性。
- **Current Status:** WEAKENED。
- **Current Allowed Claim:** 在已存 checkpoint 上，测试结果不只出现在 canonical R0；但 R1/R3/R4 的支持来自 A-grid sensitivity，不能称为 exact-rule replication，也不能推广到其他 dataset。
- **Claims That Should No Longer Be Made:** “R0 的 test gain 已证明对所有 selection rule、seed 或 dataset 稳健”或“已彻底排除 checkpoint timing”。

#### H022 — KuaiRand DH selected-test gain 可由单一参数分区定位

- **Initial Hypothesis:** 把 DH 与 F 的 selected parameters 按 shared/architecture/private 分区交换，可以定位 DH test-side gain 由哪一侧承载。
- **Origin:** S6-R2 Part D 的 parameter-swap analysis。
- **Tests Performed:** KuaiRand 四 seeds 的 manifest-based cross-partition hybrid inference；验证 state-dict key/shape parity 和锚点重现。
- **Supporting Evidence:** E028 确立了 KuaiRand 完整模型的 test-side DH−F 差异，这是提出分区定位假设的动机；该证据本身没有识别参数分区。
- **Contradicting Evidence:** E032 中 C/D cross-partition hybrids 的 test macro 在四 seeds 均降至约 0.52–0.58；E_hybrid≈C_hybrid，F_hybrid≈F_full，未能保留或定位 DH gain。
- **Evolution:** 预期由参数交换识别承载分区 → 两个方向的 cross-partition swap 均大幅退化 → 结果与分区间 co-adaptation 一致，无法分配完整 DH gain 的来源。
- **Current Status:** WEAKENED。
- **Current Allowed Claim:** 该 manifest partition 下的已训练组件不能直接互换；swap 结果不支持“某一侧单独承载增益”，也不能证明 co-adaptation 是 test gain 的原因。
- **Claims That Should No Longer Be Made:** “DH shared/architecture 或 private 参数分区已被独立识别为 selected-test gain 的来源”。

#### H023 — Checkpoint timing alone explains the KuaiRand DH selected-test gap

- **Initial Hypothesis:** DH 与 F 的 selected test 差异完全来自所选 epoch 不同，而非同一训练阶段的 policy difference。
- **Origin:** S6-R2 Part B decomposed selected validation differences into policy and timing terms。
- **Tests Performed:** S6-R2 val-layer anchor decomposition and same-epoch test trajectory on the saved checkpoint grid。
- **Supporting Evidence:** E029 shows large validation timing terms (TimingAlongF = −0.0120 for non-target AUC; 4/4 negative) and anchor-dependent policy terms。
- **Contradicting Evidence:** E029 shows same-epoch test non-target Δ(e) positive at 16/20 saved seed×epoch points, so timing alone is not established as the entire test-side explanation。
- **Evolution:** canonical selected epochs 不同使 timing 成为候选解释 → validation decomposition 显示对 timing 敏感 → 实际 selected epochs 的 test decomposition 不可得，test-side attribution 仍开放。
- **Current Status:** OPEN。
- **Current Allowed Claim:** Checkpoint timing contributes to validation-layer differences; whether it explains most of the KuaiRand test-side selected gain is unresolved。
- **Claims That Should No Longer Be Made:** “Timing fully explains the test gain” or “timing is irrelevant to the selected contrast”。

#### 假设状态计数

| 状态 | 数量 |
|---|---:|
| ACTIVE | 2 |
| PARTIALLY_SUPPORTED | 3 |
| WEAKENED | 5 |
| FALSIFIED | 9 |
| SUPERSEDED | 1 |
| OPEN | 3 |
| **合计** | **23** |


---

#### 新增假设演化 H024–H032（2026-10-15—2026-10-18）

#### H024 — 同 Sample 目标下改变q不会产生selected性能影响
- **Initial/competing claim:** 由于期望目标相同，Natural/Balanced训练效果应相同，或“Sample消除全部optimizer/sampling影响”。
- **Evidence:** Stage2D同目标 SB−SN validation −0.010406、4/4负；v2固定fusion也观察负向；N17主selected宽CI，不能断言普遍负/非零。
- **Current Status:** **FALSIFIED**（“相同期望目标必然同训练”的通用命题）。
- **Allowed Claim:** 相同期望目标下有限batch、状态与trajectory可变；效应大小/方向及统计确认视协议而异，N17 KR主检验未确认。E034–E039。

#### H025 — Adam是同目标采样效应发生的通用必要条件
- **Initial/competing claim:** 不采用Adam或不保留其历史状态，就不会出现q影响训练性能。
- **Evidence:** v2无动量SGD SB−SN −0.002104、4/4负；v3 SGD亦有条件性差异。
- **Current Status:** **FALSIFIED**（通用必要性）。
- **Allowed Claim:** 不排除Adam历史对某些特定Equal/S5或q×LR/状态局部效果有作用；m/v唯一中介尚未被证实。E015、E036–E038。

