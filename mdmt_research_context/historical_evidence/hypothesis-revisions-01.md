# 历史假设及修订 · 1/3

## 历史假设及修订

[该记录历史版本](../shared/SOURCES.md#s107)

> **2026-11-15 最新修订：** 历史假说/反例原文和适用边界继续保留；新增H048–H053承接11/09–11/11的已完成研究。当前总体结论见[Global Summary](../shared/SOURCES.md#s085)、[Evidence Ledger](../shared/SOURCES.md#s086)。不要将假说清单解释为研究者曾经认可的错误先验。

> **2026-10-26 假设更新：** H001–H032是截至10-18的研究假说/竞争解释清单，**不是用户曾经持有的信念清单**。新增H033–H040承接后期自然人口、梯度/共享、RHD/LPS/DFD和RCF设计。旧状态计数是历史截面，不重新汇总为“目前否定了多少科研方向”；以[跨阶段总报告](../shared/SOURCES.md#s087)为当前裁定。



> **2026-10-18 补充与归因纠正：** H001–H023 是 10-09 的历史研究假设/竞争解释索引，**不是用户曾认可这些假设的清单**。尤其用户从研究早期便不把“小域=困难域”当作自己的结论；H002/H003 中域大小、低SNR等是**供数据挑战的候选解释**，不得反过来当成研究起点或把反复证伪它们冒充新创新。下方新增H024–H032，以及[跨分支综合结论](../shared/SOURCES.md#s088)和[53问题去向](../shared/SOURCES.md#s083)为当前覆盖口径。历史快照计数不自动代表更新后的条目数。


本文件把历史解释与当前允许的最强陈述分开。状态截至 2026-10-09；Hypothesis 状态只使用 `ACTIVE / PARTIALLY_SUPPORTED / WEAKENED / FALSIFIED / SUPERSEDED / OPEN`。

#### H001 — M3oE 独有的大域牺牲

- **Initial Hypothesis:** 大域退化是 M3oE 特有的共享结构问题。
- **Origin:** 早期 MovieLens/P5 中观察到的 L-role loss 与 comp1 gain。
- **Tests Performed:** P0-3 增加 MMoE；P0-1/2 轮换物理域与大小角色。
- **Supporting Evidence:** E003 中 M3oE 的早期结果。
- **Contradicting Evidence:** E003 中 MMoE 也出现同向 L-role 退化。
- **Evolution:** 初期 M3oE-specific → P0-3 后改为多骨干现象 → 后续 objective 研究又限制了它的通用表述。
- **Current Status:** SUPERSEDED。
- **Current Allowed Claim:** 在若干旧 MovieLens 配置中，较大的训练角色出现较低 joint-vs-reference transfer；该现象不只见于 M3oE。
- **Claims That Should No Longer Be Made:** “M3oE 固有地牺牲大域”或“Star topology 导致此现象”。

#### H002 — Domain size 是退化的独立主因

> **2026-10-18来源注记：** 这里是供检验的竞争解释，不等于用户最初认定“小域就是困难域”或认定小域更噪。后续不应以反复否定这一非前提代替真正的新问题探索。

- **Initial Hypothesis:** 大域/小域样本量差异直接造成 observed trade-off。
- **Origin:** L/M/S 角色结果及 early P0 系列。
- **Tests Performed:** P0-1/2 role rotation、P0-3 backbone、S2 objective contrasts、S4/S5 KuaiRand natural、S6 两个最大域 target。
- **Supporting Evidence:** E003、E010 有所测 Large-role 关联。
- **Contradicting Evidence:** E003/E010；S6 的 MovieLens d0 实为中域、d1 才是最小域；不同域/目标/阶段方向不一致，且无独立 size 操纵。
- **Evolution:** role 相关性 → 怀疑 size → 识别 objective、域身份、weight、收敛等混杂，独立因果未识别。
- **Current Status:** WEAKENED。
- **Current Allowed Claim:** Domain size 可以是调节变量或代理变量，但现有矩阵不能认定为主要解释。
- **Claims That Should No Longer Be Made:** “小域就是困难域”“大域必然受损”“size 已被证明是根因”。

#### H003 — 小域梯度 SNR 必然更低，因此需要按域动量

> **2026-10-18来源注记：** 这里是供检验的竞争解释，不等于用户最初认定“小域就是困难域”或认定小域更噪。后续不应以反复否定这一非前提代替真正的新问题探索。

- **Initial Hypothesis:** 小域样本少、噪声大，需更长 EMA 记忆。
- **Origin:** P1 的早期设计动机。
- **Tests Performed:** P1 D0.4 两个 batch size；P6 SNR-derived γ；S0 匹配平滑对照。
- **Supporting Evidence:** 某些梯度范数在少量设置下不同，但未形成稳定 SNR 规律。
- **Contradicting Evidence:** E001；P6 的 SNR-derived γ 未胜过公式控制，E008 未显示 per-domain momentum 独特收益。
- **Evolution:** 直觉性前提 → 实测不稳定 → 不再作为方法前提。
- **Current Status:** FALSIFIED（限已测 MovieLens 统计口径）。
- **Current Allowed Claim:** P1 的两种 batch 条件没有显示稳定的小域低 SNR。
- **Claims That Should No Longer Be Made:** “小域更噪已被证实”或“p_d 可直接作为梯度噪声补偿标尺”。

#### H004 — comp1 的收益来自独有的 domain-conditioned momentum

- **Initial Hypothesis:** comp1 的收益不能由普通平滑或 Adam 记忆解释。
- **Origin:** P5/P6 中 comp1 大幅优于 baseline 的结果。
- **Tests Performed:** P6 uniform γ、手工/SNR-derived γ；S0 validation-selected uniform EMA 与记忆控制。
- **Supporting Evidence:** E005 的早期 Sample+comp1 residual 与 P6 旧结果。
- **Contradicting Evidence:** E008：uniform EMA 在 S0 的旋转均值中逐 seed 优于 comp1。
- **Evolution:** 强机制主张 → 找到 residual → 匹配控制否定独特性，保留“旧 setting 下可复现 residual”而非机制因果。
- **Current Status:** FALSIFIED。
- **Current Allowed Claim:** comp1 在某些旧目标/配置中有正向差异；它没有显示相对可选 uniform-smoothing family 的独立优势。
- **Claims That Should No Longer Be Made:** “SNR/域条件动量机制已被确立”或“uniform EMA 全面无效”。

#### H005 — comp1 收益随 imbalance ratio 单调扩大

- **Initial Hypothesis:** ratio 越极端，comp1 越有效。
- **Origin:** P5 高 ratio 结果。
- **Tests Performed:** P5 ratio sweep；P0-2 固定 N ratio sweep。
- **Supporting Evidence:** 若干高 ratio 设置差值较大。
- **Contradicting Evidence:** E002 中 P5 曲线非单调，r30/r100 又改变总 N；P0-2 只支持 ratio 部分贡献。
- **Evolution:** 对高 ratio 的描述性观察 → 固定 N 后仍有限关联 → 单调规律不成立。
- **Current Status:** FALSIFIED。
- **Current Allowed Claim:** 在某些固定 N 条件下，ratio 与方法差异相关。
- **Claims That Should No Longer Be Made:** “comp1 效果随 ratio 单调增长”或“高 ratio 结果证明 size 机制”。

#### H006 — Equal/Sample objective mismatch 影响域级性能

- **Initial Hypothesis:** 等权六项目标在样本占比悬殊时可能改变 large-cell/target 表现；Sample 可能缓解。
- **Origin:** P0-4 的权重与选点对照。
- **Tests Performed:** P0-4/5、E1/E3/E4、S2–S6 objective contrasts。
- **Supporting Evidence:** E004、E010、E021。
- **Contradicting Evidence:** E4 的 train-test mixture/label shift、MovieLens checkpoint reversals、S6/S8 的 dataset/stage dependence；权重与 exposure 的单独贡献仍未完全拆分。
- **Evolution:** 大域牺牲解释 → objective-sensitive observation → 受数据、目标、阶段限制的解释。
- **Current Status:** PARTIALLY_SUPPORTED。
- **Current Allowed Claim:** Equal 与 Sample 是不同有效目标；在所测 Equal cells 可见局部退化，Sample 在指定 selected 条件下减弱它。
- **Claims That Should No Longer Be Made:** “Sample universally optimal”“Equal universally wrong”或“系数变化是唯一中介”。

#### H007 — Sample objective 下仍普遍存在 practical residual negative transfer

- **Initial Hypothesis:** 即使 Sample 修正目标，shared MTL 仍普遍损害某些域，足以支撑 Safe-MTL 主线。
- **Origin:** 早期单元级负差值。
- **Tests Performed:** S1 多数据集、多骨干、joint-vs-SD；S2 Equal/Sample；S6 selected gates。
- **Supporting Evidence:** 零星小负单元；E009 未达到 practical 阈值。
- **Contradicting Evidence:** E009 的 0/72 practical NT；E018 的两个 Sample target gates 均 STOP。
- **Evolution:** 个别负 cell → 配对扩展未重复稳定实用损害 → 该普遍主张停止。
- **Current Status:** FALSIFIED（S1/S6 已测协议内）。
- **Current Allowed Claim:** 已测 Sample 自然比例与 reference 条件未显示普遍 practical NT。
- **Claims That Should No Longer Be Made:** “Sample 下已有稳定普遍负迁移问题”。

#### H008 — Curriculum / 时间 schedule 稳定优于静态 Sample

- **Initial Hypothesis:** 按域难度排序的训练课程可进一步改善 Sample。
- **Origin:** P1/P6 组件设计。
- **Tests Performed:** P1-2 forward/reverse、P6 component/sensitivity arms、E5 schedules。
- **Supporting Evidence:** 少数描述性小正值；未达到稳定门槛。
- **Contradicting Evidence:** E006；P1-2 差异在噪声级，E5 未通过 GO。
- **Evolution:** 被当成潜在核心组件 → 对照不稳定 → 从主线移除。
- **Current Status:** FALSIFIED（已测 curriculum/schedule）。
- **Current Allowed Claim:** 只可报告这些具体 schedule 的阴性结果。
- **Claims That Should No Longer Be Made:** “难度次序已验证”或“curriculum 已胜过 static Sample”。

#### H009 — Adaptive calibration/EMA 能稳定胜过 Sample 且安全

- **Initial Hypothesis:** 在线估计贡献并使用 EMA 可减少 objective mismatch，同时保持所有域安全。
- **Origin:** E6 adaptive method design。
- **Tests Performed:** E6 Adaptive-NoEMA/Adaptive-EMA 对 Sample/Equal；E7 preregistered GO gate。
- **Supporting Evidence:** E6 某些 secondary metrics 为正，Adaptive-EMA 与 Equal 的差异大。
- **Contradicting Evidence:** E006：对 Sample 的 overall gain 不过 margin；Adaptive-EMA 的 Medium-domain safety gate 失败；E7 0 runs。
- **Evolution:** 方法候选 → performance/safety gate 未通过 → 禁止当成可冻结方法推广。
- **Current Status:** FALSIFIED（限 E6 测试门槛）。
- **Current Allowed Claim:** E6 在该协议下 STOP。
- **Claims That Should No Longer Be Made:** “adaptive calibration 已成为优于 Sample 的主方法”。

#### H010 — Equal/KuaiRand/tab1 的 shared-access 导致局部 target loss

- **Initial Hypothesis:** FULL 跨域 shared updates 是 Equal 下 tab1 target 表现差的重要条件因素。
- **Origin:** S2 的 Equal target observation。
- **Tests Performed:** S3 objective×access intervention；S4 controls；S5 history/current decomposition。
- **Supporting Evidence:** E011；S3 的 target rescue 与 interaction 4/4 同向。
- **Contradicting Evidence:** Sample arm 的差异近零；MovieLens/late checkpoint 与 non-target tradeoffs 限制外推。
- **Evolution:** 观察性 Equal loss → 局部 access intervention 支持因果影响 → 机制进一步定位到 history。
- **Current Status:** ACTIVE。
- **Current Allowed Claim:** 在 M3OE/KuaiRand natural/Equal/tab1/指定 selected 对照下，shared-access 干预会因果改变 target 结果。
- **Claims That Should No Longer Be Made:** “跨域梯度几何冲突已被证明是根因”或“此效应适用于所有域/模型”。

#### H011 — 纯 gradient geometry/conflict 是 S3 rescue 的机制

- **Initial Hypothesis:** target-only rescue 来自跨域梯度方向冲突。
- **Origin:** S3 access contrast 的机制解释。
- **Tests Performed:** S4 norm controls、S5 history/current split、S7-A probes、S7-B same-θ continuation、S8 effective update analysis。
- **Supporting Evidence:** E011 access effect；E023/E024 显示晚期 gradient utility 结构。
- **Contradicting Evidence:** E013 幅度控制不解释；E015 history 承载 Equal d1 rescue；E025 gradient 变化未改善短程 validation；E026/E027 无 selected best gain。
- **Evolution:** access effect 被误同义为 geometry mechanism → 分拆 current/history 与 effective update 后，纯几何因果解释被削弱。
- **Current Status:** WEAKENED。
- **Current Allowed Claim:** gradient structure 与 late MovieLens 现象相关，但不是已确立的独立性能根因。
- **Claims That Should No Longer Be Made:** “gradient conflict 已被证明”“负 U_k 足以导致性能损害”。

#### H012 — 仅匹配 raw gradient norm 或 applied-step norm 足以解释 rescue

- **Initial Hypothesis:** T 的收益只是梯度或更新幅度变小。
- **Origin:** S3/S4 的机制候选。
- **Tests Performed:** S4 N/U arms。
- **Supporting Evidence:** T 对 F 有大差异。
- **Contradicting Evidence:** E013 两类幅度控制均未复制 rescue。
- **Evolution:** 幅度候选 → 匹配控制失败 → 作为充分解释被排除。
- **Current Status:** FALSIFIED。
- **Current Allowed Claim:** 这两类 norm matching 不足以复现指定 rescue。
- **Claims That Should No Longer Be Made:** “幅度匹配解释了 S4 target rescue”。

#### H013 — Equal KuaiRand d1 rescue 跟随 persistent Adam history

- **Initial Hypothesis:** S4 中的差异可能依赖当前梯度方向、history 或两者。
- **Origin:** S4 norm controls 失败后的机制分解问题。
- **Tests Performed:** S5 F/T/HT/DH，四种 source policy。
- **Supporting Evidence:** E015：HT≈T，DH≈F；target rescue 约 96–99% 由 history carrier 承载。
- **Contradicting Evidence:** 15/16 moment gate，MovieLens S5ML 的 DH 非零且晚期改变。
- **Evolution:** 联合组成/历史候选 → KuaiRand Equal d1 下定位为 history-dominant → 限定为完整 optimizer carrier 与该配置。
- **Current Status:** ACTIVE。
- **Current Allowed Claim:** 在 KuaiRand natural/M3OE/Equal/d1/tab1 的 S5 条件下，persistent history source 跟随 target rescue。
- **Claims That Should No Longer Be Made:** “m 单独是原因”“v 单独是原因”“history mechanism 跨 objective 不变”。

