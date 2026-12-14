# 证据记录 E001–E078 · 2/9

#### E007 — P7 组件迁移结果受骨干实现范围限制

- **Observation:** MovieLens D=3 的 comp1−none 平均 AUC：MMoE +0.002978、PLE +0.005538、ShareBottom 适配 +0.004012；STAR 因复现差距过大而未纳入 comp1 transfer 结论。
- **Source Experiments:** EXP019。
- **Source Reports:** [`P7_generalization.md`](../shared/SOURCES.md#s015)。
- **Dataset / Objective / Model:** MovieLens；M3oE、MMoE、PLE、STAR、ShareBottom 本地适配；历史 objective。
- **Seeds:** 依子矩阵；ShareBottom 单独补跑 5 seeds × 2 arms。
- **Effect Direction / Magnitude:** 已测 MMoE/PLE/ShareBottom 均为小正值；STAR 不可比。
- **Robustness / Scope:** Weak for cross-model mechanism；适配结构、跑批窗口和复现状态不同。
- **Current Status:** TENTATIVE。
- **Current Interpretation:** 仅能报告已测移植条件的表现；不构成 S3–S6 shared-access/history mechanism 的跨模型复制。
- **Alternative Explanations:** 参数量、层适配、任务数 D/T、跑批窗口、objective、初始化。
- **Evidence Strength:** WEAK。

#### E008 — S0 没有支持 comp1 相对统一 EMA 的独特机制优势

- **Observation:** S0 comp1−sample Adam 的 macro AUC 差 +0.005307 ± 0.000523；comp1−validation-selected uniform EMA 为 −0.003033 ± 0.000815，3 个 rotation 平均后每个 seed 都是 uniform EMA 更好。
- **Source Experiments:** EXP020。
- **Source Reports:** [`stage_S0_analysis.md`](../shared/SOURCES.md#s016)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** MovieLens 强不均衡；Sample；M3OE。
- **Seeds:** 4，且每 seed 先平均 3 个角色轮换。
- **Effect Direction / Magnitude:** comp1 对 Adam 正；对可选 uniform EMA 负。
- **Robustness / Scope:** Strong within matched exposures and tested controls。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** 残余效应可复现，但被统一平滑对照覆盖；不能再称 domain-conditioned momentum 的独立收益已建立。
- **Alternative Explanations:** 平滑强度、选点准则、rotation aggregation、特定 MovieLens 配置。
- **Evidence Strength:** STRONG。

#### E009 — Sample joint training 在 S1 测试范围内未显示稳定实用 residual NT

- **Observation:** 192 个运行覆盖两个数据集、三个 backbone 和单域/联合设置；288 paired seed units 中，72 组汇总有 63 正、9 负，但 0/72 达到稳定 practical NT 门槛。最负候选约 −0.002923。
- **Source Experiments:** EXP021。
- **Source Reports:** [`stage_S1_analysis.md`](../shared/SOURCES.md#s018)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** MovieLens 与 KuaiRand；Sample；M3OE/MMoE/PLE。
- **Seeds:** 4 per configuration。
- **Effect Direction / Magnitude:** Overall joint−SD 有利；少数 per-cell 小负值低于预设 practical threshold。
- **Robustness / Scope:** Strong for the preregistered Sample + SD-reference matrix; not all objectives or ratios。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** 不支持把普遍 Sample residual NT 作为当前已确认问题；不证明每一 cell 或未测极端 ratio 均无损伤。
- **Alternative Explanations:** SD reference variance、backbone、dataset、cell/sample counts、selected/common checkpoint。
- **Evidence Strength:** STRONG。

#### E010 — S2 Equal 的局部 selected loss 与 Sample 的缓解均受目标/数据条件约束

- **Observation:** S2 Equal−SD 的 8/24 cell groups 达到 ≤−0.003，严格 gate 3/24；全部八组位于 Large role。KuaiRand tab1 click 为 −0.045006 ± 0.000602（4/4 seeds、5/5 common epochs）；MovieLens d2 rating>3 为 −0.018093 ± 0.004687（4/4）。Sample−SD 的 0/24 cell groups 达阈值。
- **Source Experiments:** EXP022。
- **Source Reports:** [`stage_S2_analysis.md`](../shared/SOURCES.md#s019)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural 与 MovieLens d2_large；Equal/Sample；M3OE。
- **Seeds:** 4。
- **Effect Direction / Magnitude:** Equal 下目标/角色依赖；Sample 的 selected threshold 结果近零或正。
- **Robustness / Scope:** Strong for the identified KuaiRand Equal/tab1 cell; medium for cross-dataset size-role generalization because MovieLens late/common views can change direction。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** 等权目标下有窄范围、可重复的 selected large-cell loss；不应改写成所有“大域受损”或“Equal 一概错误”。
- **Alternative Explanations:** Objective weights、dataset/target identity、基线、收敛和 checkpoint selection。
- **Evidence Strength:** STRONG。

#### E011 — S3 在 KuaiRand Equal/tab1 中识别 shared-access 对 target 的条件性影响

- **Observation:** TARGET_ONLY_SHARED−FULL 在 selected target 上 click/long_view AUC 分别 +0.038876 ± 0.003950 / +0.039576 ± 0.004107（4/4）；相应 interaction 为 +0.038579 / +0.039440（4/4）。Sample 下相同干预约 +0.0003/+0.0001。
- **Source Experiments:** EXP023。
- **Source Reports:** [`stage_S3_analysis.md`](../shared/SOURCES.md#s020)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural；Equal 与 Sample；M3OE；target=d1/tab1。
- **Seeds:** 4；8 个严格配对 blocks 覆盖两个数据集与两个 objective。
- **Effect Direction / Magnitude:** Equal 下 target rescue 大；Sample 下接近零。
- **Robustness / Scope:** Strong within KuaiRand/natural/M3OE/Equal/tab1 and selected endpoint。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** shared parameters 的跨域 update access 是该 Equal 条件 target 结果的重要因果因素；该对照本身不证明纯几何 gradient conflict。
- **Alternative Explanations:** 更新组成、objective coefficients、optimizer history、checkpoint differences、domain/task interaction。
- **Evidence Strength:** STRONG。

#### E012 — S3 MovieLens selected replication 有 late-training 与 non-target 例外

- **Observation:** MovieLens Equal selected target ages_35_45_50_56 的 access rescue 为 +0.019177（task0）/+0.014118（task1），4/4 同向；macro/non-target 指标不总是同向，后期训练有收敛例外。
- **Source Experiments:** EXP023。
- **Source Reports:** [`stage_S3_analysis.md`](../shared/SOURCES.md#s020)。
- **Dataset / Objective / Model:** MovieLens d2_large；Equal/Sample；M3OE。
- **Seeds:** 4。
- **Effect Direction / Magnitude:** selected target 正；non-target 有代价，common/final 方向依阶段。
- **Robustness / Scope:** Medium; one dataset and target, with later checkpoint counterexamples。
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** 该方向在 MovieLens selected 点也出现，但不足以升级为跨数据集、跨训练阶段的普遍安全收益。
- **Alternative Explanations:** checkpoint、过拟合、dataset-specific target/task、non-target aggregate choice。
- **Evidence Strength:** MEDIUM。

#### E013 — raw-gradient norm 与 applied-step norm 匹配都没有复现 S4 target rescue

- **Observation:** KuaiRand d1/tab1 中 N−F 两任务 AUC −0.004048/−0.004873（0/4 正）；U−F 为 −0.000587/−0.000942（2/4 正）；T−F 为 +0.038876/+0.039576（4/4 正，且 5/5 common epochs 为正）。
- **Source Experiments:** EXP024。
- **Source Reports:** [`stage_S4_analysis.md`](../shared/SOURCES.md#s021)、[`stage_S4_A2_review.md`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/reports/stage_S4_A2_review.md)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural；Equal；M3OE。
- **Seeds:** 4。
- **Effect Direction / Magnitude:** T rescue 稳定；两幅度控制未复现。
- **Robustness / Scope:** Strong; execution/control audits passed for the canonical A2 matrix。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** 匹配这两种幅度统计不足以解释 S4 的 rescue；梯度组成/方向与持久 history 的联合解释仍需按后续 S5 限定。
- **Alternative Explanations:** m/v history、梯度方向、每臂参数轨迹、objective-specific behavior。
- **Evidence Strength:** STRONG。

#### E014 — S4 non-target 代价与 d2 late gain 是 first-class trade-off

- **Observation:** T−F 在 KuaiRand d0 selected 两 task 约 −0.0314/−0.0321；d2 从 selected 混合方向转为 final +0.019810/+0.036160（4/4），且 LogLoss final 明显降低。
- **Source Experiments:** EXP024。
- **Source Reports:** [`stage_S4_analysis.md`](../shared/SOURCES.md#s021)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural；Equal；M3OE。
- **Seeds:** 4。
- **Effect Direction / Magnitude:** selected non-target damage; late d2 gain。
- **Robustness / Scope:** Medium; domain/task and checkpoint dependent; domain sizes were not experimentally changed here。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** target rescue 与全域表现并不等价；late d2 result cannot support a monotonic domain-size claim。
- **Alternative Explanations:** checkpoint selection、训练阶段、域身份、过拟合和 history effects。
- **Evidence Strength:** MEDIUM。

