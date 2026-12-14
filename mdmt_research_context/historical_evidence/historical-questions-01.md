# 历史问题及决策边界 · 1/2

## 历史问题及决策边界

[该记录历史版本](../shared/SOURCES.md#s091)

> **2026-11-15 最新结论：** 历史问题保留原始提出范围；已按11/09–11/11证据更新OQ029、OQ030、OQ033、OQ036，并新增OQ037。最新研究决策见[Global Summary](../shared/SOURCES.md#s085)。不把未触发阶段当作阴性，也不重复同seed验证。

> **2026-10-26问题更新：** OQ001–OQ020继续保留为各自提出日期的问句，不以“没有触发实验”自动关闭。新增OQ021–OQ028重点从“反复做一个老解释的防御性否定”转向**辨别真实样本收益、来源可用增量、读写不同利益与局部功能必要性**；当前研究决策见[跨阶段总报告](../shared/SOURCES.md#s087)。最新RCF仍为设计，所有问题没有预设阳性结论。



> **更新于 2026-10-18：** OQ001–OQ010 保留 10-09 原始提问，不因新实验“未触发”而直接关闭。下表是最新去向；新增 OQ011–OQ020 仅登记真正需要新的可区分反事实/证据的研究问题。详细保留 Q1–Q53 的**历史状态与最终限度**：[跨分支问题JSON](../shared/SOURCES.md#s083)。多轮证据与反例：[综合报告](../shared/SOURCES.md#s088)。

| 旧问题 | 10-18 状态 | 已缩窄/仍缺的证据 |
| --- | --- | --- |
| OQ001 Sample极端自然比例的minority selected gap | OPEN | 固定mask、别名复制不等于独立新真实样本；未得极端自然比例可推广结果 |
| OQ002 domain size独立因果 | CLOSED_BY_RESEARCH_BOUNDARY | **小域不是困难域**是固定研究边界；域大小不得作为困难度代理，不设计相关验证/否定实验。历史N2结果仅保留原始记录，不作为该边界的证据。 |
| OQ003 Equal/S5 history m/v具体承载 | OPEN / HISTORICAL_LINEAGE_MISSING | 新Sample q影子状态不是原Equal S5同θ谱系 |
| OQ004 Equal access/history跨backbone与target | OPEN | 后续多数是同目标q干预，非原access对照的普适复现 |
| OQ005 ML late DH的过拟合与optimizer-policy归因 | BOUNDARY / MEDIATION_OPEN | S8 late rescue不提高原best；N17阶段反例不能识别原DH中介 |
| OQ006 Domain×Task gradient结构跨设置 | PARTIAL / OPEN | 固定θ谱及block有结果，缺跨设置性能因果机制 |
| OQ007 split/label/population shift与objective | ARITHMETIC_RESOLVED / CAUSAL_OPEN | 同预测宏/加权AUC反号可分解，域内shift与目标差的因果不可分 |
| OQ008 S5-ML partial replication的调节来源 | OPEN | ML/KR同时改变任务/预算/支持/模型人口 |
| OQ009 KR S6-R2 selected validation/test反转 | UNRESOLVED / B1_NONEXACT | B1新谱系没有稳定复制，但旧精确状态缺失，不能判旧观察错误 |
| OQ010 S6-R2 swaps collapse与共享分区来源 | OPEN | 后来的局部C不是原intact DH历史参数分量因果 |


本清单只保留已有实验没有回答的问题。每条说明需要什么证据类型；不提出具体算法或下一阶段实验方案。

#### OQ001 — Sample 在更极端域比例下是否存在 selected minority-domain performance gap？

- **Scientific Question:** 在已测 Sample 自然比例未见 practical NT 后，更极端 ratio 是否仍保持 selected joint-vs-single/oracle 表现，尤其是少数域单元？
- **Why Unresolved:** S1/S2/S6 覆盖的是指定自然域结构；目前未有该问题所需的 extreme-ratio selected comparison。E009 不能证明未测 ratio 结果。
- **Relevant Evidence IDs:** E009、E018、E019、E027。
- **Competing Explanations:** 可能不存在可观测 gap；可能随 ratio、域身份、目标权重、sample diversity、checkpoint 或训练 exposure 改变。
- **Evidence That Would Resolve It:** 在明确对齐的 selected checkpoint、per-domain/task AUC 与 LogLoss、同 seed joint/reference comparison 下，重复观察不同 imbalance ratios 的 gap 大小与方向。

#### OQ002 — 域大小与困难度的关系不作为研究假设

- **Status:** CLOSED_BY_RESEARCH_BOUNDARY。
- **固定边界：** 小域不是困难域。不得把域大小、样本量或域人口标签当作困难度代理；不得设计、执行或解释实验来证明或否定这一判断。
- **可区分的其他变量：** 若某个算法问题确实需要，可单独研究正例稀疏、训练曝光、标签支持或数据覆盖等直接可观测量；必须明确其独立定义和作用路径，不将其重命名为“域难度”，也不将结果用于挑战上述边界。
- **处理规则：** 本条不再列入开放实验清单；历史OQ002相关实验只保留其原始实验事实，不作为该固定边界的证据。

#### OQ003 — Equal KuaiRand d1 的 persistent-history effect 具体由哪些状态部分承载？

- **Scientific Question:** S5 识别到的整体 Adam history carrier 中，m、v、step/bias-correction 与 history-induced parameter path 各自贡献多少？
- **Why Unresolved:** S5 只操纵完整 history source；Moment gate 15/16；S6 Sample Phase B 的 KuaiRand M1 gate 未通过。
- **Relevant Evidence IDs:** E015、E016、E019、E021。
- **Competing Explanations:** signed m history、v preconditioning、effective step count、weight decay at arm-specific θ、trajectory divergence。
- **Evidence That Would Resolve It:** 经过独立 validity review 的状态分量干预证据，并保留同一配置下的 realized states、参数路径和完整指标；不能从当前 H×C contrast 直接断言状态子成分。

#### OQ004 — Equal 下的 access/history effect 能否跨 backbone、目标域和数据集复现？

- **Scientific Question:** S3/S5 的窄条件效应是否会在不同 backbone、非最大 target、小域 target 或其他 domain structure 上保持方向与代价？
- **Why Unresolved:** S3–S6 主机制矩阵以 M3OE 为主；P7 是组件迁移而不是相同 mechanism test；S5ML 只部分复制 Pattern A。
- **Relevant Evidence IDs:** E011、E017、E021、E023、E027。
- **Competing Explanations:** objective × dataset × target × task interaction、imbalance severity、architecture sharing structure。
- **Evidence That Would Resolve It:** 使用同一 intervention definitions、seed pairing、checkpoint/metric protocol 的独立复制，同时对目标与非目标结果进行同等检查。

#### OQ005 — MovieLens late DH gain 中普通 overfitting 与 optimizer-policy 贡献各占多少？

- **Scientific Question:** full-state continuation 中看到的 late macro rescue 有多少是 F reference 过拟合导致的“少恶化”，有多少是可泛化的 optimizer-policy effect？
- **Why Unresolved:** S8 显示 selected-anchor null、late macro rescue seed-skewed，且不超过原 F best；它没有将所有 overfit/regularization 路径分开。
- **Relevant Evidence IDs:** E020、E022、E026、E027。
- **Competing Explanations:** ordinary overtraining、implicit step-size regularization、checkpoint timing、non-target contribution、seed variance。
- **Evidence That Would Resolve It:** 在预先明确正常 selected 与 overfit anchors 的比较中，完整状态和相同 batch continuation 下，对照 late/selected best、target/non-target、AUC/LogLoss 和多个 seeds 的共同轨迹。

#### OQ006 — Domain×Task gradient structures 的跨设置稳定范围

- **Scientific Question:** Domain-organized cosine pattern、harmful source-target pairs 与 U_k 条件性结果是否跨模型、数据集、域分布和训练阶段存在？
- **Why Unresolved:** S7 只探测两个数据集与一个 M3OE 配置；KuaiRand 的 negative-U counterexample 和 MovieLens overfit pattern 显示效应依赖阶段。
- **Relevant Evidence IDs:** E023–E025。
- **Competing Explanations:** Domain structure、task interaction、norm scale、Adam preconditioning、overfitting、module reachability。
- **Evidence That Would Resolve It:** 在多个独立 backbone/dataset 配置中重复相同的 Domain×Task probe、报告绝对 norm 与方向量，并对性能观测做独立验证。

#### OQ007 — E4 的 train-test mixture / label shift 与 objective effect 如何区分？

- **Scientific Question:** KuaiRand 的训练与测试域占比、label prior 变化能解释多少 Equal/Sample 下的 residual differences？
- **Why Unresolved:** E4 审计测得 mixture TV 与 d1 click prior 的变化，但实验未独立操纵该 shift 与 loss objective。
- **Relevant Evidence IDs:** E004、E021。
- **Competing Explanations:** objective coefficient、sampling/exposure、temporal split distribution shift、domain/task difficulty。
- **Evidence That Would Resolve It:** 同一 objective 对照下可追踪的 split/mixture variation，且训练与测试统计同表报告。

#### OQ008 — S5-ML 的 history-dominant partial replication 是数据结构还是训练阶段造成？

- **Scientific Question:** S5-ML 中 DH 的 selected/late contribution 与 T rescue 衰减，主要由温和域比例、target/task 结构还是 late overfit 引起？
- **Why Unresolved:** KuaiRand 与 MovieLens 同时改变数据集、域比例、domain identity 与收敛轨迹。
- **Relevant Evidence IDs:** E015–E017、E020。
- **Competing Explanations:** imbalance severity、target identity、task difficulty、checkpoint timing、overfit、Adam history/current interaction。
- **Evidence That Would Resolve It:** 在独立变化这些因素的受控复制中，保留 selected/common/final 与 per-cell 视图；不从两个自然数据集差异反推原因。

#### OQ009 — KuaiRand S6-R2 selected-checkpoint 的 validation/test 反转及其跨数据集范围

- **Scientific Question:** 为什么同一组 KuaiRand R0-selected checkpoints 的 DH−F non-target AUC 在 validation 上为负、在 test 上为正；该差异是否能在精确的替代 selection rules 和其他 dataset 上复现？
- **Why Unresolved:** E029 显示 validation ΔN = −0.0039、test ΔN = +0.0068；canonical selected epochs 不在完整 test checkpoint grid，test-layer cross-epoch decomposition 不可得。R1/R3/R4 的正向对照来自 A-grid sensitivity；精确重选 test 仅 R4 有 1/4 seed。MovieLens 的 selected test result 近零，KuaiRand seed2025 也近零。
- **Relevant Evidence IDs:** E028–E030。
- **Competing Explanations:** validation/test metric-layer difference、checkpoint timing、selection-rule sensitivity、dataset/target difference、seed variation。
- **Evidence That Would Resolve It:** 在精确 selected checkpoints 上同时具备 paired validation/test per-cell 指标与同 epoch trajectory 视图，并在多个 seeds 和数据设置下核对方向；现有证据不足以从指标反转指定单一机制。

#### OQ010 — S6-R2 parameter-swap collapse 能否定位 DH selected-test gain 的来源？

- **Scientific Question:** 在 shared/architecture/private manifest partition 下，DH 的 test-side selected gain 是否能被分配到某一参数分区，还是只能观察到跨分区不可组合？
- **Why Unresolved:** E032 显示 C/D hybrids 在四 seeds 均明显退化，不能定位 intact DH gain；seed2025 的 ΔN 分母近零，retention ratio 不可解释。现有检查只覆盖 KuaiRand、M3OE 和一种 parameter partition。
- **Relevant Evidence IDs:** E032。
- **Competing Explanations:** 跨分区 co-adaptation、partition boundary 定义、单 seed near-zero denominator；这些解释目前不能区分。
- **Evidence That Would Resolve It:** 对候选参数/功能分区提供独立完整性验证，并同时保留 intact parent 与 hybrid 的 seed-level validation/test outputs；不从当前失败 swaps 断言增益由某一分区产生。


---

#### 2026-10-18 新增/进一步明确的待辨别问题

#### OQ011 — Adam同θ瞬时平均应用更新差是否真实存在，且历史是否必要？

- **Current evidence:** 新 N17 Q51 的Adam原生与固定滞后分母局部对照已执行；观测差/MC误差量级不足，未能确定总体均值偏移。v2无动量SGD反例已否定“所有q差都须Adam”的通用必要性。
- **Unresolved:** 在相同θ/m/v/step的正常可达状态，是否存在非零平均更新差，以及该**局部映射**是否为长期selected性能的必要中介？与旧Equal/S5分开追踪。
- **Minimal discriminating evidence:** 预注册足够精度、相同状态、同一目标和固定梯度bank的直接更新对照；仅在局部差存在且具性能连接时进一步做正常训练干预。不要再跑一般Adam公式验证。
- **Links:** Q4、Q23、Q51；E036、E038、E041。

#### OQ012 — C共享路径的独立长期必要性与健康收益是否存在？

- **Current evidence:** v3局部C AUC筛查有阳性但loss/J联合门失败；N17独立embedding/E10 full约+3e−5、4/4方向同号，实际阈值和方向门失败，N4没触发。
- **Unresolved:** 能否在容量/init/预算匹配下，独立操纵C-sharing实现稳定真实selected收益、AUC/LL同向及六cell保护；还是只有局部可达性/冗余修饰？
- **Minimal discriminating evidence:** 仅在提出新的长期唯一中介主张时，提前定义完整 C-private/shared反事实及模型健康门；不能将N4未运行等同阴性。
- **Links:** Q6、Q22、Q29、Q42、Q46、Q50；E038、E042。

#### OQ013 — exposure / repetition / coverage / order 的可识别部分是什么？

- **Current evidence:** v3 WR/PERM/ORDER与N17 quota实施多项控制；固定E,N下R=E−U、E>N无法在保持配额同时无重复；ORDER同时移动短尾batch。
- **Unresolved:** 哪些高阶矩、域内支持与时间顺序可真正独立干预？不能从相互代数绑定的统计量回归推因果。
- **Minimal discriminating evidence:** 明确先检验可构造性，若不可独立操作则报告结构不可识别、不要做更多同一矩阵的防御性统计；若新干预可行，固定目标、总预算与外部选点并区分尾batch时钟。
- **Links:** Q5、Q18–Q20、Q37–Q38、Q49。

#### OQ014 — 协方差各向异性/shape 是否是独立于 scalar trace 的必要性能机制？

- **Current evidence:** v3完整冻结谱、所选坐标trace与完整C反号；N17 quota将 count 主要解释从固定点中排除，但同时改依赖/高阶矩。
- **Unresolved:** shape优于trace是否仅为描述性预测，还是具有独立、可重复的训练性能作用？
- **Minimal discriminating evidence:** 先确定能否构造同均值同trace而shape不同、同θ可达的估计器对照；不能仅将更复杂谱图当作因果证据。
- **Links:** Q21、Q42、Q49、Q51；E034、E041。

#### OQ015 — ML晚期 own-LR 反号是 q 效应，还是LR/进度与selection联合作用？

- **Current evidence:** N17固定subset、8优化seed下 own selected Δ−0.010875 但E100 +0.021145（八正），SN lr=.001、SB lr=.0003；非劣下界未达标准。
- **Unresolved:** 在**同一LR和相同步数**下 E100正向是否保留？是否改善绝对SN、SB及每cell AUC/LL并具可部署的保护？
- **Minimal discriminating evidence:** 下一轮先冻结ML同一人口、q×LR(.0003,.001)完整2×2、独立seed、固定外部计算预算与validation选择和指标；若固定LR对照不保留，优先LR/阶段解释；若保留才谈新机制。
- **Links:** Q17、Q41、Q48；E040。

