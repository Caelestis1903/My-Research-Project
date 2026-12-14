# 冲突登记 · 3/3

#### C031 — v3 C局部AUC阳性 vs loss/J不一致与N17 N4未触发

- **A/B:** V7 C的early/mid局部gap attenuation屏幕AUC 4/4正，但第二阶段 LL/trainJ联合门不通过；N17 embedding/E10两路径 full 4/4正、绝对~+3e−5，方向/实用门失败。
- **Classification:** **LOCAL POSITIVE / LONG-TERM NECESSITY NOT TESTED**。复核明确非“C全无效”和非“C必要机制”，N4 NOT_TRIGGERED，未运行不是阴性结果；E038、E042。

#### C032 — same-J q方差差来自count vs N17 quota仍约2倍trace

- **A/B:** 按q改变域计数和每域梯度统计都可影响covariance；N2 fixed θ将域count固定后，ratio IID 2.009–2.584、quota 1.995–2.551，count项只有.001297%–.105936%。
- **Classification:** **COUNT-DOMINANT HYPOTHESIS FALSIFIED IN ANCHORS**；不能再声称这几锚主要来自count波动，但不能推出全部由shape而非trace或Adam history造成。quota的长期交互CI跨0；E041。

#### C033 — S5/S8 late optimizer rescue 与“新q算法有效”混淆

- **A/B:** Equal历史S5 target rescue具有特定history carrier；Sample S8 的late rescue不提高原F best；v3/N17 q路径早期也可影响AUC。
- **Classification:** **DIFFERENT OBJECTIVE / INTERVENTION / WINDOW**。Equal/S5 的 history rescue 保留为历史受控结果；Sample 下的采样候选维持 NO_GO。两组实验分别限制历史更新与采样干预的适用范围。见 E015–E027、E038–E043。

#### C034 — N17 Adam bootstrap区间负 vs 预定t/符号Holm主准则未确认

- **A/B:** 8seed KR Adam selected: bootstrap95 [−0.010924,−0.000367] 排0，但t95 [−0.012006,+0.001600]跨0、预定Holm p=.171875。
- **Classification:** **INFERENCE PROCEDURE DIFFERENCE, NOT DATA CONTRADICTION**。两种区间如实记录，不能事后择一有利方法将主终点改写成“确认”；E039。

**整体说明：** 分支结束时“完成全部触发训练”和“独立因果机制已识别”是两个不同命题；53问题中大量 BOUNDARY / NOT_IDENTIFIABLE / INCONCLUSIVE 正是研究剩余空间，不能用发布完成状态自动关闭。完整对照请转[问题去向](../shared/SOURCES.md#s083)。


#### 2026-10-20—2026-10-26 新增跨轮冲突与解释（C035–C042）

#### C035 — “旧MovieLens即自然人口” vs 全自然/人工比例审计
- **A/B:** 早期多个suite=natural或固定ML结果实际使用人工187500行（34500/3000/150000）；新自然800167行（155949/318599/325619）；N19/CM19的人工子集并未因文件名natural变成自然完整训练。
- **Classification:** **DATA POPULATION IDENTITY CORRECTION**；结果仍有效于旧设置，新自然selected/late部分反向，但改变了N、支持和时钟，不能仅归于比例。E048–E049。

#### C036 — 自然S5/S6 selected不复制旧救援 vs 自然final仍有改善
- **A/B:** 旧人工配置中的Equal/Sample target rescue在选点下曾有正结果；自然matchedN/full有选点反向或缩弱，又在部分full末态改善。
- **Classification:** **POPULATION + TIME + METRIC SCOPE**。同名HT/DH不代表同初始化/更新数；晚期少恶化不推出最佳模型较优。自然扩展仍PARTIAL。E049。

#### C037 — CM19路径中和预测完全不变 vs 局部AdamW/正则修复后有响应
- **A/B:** KR fixed选点输入乘性调制24/24数值中性；同步消除两个factor的耦合L2或局部AdamW使响应恢复，独立STAR等并未同样中性。
- **Classification:** **SPECIFIC PATH/OPTIMIZER CONDITION, NOT UNIVERSAL DEATH**。即时数值贡献、重训必要性、最终性能不同。E046–E047。

#### C038 — 数据生成D获正收益 vs 固定权重Dconst01同样正收益
- **A/B:** ML D−B test AUC +0.006303（4/4）而Dconst01−B +0.005676（4/4）；D的observed权重接近0.1。Dconst01对D尚未证实非劣。
- **Classification:** **SUITE EFFECT VS DYNAMIC SAMPLE WEIGHT NECESSITY**。可认D套件正结果，不能归功动态样本区分或单独噪声；还需固定0.1无增强对照。E050–E051。

#### C039 — 首轮G−D含多种变化 vs 匹配计算路径G−Gtau0负向
- **A/B:** KR G−D macro AUC −0.003302（2正2负、区间跨0），G−Gtau0 −0.006484（4/4负，区间仍跨0），Gtau0−D +0.003182（4/4正）；G早期validation加速而selected test较弱。
- **Classification:** **DIFFERENT GRADIENT IMPLEMENTATION + EPOCH/ROLE/AGGREGATION**，不是“梯度调幅有时万能有时必坏”的同条件冲突。E052。

#### C040 — 10-24权限策略/10-25 RHD晚期改善 vs 合法selected未领先
- **A/B:** I1_PERM selected test宏AUC不胜RW；RHD正式HB−BASE selected LL +0.00074075、e50 −0.00875428，且所有方法e50比自己的合法selected差。
- **Classification:** **SELECTED PRIMARY VS LATE RELATIVE RISK**。不能用晚期风险减损宣称最佳已选模型提升。E053–E055。

#### C041 — LPS有foreign可读性 vs DFD形成收益弱于简单读法
- **A/B:** LPS部分来源内容关闭后变差；DFD ML P1对CONST有利，但完整P2输H_DIRECT/ETA_DIRECT和GEOM等；KR P1没有进入形成。
- **Classification:** **ACCESSIBLE SOURCE CONTENT VS NECESSARY SOURCE FUNCTION FORMATION**。普通读取有用不证明原型、meta权重、跨域μ外推有效；局部失败不否定来源可读性。E056–E057。

#### C042 — “实验方案/发布完成” vs 实际NO_START与机制工件缺项
- **A/B:** NEXT-v2核心48完成但正式0 NO_START；v3有实际50epoch；DFD P3/P4因门未触发、184导出和12推理已完成但外层η/μ分组漏导出；RCF只有实施设计、无新训练。
- **Classification:** **EXECUTION STATUS / ARTIFACT AVAILABILITY**。按各阶段收据记录完成、未启动与缺失工件。RCF 在该历史截面为设计，后续实测见 EXP081。E054–E057。

**修订原则：** “小域=困难域”始终不是研究者认可的先验；共享数值失活、来源可读、形成器有用和共享可提升泛化分别是不同问题。若没有同人口/同参数/同指标的直接对照，保留竞争解释而不强行判某一机制为根因。

#### 2026-10-27—2026-11-02 新增跨分支/指标分歧 C043–C051

#### C043 — Relation-Basis在ML的弱LL改进与AUC一致受损
- **A/B:** LOWRANK−TARGET_ONLY的历史E宏AUC ML−0.000623（4/4负）、LL−0.000715（3/4改善且区间跨0）；KR AUC/LL均不利。
- **Classification:** **METRIC TRADEOFF, NOT PROOF OF UNIQUE METHOD VALUE**；保存局部损失信号，不覆写排序阴性及版本STOP。E058。

#### C044 — BASP-A部分固定来源读取有依赖，动态原型政策却未晋级
- **A/B:** 部分读取对固定源内容的替换会引起评价变化，但CG的留出μ不胜常量、NULL占优，Q/E不稳定胜目标匹配。
- **Classification:** **READ DEPENDENCE ≠ NEED TO FORM PROTOTYPES ≠ DEPLOYED BENEFIT**。E059 记录的既有发现是固定来源内容可读。

#### C045 — GA31缩放产生selected收益与普通L2形成近似参照并存
- **A/B:** ML c=.1对c=1无增强test selected AUC+0.003473；后续普通L2校准在ML的validation排序接近缩放参照、test AUC细微反号。
- **Classification:** **DIFFERENT CONTROLS/OPTIMIZER PARAMETERIZATION**；缩放现象成立，但不能被单独归因动态样本specificity或纯LR变化。E061–E062。

#### C046 — ANTI2降低方差/相对普通基线部分提高，但不胜同K IID2
- **A/B:** KR ANTI2−B-KR selected test宏AUC+0.001202（4/5）；ANTI2−IID2−0.001237；validation/最差格保护不支持整体晋级。
- **Classification:** **BASELINE DEPENDENCE & MECHANISM/UTILITY SEPARATION**；既不删除方差下降事实，也不晋级当前方法。E063。

#### C047 — 非反馈EMA有稳定选点AUC收益却可带来ML LogLoss代价
- **A/B:** ML无增强EMA−online AUC+0.004399（5/5）、LL+0.007800（4/5恶化）；调参后AUC+0.003849（5/5）、LL+0.001249（4/5恶化）。
- **Classification:** **AUC RANKING VS PROBABILITY LOSS / TRAINING CONFIGURATION**；允许确认排序有效，不推断LL或改动Adam一阶动量有益。E064。

#### C048 — KR Gaussian+EMA宏LL改善而大流量域AUC受损
- **A/B:** AIGM01 Gaussian相对无增强EMA test宏LL−0.001664（5/5）、宏AUC+0.001476（3/5）；d1/task0与task1 AUC−0.004654/−0.004929，pooled/traffic AUC下降。
- **Classification:** **TASK/CELL BENEFIT DISTRIBUTION AND METRIC AGGREGATION**；不能拿一项宏均值掩盖受损目标。E066。

#### C049 — GATS B2开发通过与确认衰减、test近零同时成立
- **A/B:** KR B2−A1开发validation宏AUC+0.008184（2/2），确认n=3 +0.000640（2/3），统一test五seed+0.000005（3/5）。部分目标任务的验证正值在test反向。
- **Classification:** **DEVELOPMENT/CONFIRMATION/TEST ESTIMAND DIFFERENCE**；开发阳性是真实观察，但新方法晋级的整体证据已不足。E067。

#### C050 — EMA02V2 F1的ML微小test收益与validation反向
- **A/B:** F1−A0+EMA test AUC+0.000359（2/2），validation均值−0.000424，低于+0.001实用门；KR总体又是另一方向。
- **Classification:** **WEAK, WINDOW/SEED-CONDITIONAL TEST SIGNAL**；不因2/2符号正重新打开全预算。E069。

#### C051 — 同一个TG方法在selected/E50的ML排序结论不同
- **A/B:** ML TG−A0+EMA selected test宏AUC−0.002418（0/2正），共同E50却+0.000376（2/2）；KR selected和E50仍退化。
- **Classification:** **CHECKPOINT SPECIFICITY**；不能用E50后期小幅正值替换冻结selected主裁定，不否认阶段性现象。E069。

#### C052 — 训练面板Fast−Slow方向持续性 vs 验证侧动作价值接近零
- **A/B:** 11/09 A0中KR-G训练面板P_A→P_B方向一致率0.96，验证侧0.60；C_persist的P_B和验证ΔAUC均负，C_carry虽有面板正值但相对统一Fast的验证增量约0。
- **Classification:** **TRAINING-PANEL PERSISTENCE ≠ FUTURE VALIDATION ACTION VALUE**；A0没有新训练/Test，不称完整模型失败。E070。

#### C053 — PUB候选相对同α G控制大幅改善 vs 相对正常A/F没有收益
- **A/B:** P0/P1/P2相对A均未过门；G控制本身E50宏AUC接近0.5，使C−G差值偏离正常算法对照。
- **Classification:** **CONTROL DEGENERATION / COMPARATOR IDENTITY**；保留更新空间相对G的差值，但不将其当作正式算法收益。E071。

#### C054 — current-preconditioned单步局部正向 vs 六轮真实反馈使F下降
- **A/B:** 同状态同范数单步干预约+0.00032至+0.00041 AUC；11/11 A_MATCH六轮反馈在ML/KR均使F受损。
- **Classification:** **ONE-STEP INTERVENTION ≠ CLOSED-LOOP TRAINING EFFECT**；单步局部机制和长期递推必须分开评价。E074、E076。

#### C055 — MovieLens两态B验证AUC增量 vs Test新增AUC接近零
- **A/B:** ML Clean两态B验证ΔAUC +0.00040544，Test相对F仅+0.00003113且区间跨0；Gaussian验证增量+0.00023892，Test +0.00009666且区间跨0。LogLoss Test两组均稳定下降。
- **Classification:** **VALIDATION RANKING GAIN / TEST RANKING GAIN / LOGLOSS ARE DISTINCT ESTIMANDS**；保留LL收益，不把它包装为AUC增量或校准证据。E077。

#### C056 — KuaiRand B_SHARED验证候选 vs Test未复现及最强发表基线未通过
- **A/B:** B_SHARED验证有正均值，但Test相对F为Clean−0.00013886、Gaussian−0.00169040；相对HyperGate/AutoIFS未过正式AUC门。另一个H277两态读出Test有+0.00069911诊断信号。
- **Classification:** **CANDIDATE SELECTION / FROZEN TEST / BASELINE IDENTITY**；B_SHARED与B_H277不是同一读出，不能混为一个结果。E077。

#### C057 — LogLoss稳定改善 vs AUC没有新增排序增量
- **A/B:** ML两态B的Test LogLoss两条件均五seed改善且区间低于0，但AUC增量区间跨0。
- **Classification:** **PROBABILITY LOSS VS RANKING**；没有直接校准诊断，不将LogLoss改善解释为已证明校准。E077。

**最新判断原则：****最新判断原则：** 相同数据/目标/算法/选点/评价人口的可比性优先；真实相反的metric和阶段效应必须并列，不将不一致机械判成研究失败，也不把历史反例反复包装成新问题。

