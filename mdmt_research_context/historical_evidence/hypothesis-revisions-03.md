# 历史假设及修订 · 3/3

#### H026 — Balanced总是降噪并可普遍提高Sample宏AUC
- **Evidence:** 固定θ完整C/投影坐标trace比可反号；Stage2D Sample SB−SN selected −0.010406、nonharm失败；N17主宏未确认但无一致候选改善。
- **Current Status:** **FALSIFIED**（“总是/普遍”陈述及已测候选）。
- **Allowed Claim:** 对特定α/θ/块/q可缩小某个方差量；不等于全模型或选点性能收益。E034–E035、E039。

#### H027 — 同目标Balanced在任意optimizer、LR、阶段均普遍损害AUC
- **Evidence:** v2/v3部分配置负向；N17 KR SGD selected +0.000837（宽CI）；v3 calSGD共同早期可正；N17 ML own E100 +0.021145（同时改LR）而selected负向。
- **Current Status:** **FALSIFIED**（“所有/任何”普遍量词）。
- **Allowed Claim:** 在精确给定的某些KR配置/早期预算存在可重复负效应；不能将 own-LR 跨LR正值当纯q有益证明。E037、E039–E040。

#### H028 — 随机域计数波动主导SB与SN的固定θ梯度协方差差异
- **Evidence:** N17固定quota后SB/SN全部trace仍2.0–2.6左右；计数分量仅0.001297%–0.105936%。
- **Current Status:** **FALSIFIED**（所测16个固定θ锚的“主导”陈述）。
- **Allowed Claim:** 域内分布、批内高阶矩与依赖可能更重要；不能外推到所有theta、真实support N或唯一长期selected机制。E041。

#### H029 — Covariance shape/anisotropy 而不是scalar trace是唯一性能中介
- **Evidence:** 固定θ谱、块间trace方向与rank差已测；没有“同均值同trace、仅shape不同”的正式训练因果干预。
- **Current Status:** **OPEN**。
- **Allowed Claim:** 各向异性是具体可测的候选解释，不可声称优于trace已证实，更不能根据更多派生图表自动判定必要性。E034、E038、E041。

#### H030 — 共享C是Sample q效应的长期、唯一、可实用利用中介
- **Evidence:** v3局部C AUC屏幕阳性但loss/J联合门未过；N17局部independent full效果约3e−5且绝对实际界/方向门未过，N4未触发。
- **Current Status:** **OPEN**（长期必要性）；“局部完全无效”同样已被限定。
- **Allowed Claim:** 给定状态可能有小的C路径作用，尚非容量/预算匹配长期模型收益证据。E038、E042。

#### H031 — Checkpoint selection 或后期过拟合单独足以解释所有 q差
- **Evidence:** v2/v3/N17的共同早期固定轮/AULC已有负向（KR Adam N17 AULC1..20 −0.007480、8/8负）；v3同epoch仍可不同。ML own E100与selected反号。
- **Current Status:** **FALSIFIED**（“所有差异只因选点/晚期”的强版本）。
- **Allowed Claim:** 选点、预算、overfitting仍可显著修饰方向，不能说它们完全无关。E033、E037、E040。

#### H032 — 单一总体AUC符号对评价权重或部署人口不敏感
- **Evidence:** 历史calAdam E50相同预测 macro −0.009074、train-p +0.001016、test-p +0.003108；N17 ML own macro−0.010875、train-p +0.000744、test-p −0.013586。
- **Current Status:** **FALSIFIED**（该强版本）。
- **Allowed Claim:** 必须冻结主评价函数；cell加权AUC≠pooled AUC，两个任务和六cell不应视独立seed。E040。

**当前研究立场。** 分别记录域规模与困难度，用受控对照检验动量和课程学习。新假设针对既有 MDMT 方法的具体前提、迁移边界或未解问题，并提前设定足以改变研究决策的观测。


#### 2026-10-26 假设演化续记 H033–H040

#### H033 — 10-15之后MovieLens的“natural”就是未做人为域角色抽样
- **Tests:** 自然ML数据谱系、固定subset_seed2022、原始配置与base-train ID/行数审计。
- **Current Status:** **FALSIFIED（强人口等同命题）**。
- **Allowed Claim:** 旧187500人工subset与新800167自然训练都合法，但协议不同；真实比例、N和样本覆盖混杂。E048–E049。

#### H034 — D收益必须由持续区分样本的dynamic specificity引起
- **Tests:** 10-21 D权重下界探针，Dconst01固定0.1并保留复制/噪声的多seed对照。
- **Current Status:** **FALSIFIED AS NECESSARY FOR SUITE VERSUS B; OPEN FOR D'S INDEPENDENT MARGINAL GAIN**。
- **Allowed Claim:** ML D和Dconst01均胜B，但不能证明固定权重与D性能等效；权重/噪声/复制/总尺度仍需严格匹配。E050–E051。

#### H035 — 当前τ=0.5梯度范数调幅可稳定提高最佳宏AUC
- **Tests:** G与相同逐格求导、累加、zero tensor赋值的Gtau0。
- **Current Status:** **FALSIFIED IN TESTED CONFIGURATION**（ML差−0.003466，KR−0.006484，四seed方向均负，KR区间跨0）。
- **Allowed Claim:** KR早期训练可加速，且部分域或pooled指标方向不同；不否定所有梯度调幅机制。E052。

#### H036 — 所有MDMT共享/条件调制参数最终都会像KR fixed输入乘性路径一样失活
- **Tests:** CM19固定路径中和对照、STAR/PEPNet/HAMUR及MMoE/PLE跨架构实际干预。
- **Current Status:** **FALSIFIED（跨结构普遍性）**。
- **Allowed Claim:** KR fixed的输入乘性路径确有数值弱化/失活；只有特定路径、任务和实现范围内可主张。E046。

#### H037 — 修复数值调制失活本身足以稳定改善selected模型性能
- **Tests:** CM19双factor耦合正则/局部AdamW/旁路与从头重训，相对强对照检查selected AUC/LL。
- **Current Status:** **WEAKENED / NOT ESTABLISHED AS A METHOD**。
- **Allowed Claim:** 有效更新和路径响应能被改动，但selected收益不普遍；读取、训练后贡献、从头训练必要性需分别判断。E047。

#### H038 — RHD末轮少恶化/来源可读就证明当前动态控制或来源形成器优于简单方法
- **Tests:** 10-24 I1 selected、10-25 v2门控与v3 RHD/LPS、10-26 DFD强直接对照。
- **Current Status:** **FALSIFIED AS A GENERAL CLAIM ABOUT ALREADY-DEMONSTRATED FULL METHODS**。
- **Allowed Claim:** 特定RHD late-risk减损、foreign read和ML需求读益仍保留；各版本主指标及方法独有形成尚未成立。E053–E057。

#### H039 — 能预测群体共享需求，就已经证明需要训练多个来源函数
- **Tests:** DFD-v4 ML P1/完整ML P2的UNIFORM/GEOM/SHUFFLE及H_DIRECT/ETA_DIRECT对照，KR P1未过。
- **Current Status:** **WEAKENED; SOURCE FUNCTION FORMATION NECESSITY NOT ESTABLISHED**。
- **Allowed Claim:** 需求条件预测可与常量区别，函数形成增量必须在固定可达读取范围与强目标拟合下另证。E056–E057。

#### H040 — 目标群体剩余风险指导受约束来源后继函数可以增加独立可读知识
- **Origin:** 10-26 RCF-v1研究修订；保留多原型收益驱动局部共享问题并纠正DFD固定μ外推与同标签正权BCE形成的不足。
- **Current Status:** **OPEN / DESIGN_ONLY**（未训练）。
- **Allowed Claim:** 是有明确对照和预算的待验新假设；只有超过固定来源读、直接目标头、目标专有/统一微调、单宽后继等控制，才能谈新方法贡献。[RCF-v1](../shared/SOURCES.md#s095)。

**历史记述与研究立场：** 研究者一直区分“小域”和“困难域”，并非提出后才被迫否定。按强参照下的增量裁定具体版本。NO_GO 后仅在设计更改可辨别新增作用时重开。

#### 2026-11-02 新增已检验主张/候选解释状态 H041–H047

**说明：** H编号代表需被实证裁决的研究命题，不等于研究者曾相信该命题。历史假设状态维持其原日期快照；新版优先取证据的**对应协议**与当时强对照。

#### H041 — 当前低秩/全关系及BASP-A群组可直接提供强目标适配以外的稳定收益
- **Evidence:** E058–E059；Relation-Basis在自然E对强C*的AUC方向不利，BASP-A的μ/NULL和群组责任没达到晋级门。
- **Status:** WEAKENED_IN_TESTED_VERSIONS。
- **Allowed Claim:** 所测路线停线；来源有条件可读性、其他原型形成方式仍为不同命题。

#### H042 — 10-21 D套件正效应已证明源于动态权重，新GA31会自动复制
- **Evidence:** 早期Dconst01套件亦阳性（E050–E051），新GA31缩放/NR-Gauss使用不同目标、总尺度、人口和控制（E061–E062）。
- **Status:** FALSIFIED_AS_DIRECT_CAUSAL_ATTRIBUTION。
- **Allowed Claim:** 历史D与新缩放的各自实测现象保留，不把相似外形当同协议因果复现。

#### H043 — 降低增强方差或累计非零差分记忆足以保证selected泛化收益
- **Evidence:** E063 ANTI2降方差但不胜IID2；E065 SAD改变更新而未胜A1；E066 AIG动态门非零而没过开发增量门。
- **Status:** FALSIFIED_AS_A_SUFFICIENT_CRITERION_IN_TESTED_PROTOCOLS。
- **Allowed Claim:** 具体方差和状态诊断仍有效，必须用强基线的真实性能决定晋级。

#### H044 — 非反馈参数EMA在当前fixed1设置没有可靠selected排序价值
- **Evidence:** E064，ML两组五seed对照selected AUC+0.004399/+0.003849且均5/5正，KR+0.004616（4/5）；LL与AUC并不一致。
- **Status:** FALSIFIED_FOR_CURRENT_FIXED1_AUC。
- **Allowed Claim:** 采用EMA为强AUC基线；不是LL统一收益或新的Adam更新递推。

#### H045 — GATS B2两开发seed验证正差已经足以晋级
- **Evidence:** E067，确认验证收缩、统一test五seed对A1宏AUC近零且对强A0固定EMA仅2/5正。
- **Status:** FALSIFIED_AS_AN_ALGORITHM_PROMOTION_RULE。
- **Allowed Claim:** 开发期任务投影的条件性现象成立，但本轮整体NO_GO。

#### H046 — 显式使用两个任务梯度构造输入视图就必然是有益MDMT协同
- **Evidence:** E069，TG与AG真实生成视图且教师/任务方向诊断均正常，但KR selected test宏AUC和LL同时恶化。
- **Status:** WEAKENED_FOR_THIS_VIEW_FORMULA。
- **Allowed Claim:** 不否定所有任务条件增强；需要检查它是否真正改变有用更新和时间状态，而不是仅改变输入视图。

#### H047 — HyperGate和AutoIFS在本仓库尚未取得正式训练证据
- **Evidence:** E060，10-29已完成两个自然数据×三模型×五seed正式训练与冻结评价。
- **Status:** FALSIFIED_AS_EXECUTION_STATUS。
- **Allowed Claim:** 已有当前适配协议内的强模型实测对照；不可称原作者参数完全核实或GA31协议下严格排名。

#### H048 — PUB原始尺度P0/P1/P2迁移可在当前coupled-WD设置中带来独立AUC收益
- **Evidence:** E071；C0/C1/C2相对A的Test Macro AUC均0/5正向，六格均值下降且LL升高；同α G控制本身退化。
- **Status:** FALSIFIED_FOR_TESTED_P0_P1_P2.
- **Allowed Claim:** 当前原始尺度/coupled-WD版本不晋级；不能据此否定其他PUB参数化或未执行的WD=0版本。

#### H049 — 固定EMA的主要排序收益由非共享参数N承担
- **Evidence:** E072；删除共享S损失约0.00376–0.00436，删除N效应接近0。
- **Status:** FALSIFIED_FOR_CURRENT_FIXED1_CONDITIONS.
- **Allowed Claim:** 当前四条件下共享S是主要收益承载位置；不外推到其他模型结构。

#### H050 — 近期历史单独足以解释固定EMA全部收益，较早历史没有组合价值
- **Evidence:** E073；recent删除损失较大，old删除也有正损失，EMBED recent×old交互四条件均为正。
- **Status:** FALSIFIED_AS_A_COMPLETE_EXPLANATION.
- **Allowed Claim:** recent是主要来源；old单独效应较弱/条件性，但与recent组合有额外作用，不能简单剔除。

#### H051 — 同状态单步current-preconditioned方向收益可以转化为持续反馈训练收益
- **Evidence:** E074、E076；单步局部AUC小幅正向，六轮A_MATCH反馈却在ML/KR均使F下降。
- **Status:** FALSIFIED_FOR_TESTED_A_MATCH_FEEDBACK.
- **Allowed Claim:** 单步方向诊断和训练轨迹反馈是不同估计对象；停止当前反馈版本，不否定所有新递推设计。

#### H052 — 当前训练面板预测器和cell系数规则能够产生未来动作价值
- **Evidence:** E070、E075、E078；A0未形成可执行动作增量，11/10可见策略未超F，11/11四种cell规则NO_FUTURE_SIGNAL。
- **Status:** WEAKENED_IN_TESTED_SIGNAL_AND_ACTION_SPACES.
- **Allowed Claim:** 当前规则不再扩展同类网格；不推导所有训练期信号均无用。

#### H053 — 两态历史读出在两个数据集都能提供稳定的独立Test AUC增量
- **Evidence:** E077；ML两态B相对F的AUC增量近零、区间跨0；KR主候选B_SHARED未胜F，H277诊断读出有小幅正值但区间下界略低于0。
- **Status:** NOT_SUPPORTED_AS_A_CROSS_DATASET_CLAIM.
- **Allowed Claim:** 保留ML LogLoss收益和KR H277诊断候选，需新seed判别；不将相对发表模型的总收益归因成B的独立增量。

**总体演化：****总体演化：** 已建立的EMA排序正效应与旧共享/样本重加权局部事实不因新候选不晋级而被归零。新的研究问题是怎样让域×任务信息在增强/梯度之外进入真实更新或动量递推，以及怎样相对强EMA得到独立净收益；不重跑被当前实验已经裁定的相同假说。

