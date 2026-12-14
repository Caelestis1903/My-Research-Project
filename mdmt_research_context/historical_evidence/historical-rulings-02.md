# 历史跨阶段总裁定 · 2/4

#### 2026-11-04 最新跨分支实证整合（优先于下方11/02历史裁定）

**本轮范围和合并截止。** 原11/02总裁定已整合EXP052–EXP060九组结果，本轮只新增11/02–03补充分支、11/03条件信息及真实历史实验、11/03五seed补全（11/04发布）、11/04 A+B统一发表模型及CP组合、11/04 Gaussian域覆盖及MovieLens既有来源核验。原始报告仍留源分支、本文只归档结论；性能总台账中11/03五seed数字原已存在，新增11/04发表模型/CP及KR G-D0/G-D02完整六格指标。不重复计算同轨迹的多个估计器、E10/E50或重命名别名。

| 实验来源与执行情况 | 关键实证（除特别说明外，为validation六格宏AUC选点后的test） | 当前结论与决策 |
| --- | --- | --- |
| [11/02–03 PAIR/ECCM及P01/P10补充](../shared/SOURCES.md#s099) | 原S1两数据各2seed、24条训练；新增8条训练补充λ=.05的P00/P01/P10/P11两seed完整2×2。KR P01−P00的test宏AUC **+0.012099**、validation **−0.000101**；KR交互P11−P10−P01+P00的test **−0.012347**（两seed均负），ML交互**−0.000384**且种子异向 | 此配置有KR测试条件性增益及负交互线索；**n=2不能五seed性能否决**，旧S2/S3 NOT_TRIGGERED不构成阴性。不能据此证明ECCM独立必要性 |
| [11/03 条件信息增强与真实历史更新](../shared/SOURCES.md#s100) | 候选仅seed2022，新训13条、650epoch；KR C_MIX相对A0f的test宏AUC **+0.009531**、LogLoss **−0.005302**，但validation d0t0 **−0.006295**；H_MIX的test宏AUC **+0.012815**，traffic AUC **−0.000647**。ML全部候选主AUC未超过A0f，T0 test LL **−0.007020** | 原D0门停止、后续不触发是历史执行事实，不是五seed全否定。C/H/M后有完整五seed应以新裁定为准；T0/TM/H_REAL保持早期信号；KR TM为COST_BLOCKED |
| [11/03五seed补全，11/04发布](https://github.com/Caelestis1903/My-Research-Project/blob/652ee0235fec2d0d4cfc67b4a6ef9977519619bf/research_reports/2026-11-03_mdmt_five_seed_completion/REPORT.md) | 两数据四候选40条逻辑轨迹（30新、10复用）。对普通M3oE online，ML C/H/P01固定EMA总宏AUC **+0.003253/+0.003059/+0.003225**、KR **+0.003720/+0.005579/+0.008702**，对应六格保护均满足。KR P01对无组件固定EMA AUC **+0.004086**但d1t0/t1 **−0.001334/−0.001047**。ML Gaussian＋EMA总AUC **+0.004167**、LL **+0.000931**；KR GATS B2历史总AUC **+0.006098**、六格保护通过 | **接受所列完整方案相对普通模型的五seed整体AUC收益**；不得把EMA贡献说成组件独有作用。KR P01对EMA宏收益达标但逐格保护未通过，ML C/H/P01相对EMA AUC均负；五seed原值已进main台账 |
| [11/04 Overnight A+B统一AUC选点和CP组合](../shared/SOURCES.md#s101) | 30条A发表模型槽位、40条B组合槽位，合计30条新增训练。ML M3/HG/AutoIFS宏AUC **0.775190/0.771412/0.772425**，最强M3；KR **0.671907/0.682113/0.678597**，最强HG。CP fixedEMA ML/KR **0.777525/0.678168**，对M3总AUC **+0.002335/+0.006261**，对单独P01 **−0.000890/−0.002441** | 论文基线已统一自然人口、AUC合法选点。旧10/29 V按LL及人口/预处理不同不得跨表排名。CP对ML最强M3未达+.003、KR不胜HG，排序优先不替代P01；其对KR M3的总AUC及LL收益保留 |
| [11/04 Gaussian领域覆盖](../shared/SOURCES.md#s102)／[ML源核验](../shared/SOURCES.md#s103) | KR G-D0/G-D02各新训5seed，G-D2沿用旧5seed，三者宏AUC **0.679180/0.674604/0.677999**、LL **0.435518/0.436172/0.434283**。D02−D0宏AUC **−0.004576**，d0t0 **−0.014949**。ML G-D0即旧Gaussian，宏AUC **0.779357**、相对M3 **+0.004167**且六格保护通过，ML复用无新训练 | KR宏AUC优先G-D0、宏LL优先G-D2，双域G-D02不优先。KR三臂均不胜最强HG，G-D0对M3总AUC **+0.007274**且六格通过。ML G-D0可按同协议胜最强发表M3，但LL平均上升 |

**跨轮收敛结论。** 固定 EMA 提高排序，是评估 C、H、PAIR 和 ECCM 组件增量的内部参照。已补齐五个 seed 的完整方案按本表结果裁定；旧一、两 seed 停止门记录当时的派发状态。CP 在两数据上均低于单 P01，本轮优先保留 P01。统一 AUC 选点后，ML 的发表模型排序与 10/29 的协议相反；正式比较采用 M3、HyperGate、AutoIFS 的仓库适配及各自训练设置。Gaussian 覆盖改变六格、Macro、Traffic 和 LogLoss 的权衡，KuaiRand 从 D0 扩到 D02 的 Macro AUC 下降。

**适用条件与后续决策。** 两自然数据均原行序80/10/10、train-only预处理，ML train 800167行、KR train 2006132行；固定M3与内部候选batch40960、Adam lr=.01、50epoch，EMA rho为ML .9828205985452511、KR .995。各模型按validation六格macro AUC严格最大、并列最早选点后以test为主；E10/E50仅作阶段诊断，online/EMA是同轨迹不同估计器。五seed总AUC配对均值≥+.003、逐cell均值≥−.001分别裁定，LL配对均值<0单独报告。KR test流量主要来自d1，宏/traffic会因权重不同方向分歧。**当前决策**是保留 ML G-D0 相对最强发表模型的达标优势，以及 KR G-D0 相对普通 M3oE 的总收益。KR 的正式 AUC 比较仍由 HyperGate 领先。沿用已统一的发表模型参照，后续聚焦会改变算法选择的域任务收益分配与组件增量。

**数值入口：** [MDMT算法性能总台账](../shared/SOURCES.md#s096)。Overnight增量为正式M3/HG/AI与CP的六格及selected/E10/E50；KR G-D0/G-D02新数据与旧G-D2锚点同协议并列。ML G-D0与原Gaussian、KR G-D2与原Gaussian各为一组源轨迹的别名，不能累加独立seed或训练次数。

---

#### 2026-11-08 本周实验分支整合（11/02–11/07）

#### 分支覆盖与归档审计

**固定研究边界：小域不是困难域。** 不得把域大小当作困难度代理，不设计或解释任何实验来证明或否定这一判断。样本支持、正例稀疏和训练曝光如需研究，必须作为各自独立、可直接观测的变量处理，不映射成域难度。

| 实验分支 | 核心报告（已归档到main） | 整合状态 |
|---|---|---|
| 26-11-02 | [GATS02](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/research_reports/2026-11-02_gradient_aug_time_select/REPORT.md) | 结论已在11/02历史裁定及SF035–SF036中；本次补齐主报告归档 |
| 26-11-02_v2 | [EMA02V2](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/research_reports/2026-11-02_ema_view_design_v2/REPORT.md) | 结论已在11/02历史裁定及SF037中；本次补齐主报告归档 |
| 26-11-02_v3 | [PAIR/ECCM与条件监督](../shared/SOURCES.md#s067) | 结论已在11/04整合中；本次补齐主报告归档 |
| 26-11-03_history_information | [条件信息与真实历史](../shared/SOURCES.md#s068) | 结论已在11/04整合中；本次补齐主报告归档 |
| research-plan/26-11-03-overnight-ab-auc | [Overnight A+B](../shared/SOURCES.md#s070) | 统一发表模型AUC选点、CP组合及五seed比较已在11/04整合中；本次补齐主报告归档 |
| research/26-11-04-gaussian-domain-coverage | [Gaussian域覆盖](../shared/SOURCES.md#s071) | 已在11/04整合中；本次补齐主报告归档 |
| 26-11-06 | [AUG_HISTORY](../shared/SOURCES.md#s072) | 新增11/05实验结论与96条配置×数据集×端点台账记录 |
| 26-11-07 | [EMA_MECHANISM](../shared/SOURCES.md#s073) | 新增11/06机制研究结论与8行selected Test绝对指标 |

11/03五seed补全报告已在main，不重复复制。research-plan/26-11-2-v3-conditional-information-momentum与research-plan/26-11-03-mdmt-history-information是方案分支，不作为独立实验结果；26-11-01系列在本次日期范围之外。按日期前缀检查未发现独立26-11-08实验分支，26-11-07为本周最后一个实验分支。本次只归档八份核心Markdown主报告及五份总上下文文件；没有合并实现代码、运行器、原始训练数据或大体量原始CSV/JSON，报告中的支持文件链接仍指向来源分支。

#### 11/05 AUG_HISTORY：当前自适应EMA候选没有超过固定EMA

本轮50次物理完整训练对应40条唯一配置×数据集×seed路径；B/A存在同父轨迹复用，C仅完成MovieLens，KuaiRand C为DEFERRED_NOT_RUN。

| 路径 | 关键结果（selected Test） | 裁定 |
|---|---|---|
| B：方向响应EMA | D−F Macro AUC：ML +0.000000104，KR −0.000004946 | 方向响应确实执行，但没有实用增量 |
| A：路径/分组时间尺度 | ML GROUP/GLOBAL：−0.000750/−0.000728；KR GROUP/GLOBAL：−0.000175/−0.000213 | 当前分组/路径策略不晋级；早期验证优势不等于selected Test收益 |
| C：梯度漂移协方差增强 | ML C_MERGED−F Macro AUC −0.000667190，ΔLL +0.000357811，0/5 seed AUC正向 | 当前版本不晋级；旋转控制未显示真实方向具有独立必要性 |
| 完整配置总收益 | ML C_MERGED+EMA相对普通M3oE：Macro AUC +0.003499743，最差cell +0.003065726，ΔLL +0.001289159 | 完整配置总排序收益保留；不能把它归因成C组件增量 |

**研究决策：** 停止当前B/A/C版本晋级，保留固定EMA F作为强内部控制。若继续方向机制，优先在匹配协方差谱/尺度的条件下区分真实方向与旋转方向；不继续扩展缺少判别力的分组候选。

#### 11/06 EMA_MECHANISM：固定EMA的收益超过年龄匹配延迟对照

| 数据/目标 | F−online selected Test Macro AUC | 正向seed | F−online selected Test Macro LogLoss |
|---|---:|---:|---:|
| MovieLens clean | +0.003848845 | 5/5 | +0.001248644 |
| MovieLens Gaussian | +0.003856802 | 5/5 | +0.005334282 |
| KuaiRand clean | +0.004616399 | 4/5 | −0.001225342 |
| KuaiRand Gaussian | +0.007766927 | 5/5 | +0.000327687 |

年龄匹配online对照在晚期epoch31–50的Validation中，F仍分别领先+0.002993、+0.003153、+0.004503、+0.003746，四项95%配对区间下界均大于0。因此收益不只是选了更早的历史checkpoint或固定延迟。早期F有明显学习滞后；晚期排序变化率下降。当前结论是历史组合价值与学习滞后成本并存，低波动本身不是收益充分条件。

逐格常驻时间尺度交叉评价只有KuaiRand Gaussian为正（+0.000375±0.000331，5/5）；其余三组均为负。C_design未来收益数值预测MAE在四组均优于M2/M3，但整体动作增益小。KuaiRand Gaussian d0t1共享组S的M3_direct局部净益+0.000346；相对C_simple的五seed增量+0.000048355±0.000199264，复杂指标独立必要性仍弱。Gaussian×EMA交互在selected Test为ML +0.000007957、KR +0.003150528，均只有3/5 seed正向，且Validation selected和Test E50方向不同，不支持统一协同规则。ML E40校准诊断解释了该锚点大部分LL差异，但selected Test的ML LL代价仍需如实保留。

**研究决策：** 固定EMA的排序收益及其阶段性代价获得强支持；组级时间尺度和复杂预测控制只保留窄范围研究价值，不晋级为普遍算法。后续若设计自适应EMA，核心问题应是找到可跨seed预测未来收益、且能实际改变参数递推的信号。

#### 本周整合后的统一裁定

- 11/02–04的结论沿用既有11/04整合，不重复计训练、不重复计seed、不把未触发分支改写成阴性。
- 11/05–06的新增结果已经回填性能台账；online/F为同轨迹读出，不增加独立seed。
- 固定EMA继续作为内部强参照；自研方法不能升级为正式发表模型baseline。
- 组件增量与完整算法总收益分开；AUC与LogLoss分开裁定。
- 当前优先问题从“固定EMA是否有效”收敛为“什么信号能预测并调节EMA历史组合的未来收益，同时控制阶段滞后”。

