# MDMTRec 实验索引

AI 先用本索引的实验编号、干预对象、匹配对照和主终点检查新设想。**新设计与既有结论矛盾，或干预重合且需核对设计或适用范围时，按 EXP 编号直接读取 `02_AI_EXPERIMENT_DETAILS/EXPnnn.md`；EXP076/077、EXP078/079 分别共用 EXP076-077.md、EXP078-079.md。** 组合索引行的链接指向 [02 兼容路由](02_AI_EXPERIMENT_DETAILS.md)。数值核对优先读取 `03_EXPERIMENT_RESULTS/EXPnnn.md`，无独立数表或需原始来源时使用 [03 路由](03_EXPERIMENT_RESULTS.md)。公共协议、重复来源和历史证据仅按需检索；禁止批量加载 02/03 目录。`04_HUMAN_RESEARCH_REVIEW.md` 供人类阅读，须从 AI 读取、递归搜索、批量加载和上下文注入中排除。

## 设计判据

- **域规模与困难度分别记录。** 同时记录样本支持、标签基率、基线表现、流量权重和训练阶段。禁止以域规模代理困难度，或把二者的区分重新设为待验证假设。
- 写出“问题 → 可观测现象 → 作用对象 → 干预 → 最简单匹配替代 → 能改变决策的端点”。分别核对假设对象实际存在、干预是否击中该对象、简单对照能否达到同一目的。归因优先使用冻结的同数据、同 seed、同优化预算、同监督/尺度或同状态对照。
- 性能比较的训练 seed 固定为 2022–2026，五 seed 综合裁定。各模型按验证六格 Macro AUC 选点，严格并列取最早，冻结后用对应 Test；历史替代协议保留其原标记。正式基线仅限已发表模型。常用强方法门为对最强匹配发表基线均值 ΔMacro AUC ≥ +0.003，六格均值保护线 −0.001。+0.002 候选线仅适用于明确规定该线的方案。LogLoss 独立裁定；方向数用于描述。当前研究的 Test 权限与冻结状态以各次任务和收据为准。
- 证据单位为配对训练 seed。同轨迹 online/EMA、E10/E50、同模型不同权重聚合、重放或历史复用均分别标记；诊断和未触发阶段不作性能否决。Macro、Traffic、Pooled 与 per-cell，以及 Validation、Test、selected 和 common epoch，保持各自口径。
- 自研干预分别比较普通已发表模型、强内部控制与同组件控制。固定参数 EMA 与 Adam 一阶矩作用在不同对象上。保留已观测的收益、损害和例外，同时区分局部因果、长期反馈与跨人口复现。

## 当前可据以决策的结论

1. 自然 MovieLens 与 KuaiRand 的固定参数 EMA 稳定提高 AUC，晚期也优于同轨迹的年龄匹配 online。参数替换将主要排序收益定位到共享参数，尤其是 embedding；近期与较早历史有互补。方向响应、分组常驻时间尺度和收益预测驱动的动作均未稳定超过固定 EMA。保留固定 EMA 为强内部参照。
2. Gaussian D0＋固定 EMA 在 MovieLens 比最强发表模型 M3oE 的 Test Macro AUC 高 .004167，六格均过保护线，Macro LogLoss 上升。KuaiRand 的 D0 在三种覆盖中 Macro AUC 最高，D2 的 Macro LogLoss 最低，三种覆盖的 AUC 均低于 HyperGate。以同协议固定 EMA 对照裁定 Gaussian 的组件增量；补测前核对噪声键和支持人口。
3. 扰动方向投影压低非目标输出漂移，候选的选点 AUC 低于 clean＋EMA。真实 Adam 锚点复现了局部跨格损害，动态选源在留出面板低于固定源。新干预须对应正常强参照中的实际损害，并用匹配替代方案评估持续训练收益。
4. 零扰动对照保留辅助支持和权重，复现了原异质性增强的大部分排序退化。恢复自然权重后，NDP-A 仍未稳定提高选点 AUC。完成权重在 KuaiRand 将验证 Macro LogLoss 降低 .003942，同时 d0t0 的 AUC 降幅 .003141 超过保护线。
5. A21 在 KuaiRand 相对同 PAIR Adam＋EMA 的 Test Macro AUC 增加 .004062，五个 seed 均改善。对最强发表模型 HyperGate 的差为 −.001347，且未过逐格保护。MovieLens 对同 PAIR 与 clean＋EMA 的排序差均非正。选择性共享的来源增量以强目标直接头和同容量本地方案为参照。

6. EXP083 完成两数据的五 seed Validation。A 的配对损失 E10 优势未延续到选点。B 的 PAIR 新鲜度校正未过门。C 的 Train 配对翻转诊断触发关系记忆训练，历史正确性筛选相对匹配随机记忆未达到预设增量门槛。固定轮次、独立选点和同剂量替代方案分别判定。 [三方向结项](../research_reports/three_directions_20261128/FINAL_REPORT.md)

## 实验与结论

同一行保留可分别检索的实验编号，编号代表研究或审计条目。历史实验的协议与对应证据位于链接章节。

| 实验 | 实际干预或比较 | 结论与设计约束 |
| --- | --- | --- |
| [EXP001–004](02_AI_EXPERIMENT_DETAILS.md#exp001-019) | P1 梯度与选点；P2 固定融合/优化器修复；P5 两数据域比分层与单域 oracle | 早期差值随人口、总 N、实现与 checkpoint 变化。比率响应非单调；oracle 差衡量联合训练与单域参照的总体差异。 |
| [EXP005–009](02_AI_EXPERIMENT_DETAILS.md#exp001-019) | 固定 N 轮换域比、跨 M3oE/MMoE、训练权重×选点、Equal/Sample×comp1 | objective 与选点会改变结果；固定 N 证据限制旧域角色叙事；comp1 独立增量弱于早期结论。 |
| [EXP010–017](02_AI_EXPERIMENT_DETAILS.md#exp001-019) | curriculum 前后向、Equal/Sample 与 α 扫描、KR 切分审计、动态校准与 EMA | 早晚观测未转成稳定 schedule；E5/E6 STOP，E2/E7 未运行。切分后人口和基率另行检查。 |
| [EXP018–019](02_AI_EXPERIMENT_DETAILS.md#exp001-019) | comp1/课程/梯度 EMA 消融，骨干与 D/T 扩展 | 历史正向有设置边界；后续 S0 的匹配普通 EMA 控制削弱域条件动量的独特性；STAR 复现不纳入。 |
| [EXP020–022](02_AI_EXPERIMENT_DETAILS.md#exp020-032) | S0 匹配动量；S1/S2 joint vs 单域 reference，Equal/Sample | 已测 Sample 设置未显示普遍的 practical residual transfer loss；KR Equal 下 target 与 non-target 权衡明显，自然 ML 不复现同一结构。 |
| [EXP023–028](02_AI_EXPERIMENT_DETAILS.md#exp020-032) | 共享访问、raw norm 与 step norm、Adam history/current 交叉，等权与样本加权 | KR Equal/tab1 的 target rescue 跟随持久 history，两个简单范数匹配未解释；ML 仅部分复现，Sample 不支持一般化规则。 |
| [EXP029–032](02_AI_EXPERIMENT_DETAILS.md#exp020-032) | S7 梯度探针/同 θ 短续训、S8 全状态续训、S6-R2 重选/参数交换 | 局部梯度 utility 和末轮减损未提升正常 selected；旧 KR DH 的 Test 阳性在 Validation 缺失，跨分区交换未保住收益。 |
| [EXP033–037](02_AI_EXPERIMENT_DETAILS.md#exp033-042) | B1 精确口径重建；同目标不同 q 的固定 θ replay、正式 Adam/SGD 与 V0–V13 | B1 未复现旧 DH 阳性；同目标不同 q 会改变轨迹，无动量 SGD 也可产生；LR、预算与阶段影响方向。 |
| [EXP038–042](02_AI_EXPERIMENT_DETAILS.md#exp033-042) | 同预测评价权重、KR q×LR、quota/count、共享 C 虚拟更新、固定自然 ML | Macro 与人口加权可反向。KR N17 主门未过；域计数不是所测协方差的主要解释；C 局部信号未建立独立长期必要性。 |
| [EXP043–047](02_AI_EXPERIMENT_DETAILS.md#exp043-051) | N18/N19 六方向、CM19、人工→自然 ML、原生 M3oE+D/G | 自然与人工人口分开；共享乘性路径数值中性；D 套件总收益真实，动态样本区分的独立增量欠缺；末轮减损未过终点。 |
| [EXP048–051](02_AI_EXPERIMENT_DETAILS.md#exp043-051) | I1 来源读写权限、MDMT-NEXT、RHD/LPS、DFD 后继函数 | 已观测到来源可读性和部分需求预测信号；更强目标对照缩小了来源形成方案的优势。未导出及未启动环节按原状态登记。 |
| [EXP052–054](02_AI_EXPERIMENT_DETAILS.md#exp052-060) | Relation-Basis、BASP-A、HyperGate/AutoIFS 旧 LL 选点复现 | 来源低秩/多原型未稳定超目标直接适配；BASP 两 seed 未触发后续；旧基线排序受人口/选点影响。 |
| [EXP055–058](02_AI_EXPERIMENT_DETAILS.md#exp052-060) | GA31 缩放×Gaussian、L2、IID/反向配对、SAD βδ、AIG 动态门 | ML 损失缩放可有效；普通 L2 是强对照；方差降低未变成排序优势；固定 EMA 增益可复现，复杂差分/门未晋级。 |
| [EXP059–060](02_AI_EXPERIMENT_DETAILS.md#exp052-060) | GATS 难度覆盖/任务投影/时序；联合标签、教师和任务梯度视图 | KR B2 开发正、统一 Test 五 seed 接近匹配 A1；EMA02V2 分方向存在，收益未晋级。 |
| [EXP061–062](02_AI_EXPERIMENT_DETAILS.md#exp061-064) | A0 未来动作诊断；PUB 原尺度 P0/P1/P2 与同 α 控制 | A0 的条件动作未获得可用增量，后续阶段未触发。PUB 胜过同 α 的退化对照，低于普通训练和固定 EMA；该退化对照衡量同 α 下的相对改进。 |
| [EXP063–064](02_AI_EXPERIMENT_DETAILS.md#exp061-064) | EMA 参数组/历史窗口/函数干预；A 反馈、B 两态、C 条件动作与 KD | 共享 S/embedding 与历史互补已定位；预测组合只覆盖部分收益。A 反馈失败；B 在 ML 主要改善 LL、KR 小幅诊断 AUC，最终未胜最强发表基线；C/KD 未建立额外收益。 |
| [EXP065](02_AI_EXPERIMENT_DETAILS/EXP065.md) | PAIR/ECCM 两 seed 2×2 与 P01/P10 补充 | KR P01 相对 P00 Test +.012099、Validation −.000101，交互 Test −.012347；保持开发证据级别。 |
| [EXP066](02_AI_EXPERIMENT_DETAILS/EXP066.md) | C_MIX/H_MIX/M、任务视图、真实历史与尺度对照 | KR C_MIX 单 seed Test +.009531，Validation d0t0 破保护；KR TM 成本阻塞。五 seed 延伸见 EXP067。 |
| [EXP067](02_AI_EXPERIMENT_DETAILS/EXP067.md) | C/H/M/P01 补齐五 seed，拆总收益与相对 EMA 增量 | C/H/P01 多组总收益成立；KR P01 对 EMA +.004086，d1 两格破保护。 |
| [EXP068](02_AI_EXPERIMENT_DETAILS/EXP068.md) | 正式 M3oE/HyperGate/AutoIFS 统一 AUC 选点；C_MIX＋P01 | ML M3oE .775190、KR HyperGate .682113 为各自最强发表模型；CP 不优于单 P01。 |
| [EXP069](02_AI_EXPERIMENT_DETAILS/EXP069.md) | Gaussian D0/D2/D02，同协议五 seed | KR Macro AUC 优先 D0、LL 优先 D2，D02 降 AUC；ML D0 Test .779357，较 M3oE +.004167。 |
| [EXP070](02_AI_EXPERIMENT_DETAILS/EXP070.md) | EMA 方向响应、路径分组时间尺度、漂移协方差增强 | 三类未稳定超过固定 EMA；保留局部交换与数据集条件。 |
| [EXP071](02_AI_EXPERIMENT_DETAILS/EXP071.md) | EMA 年龄匹配、排序稳定性、常驻时间尺度、收益预测和 Gaussian 交互 | 超年龄匹配成立；更稳定或可预测与更高 AUC 是不同终点；常驻时间交叉仅在 KR Gaussian 条件成立。 |
| [EXP072](02_AI_EXPERIMENT_DETAILS/EXP072.md) | DT-PGNA/TGA，非目标梯度投影、pair/example 支持与随机控制，60 条五 seed | 投影确实限制漂移；A/B/C 对 clean EMA 两数据全 0/5 正，ML C 的 LL 改善；仅 Validation。 |
| [EXP073](02_AI_EXPERIMENT_DETAILS/EXP073.md) | 保持辅助质量的零扰动；自然质量自身任务视图 NDP-A | 零扰动复现主要退化；NDP-A 修正后 ML/KR selected EMA ΔAUC −.000101/−.005775；继续比较目标组成与阶段，勿重做零扰动。 |
| [EXP074](02_AI_EXPERIMENT_DETAILS/EXP074.md) | TV-GRM 残差历史、shuffle、instant、γ 跨阶段 | 未形成续跑信号；ML γ=.20 保留弱正均值及一致 LL 方向；KR 优于 NDP-A 的局部改进未超过 clean。 |
| [EXP075](02_AI_EXPERIMENT_DETAILS/EXP075.md) | AXIS-EVEN、IID2、匹配 isotropic 视图 | 额外轴向结构未改善 selected；KR IID2 均值小幅为正（2/5，区间跨零），可用均值相同的设计区分噪声路径。 |
| [EXP076–077](02_AI_EXPERIMENT_DETAILS/EXP076-077.md) | NQR/Brier/mean-gap；相同剂量 EARLY10/LATE10 | NQR 两数据 selected EMA AUC 非正；ML 早期正但选点负，关闭后 LL 改善未恢复排序。 |
| [EXP078–079](02_AI_EXPERIMENT_DETAILS/EXP078-079.md) | 完成权重 W/总质量 S；移除格内类别异质性 U | W 在 KR 保留 LL 改善且 d2 AUC 正，d0t0 破保护；U 两数据 AUC 均值非正，格质量单独未产生稳定排序增量。 |
| [EXP080](02_AI_EXPERIMENT_DETAILS/EXP080.md) | A20/A21 条件/简单历史、匹配剂量和定位；B 真实/伪源脉冲 | A21 Test 对匹配 PAIR ML −.000083、KR +.004062，两数据未达最终资格；B 未获持续信号。Gaussian 同身份失败，技术暂停。 |
| [EXP081](02_AI_EXPERIMENT_DETAILS/EXP081.md) | RCF 强直接头/同容量本地及池化对照、函数形成；独立 SCALE | ML 简单读出足够；KR 修复较弱重拟合头，AUC 低于强 NATIVE。S4 未触发。独立 SCALE 用常数损失缩放获得了部分同类收益。 |
| [EXP083](02_AI_EXPERIMENT_DETAILS/EXP083.md) | 六格 clean/Gaussian 配对损失；A21 同批梯度新鲜度；Train 历史正确排序关系及匹配随机记忆 | 90 条新轨迹完成，三候选均未晋级；C0 诊断触发 C1；A2/B2 γ=.25/C4/S4 未触发。Test 封存。 [Validation 表](03_EXPERIMENT_RESULTS/EXP083.md) |
| [EXP085](02_AI_EXPERIMENT_DETAILS/EXP085.md) | KuaiRand 五种子 Validation，训练协议、HyperGate EMA、扰动分支 EMBED 梯度与逐域选点 | HyperGate 快 EMA 的 Macro AUC 增加 0.001453，五个种子均上升。B1 未恢复固定 EMA 下 d1 的两格均值。 [报告](../research_report/kuairand_diagnosis_20261205/REPORT.md) |

## Planned research — 2026-11-29

| 研究计划 | 状态 | 核心问题 | 与既有实验的区别 |
|---|---|---|---|
| [随机输入视图梯度噪声结构及其对 Adam 的影响](../research_plans/26-11-29_gradient_noise_structure/README.md) | `PLANNED_NOT_EXECUTED` | 识别 EXP075 AXIS-IID2 相对 AXIS-EVEN 的随机梯度残差中，哪些统计结构影响 Adam 的实际更新；通过固定状态诊断与 shadow Adam 逐层确定最低充分噪声匹配 | 不重训 EXP075、不重做 EMA/PAIR/梯度历史机制；先做固定状态 MC 梯度诊断和真实 Adam state 虚拟更新，只有有决策价值时才触发最小噪声训练。Test 未访问；未启动训练 |

### 续录 · EXP086

[EXP086](02_AI_EXPERIMENT_DETAILS/EXP086.md) 在 KuaiRand-Pure 冻结 Validation 的五种子独立峰值上比较 WD、域自适应 EMA 嵌入正则与域平衡。M3oE 单用 WD 的 Fast 为 0.697741，比 A2 Online 高 0.002140（3/5）。HyperGate + Perturb Fast 为 0.694237，比 A2 Online 低 0.001363（1/5），未达到 +0.003。[报告](../research_report/kuairand_step2_20261207/REPORT.md)

### 续录 · EXP087

[EXP087](02_AI_EXPERIMENT_DETAILS/EXP087.md) 在 KuaiRand-Pure 冻结 Validation 完成 5 项干预 × 3 种子的配对筛查。D2 的 d2 均差最大（+0.005128），仅 2/3 为正，d1 均差 −0.001179。五臂均未晋级，模式 4 为假。Stage 1B 新增 0 条，Phase 2 与 Test 保持关闭。[报告](../research_report/direction_a_phase1_20261208/REPORT.md)

### 续录 · EXP088

[EXP088](02_AI_EXPERIMENT_DETAILS/EXP088.md) 在 MovieLens-1M 与 KuaiRand-Pure 完成七个公开模型适配，五 seed 共 70 条 CUDA 正式轨迹和选中 Test 读出，其中 34 条由原 CPU 轨迹从头重训替换，36 条沿用原 CUDA 结果。MovieLens 七个新模型的 Macro AUC 相对 M3oE online（0.775190）均为 0/5 胜。KuaiRand MGOE 的 Macro AUC 为 0.684688，对 HyperGate 的配对均差 +0.002575（4/5，**MEDIUM**），低于 +0.003 门槛，d0t1 和 d2t1 低于保护线。点击 AUC 五次上升，长观看 AUC 和 Macro LogLoss 五次变差。14 组新基线中，0 组达到联合门槛。KuaiRand HiNet 的 Macro LogLoss 最低，为 0.427409，对 HyperGate 的均差 −0.013180（5/5）。[结果](03_EXPERIMENT_RESULTS/EXP088.md) · [最终报告](../research_report/published_models_20261215/FINAL_REPORT.md) · [复现说明](../research_report/published_models_20261215/REPRODUCTION.md)

### 续录 · EXP089

[EXP089](02_AI_EXPERIMENT_DETAILS/EXP089.md) 在 KuaiRand-Pure 自然 Validation 完成 2022–2026 五种子、10 条轨迹的 HA-VAT / 双 EMA 验证。fixed1 Fast Macro AUC 为 0.702581，对 A2 Online +0.006980，但 d2t0 破逐格保护；ResLive 为 0.698569，对 A2 Online +0.002969，未过总门槛且 d0t1 破保护。两臂均未晋级，Test 访问 0。[结果](03_EXPERIMENT_RESULTS/EXP089.md) · [报告](../research_report/m3oe_havat_r5_20261215/REPORT.md)

### 续录 · EXP091

[EXP091](02_AI_EXPERIMENT_DETAILS/EXP091.md) 在 MovieLens-1M 和 KuaiRand-Pure 按 EXP088 的自然人口与评价口径比较单域双任务 MMoE、PLE 和多域单任务 STAR、MultiFS–DeepFM。每候选五 seed 完整选参，130 条 CUDA 轨迹产生 40 个冻结后 Test 端点。MultiFS 的 Macro AUC 在四者中两数据集均最高，为 0.768222 / 0.676271，逐一配对另外三者各 5/5 胜（**STRONG**）。MovieLens STAR、KuaiRand MultiFS 分别取得四者中最低 Macro LogLoss。相对 MovieLens M3oE online 和 KuaiRand HyperGate online，四个新增模型的 Macro AUC 各为 0/5 胜，八组均未通过联合门槛。MultiFS 获选配置的 20 个种子×任务硬掩码全部保留三域 Train 字段。[结果](03_EXPERIMENT_RESULTS/EXP091.md) · [复现说明](../research_report/published_models_20261217/REPRODUCTION.md)

### 续录 · EXP092

[EXP092](02_AI_EXPERIMENT_DETAILS/EXP092.md) 复核 PLE-MTL 的学习率和批量。新增两项中，两个数据集都选中 batch 2048 的 R1。合并 EXP091 四项后，Validation 选中 MovieLens R1 和 KuaiRand 原 C4。R1 相对原配置的 Test Macro AUC 在 MovieLens 提高 0.005522（5/5，**STRONG**），在 KuaiRand 变化 −0.002140（2/5 为正，**WEAK**）。batch 40960 的 R2 在 10/10 个配对中降低 Validation 峰值 AUC。相对 M3oE 论文 Table 2，EXP091 原组合有 1/4 项落入 ±1.5%，两套新选择均为 0/4。KuaiRand 行序差异只做了成员核对，正式切分保持不变。[数表](03_EXPERIMENT_RESULTS/EXP092.md) · [报告](../research_report/ple_recheck_20261218/REPORT.md)

### 续录 · EXP093

[EXP093](02_AI_EXPERIMENT_DETAILS/EXP093.md) 已确认 KuaiRand CSV 由 M3oE 作者提供，缺少 PLE 训练脚本。按作者行序重排 P3 后，PLE 在各自验证集和共同验证事件上的 Macro AUC 分别提高 0.018757、0.009488（均 5/5，**STRONG**）。直接用作者 CSV 的诊断 Test 为 0.670623 / 0.436270，d0t1 AUC 比论文高 0.115382。MovieLens 诊断 Test 为 0.767705 / 0.504656。两数据集四项均超出表 2 的 ±1.5%。同预测计分和逐域早停均未重现论文中的模型间损失差。主表沿用 EXP092 统一选择。[数表](03_EXPERIMENT_RESULTS/EXP093.md) · [报告](../research_report/ple_protocol_20261218/REPORT.md)
