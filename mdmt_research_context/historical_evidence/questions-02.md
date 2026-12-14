# Q1–Q53 问题去向 · 2/4

### Q13 · 是否存在未被已有工作覆盖的 mechanism gap？
- historical status · BOUNDARY
- historical conclusion · Generalobjective-equivalentsamplingcovariance,orderandhistorythemes overlappriorwork. CurrentMDMTconditionalCPREpathway/optimizerboundaries donotidentifyunique necessarymediator oruncoverspecificnovelmethod. Ninesourceauditnotexhaustivenessproof.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · WEAK
- latest evidence · 本轮提供q×LR×预算/人口及固定点反证，未识别独有通用机制/新算法；N3长期门槛失败。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 场景差异不保证创新；仍有非唯一未排除解释。
- next discriminating step · 把下一具体预测与原文假设逐一对照。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q14 · 是否值得方法化？
- historical status · RESOLVED
- historical conclusion · 十项GO要求未同时满足：明确配置有共同早期和非普遍selection-only证据（MEDIUM），并得到测试确认；跨环境存在可描述边界，局部C和整体状态映射有条件反事实作用。但唯一长期必要中介、对速度/coverage/repetition/short-tail clock等替代的独立排除、独特现有工作缺口均未成立，也没有本轮新方法在真实primary endpoint、四seed稳定且所有域任务/原目标无损的完整证据。C局部AUC阳性和loss/J冲突如实保留，未触发原完整联合训练门槛；不以宽CI证明零效应，不从test生成候选或调参。NO_GO只关闭本轮方法化，不宣称所有未来方法失败。
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 旧NO_GO保持；新轮条件GO-EFFECT、固定点限定GO-MECHANISM分开。所有数值读数无宏收益与七项保护联合通过。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 未触发新候选训练不能推断未来方法全失败；E100 own保护失败是区间精度。
- next discriminating step · 有冻结候选、主收益、保护、成本与文献依据才方法化。
- sources · ["FINAL_method_guards/numerical_benefit_guard_summary.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q15 · SN/SB 的“same objective”在代码和 empirical gradient 上是否严格成立？
- historical status · RESOLVED
- historical conclusion · Same sample objective and same established graph-gradient expectation identity verified; no implementation mismatch detected
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 原同图同目标身份保持；新quota实际批域系数n*w/B=p全部核验，新增数值身份验证修正不改估计器。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · routing detach字段非普通总导数；quota依赖不同。
- next discriminating step · 不重复旧审计；保持本轮公式及来源。
- sources · ["N2_QUOTA_IID_PAIR_IDENTITY.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q16 · 现象是否主要发生在 overfitting 之后？
- historical status · RESOLVED
- historical conclusion · A late-only interpretation is contradicted in both frozenAdamconfigurations undertheprespecifieddiagnosticdegradationclassifier: fixed.01commonpre27AULC-.006980 andcal.003commonpre22-.013951, each4/4negativewithpairedseedCIexcluding0 andfourworseLogLoss. Theseearly common-epoch effectsdonotdependonindependentbestcheckpointselection.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 外部固定AULC1..20 KR Adam8/8负；固定E10/E20也负。没有以候选失败重新缩短early窗口。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不以onset未检出证明无过拟合，不证明所有阶段有害。
- next discriminating step · 主早期窗口始终外部固定，时钟与LL同时报告。
- sources · ["FINAL_STAGE_MACRO_AUC.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q17 · effect 是否只是 learning-speed / finite-budget effect？
- historical status · BOUNDARY
- historical conclusion · AllV4LR/batch/requiredextendedbudget controlscompleted. EffectdependsLR/stage/metric/budget: calibratedB0seed25gapchanges-.009424E50to+.000713E100, final4seedendpointmixed; Adamselectedearlynegative andB2selected4negativepersist. Neitheruniversalspeed-onlynoruniversalpermanentgap established. exact1225stepinteractionmixed/uncertain; B0/B2equalepochschangeupdatesteps, equalstepschangedexamples.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 完整H100与所有端点支持阶段依赖；ML own早期负、E100正；H200原rho门槛均未触发。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 没有证明永久差异/纯速度；匹配J是处理后描述。
- next discriminating step · ML完整q×两LR新seed矩阵，以共同外部预算证伪纯LR解释。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q18 · 在相同 sample multiset 下，仅改变 optimizer-step 顺序是否改变结果？
- historical status · RESOLVED
- historical conclusion · Exactbatchmultiset/ordercontrols complete all4final50/50/50/350. E50ORDERqinteraction+.0058155all4positive, finalmean-.0067918 due2025interaction-.0419133. Stage/selection-sensitivepath effect established; notcurriculumoruniformabsoluteimprovement.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 原same-multiset ORDER结果保持；本轮未作新的纯内容顺序或课程策略主张，N5-A未触发。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 原ORDER同时移动短尾，纯内容/size-clock仍未分离。
- next discriminating step · 若顺序成为核心，尾固定等长置换与尾移动分别比较。
- sources · ["CONDITIONAL_BRANCH_DECISIONS_PRETEST.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q19 · repetition 是否是 exposure effect 的必要组成？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · FullWR/PERM/ORDER all4Adam/SGD controlsandfinalrawsampler/coverage/weight auditscomplete. FixedE,N enforcesR=E-U>=max(0,E-N); SBsmallE>N preventsfixedquota/supportzero-repeatcontrol. PERMchangescoverage/dependenceandretainsrepeats; ORDERjointlychanges tailclock. CannotassignuniquenecessarynonAdammediator.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · STRONG
- latest evidence · R=E-U及E>N时零重复不可能的结构边界保留；本轮quota未伪装成阻断重复。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 固定E/N/支持下不能独立零重复；N5-B未触发。
- next discriminating step · 研究新的可行时序estimand或真实独立支持，另立问题。
- sources · ["CONDITIONAL_BRANCH_DECISIONS_PRETEST.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q20 · coverage 是否独立于 exposure/repetition？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · At fixed physicaldomain support N and exposure E, cumulativecoverage U/N and totalrepeats R=E-U are deterministic transforms, so currentWR/PERM cannot identify their independent scalar mediation. PERM changescoverage/repeats jointly; ORDER preservesboth andchangesorder.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · STRONG
- latest evidence · 固定E时unique与repeat代数绑定；quota与N3均未宣称独立coverage中介。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 多seed不修复结构不识别。
- next discriminating step · 仅同E/U/R的间隔或真实支持设计可另回答限定问题。
- sources · ["DOMAIN_COUNT_COUNTERFACTUAL.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q21 · estimator covariance 的 anisotropy 是否比 scalar variance 更有解释力？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · Shapehasdescriptiveinformationbeyondtrace, but independentdownstreamexplanatorypower/necessitynotidentified. qchangesbothandotherfactors; repeatednoisebatchesnotindependentYtrials. V7blockandV11single-stepnormcontrolsnotdistribution-tracecontrols.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · WEAK
- latest evidence · N2真实trace分解及跨块差异完成，但未作同均值trace匹配shape干预。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不据q方差/局部AUC推出shape优于trace；该主张未承担结论。
- next discriminating step · 仅shape成为核心命题时预注册受控残差库。
- sources · ["CONDITIONAL_BRANCH_DECISIONS_PRETEST.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q22 · shared C/R 是否是必要 mediator 而非相关参数块？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · All12minimallocalcontrolscomplete: CpositiveAUCscreenE10/E40, E40loss/Jconflictpreventscompletefrozengate; conditionalfulltrainingNOT_TRIGGERED. Currentlocalpathwayeffectnotunique/long-termnecessity.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · MEDIUM
- latest evidence · N3整体C/子块、双路径、四格及独立确认已完成；共享拓扑门槛未触发，R仍按既有私有支持处理。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 局部更新替换不等于共享C/R长期必要性。
- next discriminating step · 保持N4未触发而非阴性；新必要性问题另立。
- sources · ["C_LOCAL_AND_TOPOLOGY_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q23 · optimizer effect 与 sampling effect 是否存在真实 interaction？
- historical status · RESOLVED
- historical conclusion · CalibratedLRspecificcommonpre22 interactionTRIGGERED mean-.01391006 all4negativeCIexcludes0; fixedLRreferencecommonpre27 NOTTRIGGERED mean-.00514906 3negative/1positiveCIcrosses0. Strong evidenceconditionalconfigurationinteraction, notuniversalAdamhistorycause.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 原特定配置optimizer×q interaction不改；新对称LR下Adam与SGD各条件效应及N3作用大小不同。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · optimizer和LR/state共同变化，不能唯一归于m/v历史。
- next discriminating step · 针对实际映射定义单因子控制，不重做旧整体state矩阵。
- sources · ["FINAL_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q24 · 第二环境失败时，boundary 究竟来自哪里？
- historical status · BOUNDARY
- historical conclusion · Explicitboundarydecompositioncompletedforobjective,optimizer,architecture,data/labels,imbalance/size,overfit/stage. Sameobjectiveform/SGDfamily/LR/M3OEfamilycontrolled, butfinitepopulations/labels/p/inputdim/updateclockco-vary. UniqueenvironmentdriverNOT_IDENTIFIABLEinexistingtwo-environmentdesign, no claimsize/difficultycausaldriver.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · ML固定支持新八seed完成；与KR并列labels、pop、N/steps及相同宏/加权读数，得到条件环境边界。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不是只改N或只改难度；旧耦合subset方差未分解。
- next discriminating step · 若要求唯一driver，在同框架只改该因子。
- sources · ["METRIC_AND_POPULATION_DECOMPOSITION.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

