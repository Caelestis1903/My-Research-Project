# Q1–Q53 问题去向 · 1/4

## Q1–Q53 问题去向

以下按问题 ID 记录历史状态与结论、冻结裁定、边界和反证。排除项以所引报告中的明确干预或算术证据为准，历史科学状态沿用原裁定。机器可读原字段见 [源 JSON](../shared/SOURCES.md#s083)。

### Q1 · Objective-equivalent sampling 是否真的改变 training trajectory？
- historical status · RESOLVED
- historical conclusion · Objective-equivalent q changes can produce seed-consistent early diagnostic trajectory performance in the frozen fixed-reference Adam.01 configuration: commonpre1..27 AULC mean-.006980, fournegative, CI[-.011226,-.002734]. Not a selected-only or late-only observation in that configuration.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · N1与N5独立确认完整H100；KR selected主Holm均未通过，但Adam早期AULC8/8负，固定ML selected两种调参估计对象均8/8负。条件轨迹效应保留，非普遍有害。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不能将有限配置推广为所有optimizer/人口/阶段。
- next discriminating step · 新假说须冻结其配置与评价对象；不重跑旧存在性审计。
- sources · ["FINAL_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q2 · 是否只是 checkpoint-selection artifact？
- historical status · RESOLVED
- historical conclusion · RESOLVED/MEDIUM：selection会改变符号、大小及两臂健康解释，但不是所有q效应的唯一来源。冻结test固定SGD早期−.001430及共同E50−.001405四负，common-SN/common-SB AUC选轮分别−.002747/−.001380四负；校准Adam早期−.009821及共同选择−.011520/−.010323四负。calSGD早期+.001614四正却AUC自选−.000972四负，ML早期+.003015四正、E50−.000986四负、自选均值+.000539仅1正3负，显示规则/阶段/人口边界。全部四规则、1000重选区间与共同轮次分别归档，不把条件选择区间当外层调参或pristine holdout不确定性。
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · N0固定同预测权重分解及N1固定轮/AULC与selected并列；ML own E100正而selected负，selection改变大小/符号但不能解释所有早期效应。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不同评价人口与选轮不是同estimand。
- next discriminating step · 独立预注册ML完整q×两LR外部预算，检验late作用。
- sources · ["METRIC_AND_POPULATION_DECOMPOSITION.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q3 · 是否依赖 Adam？
- historical status · FALSIFIED
- historical conclusion · UniversalAdamnecessityfalsified: fixedSGD.1 commonpre1..50 AUCmean-.00304265 fournegativeCI[-.00515485,-.00177798]; common20/fixed50/selected alsonegative. Adam notnecessary forANY q-dependent AUCtrajectoryeffect. LogLosscanimprove, noallmetricsworseclaim.
- status at 2026 10 18 · FALSIFIED
- latest review tag · HISTORICAL_FROZEN
- evidence strength · STRONG
- latest evidence · 原无动量SGD反例及FALSIFIED不改。新SGD1.0 selected宏CI跨±.003，不能消除旧配置存在性反例，也不能宣称所有optimizer等效。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 新配置主效应精度不足见Q53；普遍Adam必要性已由旧反例反驳。
- next discriminating step · 不重做通用必要性；新精度设计另登记。
- sources · ["FINAL_performance/primary_common_eta_Holm.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q4 · 若 optimizer-specific，是否为 m/v/history？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · Actualcalibratedinteractiontriggeredallmandatoryfour-seedwhole-stateandshadowcontrols; allfinalbudgets250/150/100/200 and39pairscompleted. Whole-state update mapping influencesearlygap, but fixed22SNdegradation, E50healthyabsoluteimprovementwithunstablegap, beta2floor and unmatchedlongrunbudgets prevent identification of unique necessary m/v/history mediator.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · WEAK
- latest evidence · 同θ/m/v/step的N2映射对比与固定分母完成；ALL对比/边际MC尺度约.48–.62，固定分母后不明确消失。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 未确认总体即时漂移，不识别长期历史必要性。
- next discriminating step · 仅在明确定义的新状态假说下预注册健康保留干预。
- sources · ["N2_FIXEDPOINT_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q5 · 非 Adam 机制是 exposure/repetition/coverage/order/geometry 中哪一个？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · FullWR/PERM/ORDER all4Adam/SGD controlsandfinalrawsampler/coverage/weight auditscomplete. FixedE,N enforcesR=E-U>=max(0,E-N); SBsmallE>N preventsfixedquota/supportzero-repeatcontrol. PERMchangescoverage/dependenceandretainsrepeats; ORDERjointlychanges tailclock. CannotassignuniquenecessarynonAdammediator.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · MEDIUM
- latest evidence · 固定quota的域计数份额小，q trace和全程q性能差保留；N3局部作用小。不同路径仍可共同解释。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · quota改变批内依赖/高阶矩，不唯一分解order/repetition/coverage。
- next discriminating step · 选择一个可操纵剩余解释另立估计对象；不强求唯一中介。
- sources · ["DOMAIN_COUNT_COUNTERFACTUAL.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q6 · shared/private parameter 是否必要？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · All12minimallocalcontrolscomplete: CpositiveAUCscreenE10/E40, E40loss/Jconflictpreventscompletefrozengate; conditionalfulltrainingNOT_TRIGGERED. Currentlocalpathwayeffectnotunique/long-termnecessity.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · MEDIUM
- latest evidence · N3双路径/多draw及独立seed完成；embedding/E10四项MC达标但实际/方向门槛失败，N4未触发。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 未运行长期拓扑，不是拓扑阴性或共享必要性证明。
- next discriminating step · 保持长期未知；新拓扑假说需新的独立局部/长期依据。
- sources · ["C_LOCAL_AND_TOPOLOGY_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q7 · domain size 是否解释 effect？
- historical status · BOUNDARY
- historical conclusion · Under fixed p,q,N example budget and WR sampling, uniform exact aliases change nominal pool size but not empirical input/label distribution, gradients, optimizer updates or trajectory law. Nominal alias count is not a sufficient explanation of SB-SN.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · WEAK
- latest evidence · N0及新模型按N、baseline、标签率、task和阶段分解；严格小域双赢/大域损伤不稳定。没有新真实支持N干预。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · N、p、输入/标签、自然难度共变；原alias大小结构边界保持。
- next discriminating step · 真实独立支持量试验须另定义J；复制行不作为新支持。
- sources · ["METRIC_AND_POPULATION_DECOMPOSITION.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q8 · domain difficulty 是否解释 effect？
- historical status · BOUNDARY
- historical conclusion · All4severitycomparisonsatmatched50/200/50/350complete. Targetd2SNmeanAUC decreaseswithseverity, butE50mildSNlossimproves andqgapnonmonotonic/stagedependent. Onefixednestedmaskper split, changesfeaturelaw/J_c, notpurelatentdifficultycause.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · WEAK
- latest evidence · 新结果不把小域等同困难域；ML最小域下降与最大域略改善，baseline不随N统一单调。原mask敏感性仍限定corruption。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · N5-D未触发；自然难度唯一因果仍未知。
- next discriminating step · 只有明确难度因果主张才多mask实现/独立optimizer seed。
- sources · ["FINAL_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q9 · task/domain imbalance 是否解释 effect？
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · Threephysicaldomains jointlyconfound input/labelpopulation,size,positiveprevalence,p,baselineperformance andmodelpaths; q isintervenedbutthesefactorsarenotindependentlyassigned. Trainingseeds donot create new domainpopulations.
- status at 2026 10 18 · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- latest review tag · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- evidence strength · WEAK
- latest evidence · N2限定计数波动，N0/N1/N5报告人口与任务；同一自然域N下两task可异向。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 三个自然域不分离N/p/标签/输入/baseline，seed不增加域因子水平。
- next discriminating step · 独立分配候选因子，不做三个域的高自由度因果回归。
- sources · ["FINAL_domain_context/domain_task_baseline_population_context.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q10 · validation selection 是否改变结论？
- historical status · BOUNDARY
- historical conclusion · AllfrozenAUC/loss/early/fixedselection andcommonSN/SBchosenrulescomplete. Selectionmodifieseffectsize/sign andpopulationQ32; fixed/pre effects remaininconfigurations. Frozennewtest confirmationseparatelyQ2.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 固定E10/20/50/100、selected、AULC与三权重均保留；ML选轮约11–21轮，E100 own正而selected负。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 选择人口最优与test/不同权重排名不可互换。
- next discriminating step · 保留预注册主estimand及全部反向读数。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q11 · 是否跨环境成立？
- historical status · BOUNDARY
- historical conclusion · Requiredsecond-environment4seedSGD.3same-objective qcomparisoncomplete, no stableadversemacroprimaryreplication. MLearly1..16+.0013913positive1negativeCI[-.000131,.003849], selected+.000241CI[-.001222,.001127]. KRcalSGDatjoint16+.000078also3positive1negative, so ownwindow37/16oppositesignsnotisolateddatasetflip.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 固定subset2022的ML八optimizer seed完成，selected两估计对象均8/8负，与历史耦合subset/SGD配置不是相同实验。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 两环境bundle与进度共变；只识别该固定ML人口下稳定性。
- next discriminating step · 需要单一环境driver才做同框架单因子改变。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q12 · SAF/D3/AdaTask 是否覆盖？
- historical status · BOUNDARY
- historical conclusion · D3/SAFfulllearnedweightstargetchange(STRONGformulaboundary). TaskAdamcomponentatfixed.003doesnotremoveq-sensitivity(MEDIUMscopedempirical). Genericimportance-samplingvariance/speed,order/memoryandreshufflingalreadyhavepriorcoverage. Neitheruniversalcoverage nornewMDMTmechanismidentifiedbythesealone.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 八篇原文逐公式对照完成；D3/SAF一般改变J，AdaTask组件旧结论不冒充完整方法，EMS/MIS覆盖通用采样思想。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 有限检索不证明新颖性穷尽，也未训练完整方法性能基线。
- next discriminating step · 具体方法候选出现时再公平完整baseline。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

