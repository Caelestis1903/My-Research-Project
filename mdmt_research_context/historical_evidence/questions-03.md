# Q1–Q53 问题去向 · 3/4

### Q25 · existing literature 是否已经覆盖“same objective + different q + MDMT trajectory”机制？
- historical status · BOUNDARY
- historical conclusion · D3/SAFfulllearnedweightstargetchange(STRONGformulaboundary). TaskAdamcomponentatfixed.003doesnotremoveq-sensitivity(MEDIUMscopedempirical). Genericimportance-samplingvariance/speed,order/memoryandreshufflingalreadyhavepriorcoverage. Neitheruniversalcoverage nornewMDMTmechanismidentifiedbythesealone.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 原文对同目标采样/协方差/顺序/状态及MIS/EMS的直接覆盖已对照；本轮不将MDMT应用名称当创新。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 有限检索不是穷尽；新颖方法尚未被实测授权。
- next discriminating step · 未来具体主张逐公式/假设/估计器比较。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q26 · D3/SAF 的 objective change 是否使其不能作为 mechanism-equivalent prior work？
- historical status · RESOLVED
- historical conclusion · Published D3 DBO and SAF learned sample weights generally change the empirical target measure and are not mechanism-equivalent to objective-preserving SN/SB. Constant-weight degenerations disable their studied mechanism. This does not establish that either method cannot improve metrics.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 完整D3/SAF一般改变目标的公式边界保持，原文核对完成。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不推断其完整方法效果差，也不把退化常权版冒充原方法。
- next discriminating step · 只有性能问题需要完整等预算基线。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q27 · AdaTask 的 optimizer-state intervention 是否能消除 sampling effect？
- historical status · RESOLVED
- historical conclusion · Auditedsame-objectiveTaskAdamcomponentfixedLR.003 doesnoteliminateq-sensitivityinthisconfiguration: earlyjoint14gap-.00783937 3negative1positiveCI[-.014013,-.001666], actualfinalmatched50/100/50/50gap-.01916006all4negative. Selectedgapandmitigationinteractionsuncertain, nozero/equivalencestatement.
- status at 2026 10 18 · RESOLVED
- latest review tag · HISTORICAL_FROZEN
- evidence strength · MEDIUM
- latest evidence · 旧同目标AdaTask固定组件未消除q敏感性的RESOLVED原样保留；本轮未重训完整AdaTask。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 旧组件/LR结果不等于完整方法调优失败。
- next discriminating step · 有真实完整方法候选比较才公平对称调参。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q28 · routing 的 stop-gradient 边界
- historical status · BOUNDARY
- historical conclusion · Same expected loss values and same expected graph gradients are preserved; no claim this graph computes the ordinary total derivative through routing. Do not silently restore missing path.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · routing_input_detached及原forward始终保持，config/source SHA冻结。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 同图graph-gradient身份不等于恢复routing的普通总导数。
- next discriminating step · 移除detach属于新架构实验，不作为旧错误修复。
- sources · ["GLOBAL_MODEL_AND_PROTOCOL_FREEZE.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q29 · 参数块名称与实际共享支持
- historical status · RESOLVED
- historical conclusion · R/towers cell-private; slots domain-specific/task-shared; C/E tensor sharing across6cells. Correct necessity interventions accordingly.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · C/E共享、R单元私有及P混合的真实坐标支持沿用；N3参数计数和实际更新范数完整。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 张量名称、实际梯度支持与共享必要性不同。
- next discriminating step · 未来拓扑必须按真实支持设计。
- sources · ["N3_development_summary/parameter_counts.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q30 · Adam 学习率赢家位于网格下边界
- historical status · BOUNDARY
- historical conclusion · Finite-grid winner established by frozen rule; global LR optimality not identified and not claimed.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 新四点对称网格含低邻点；KR Adam .01/SGD1.0为上边界赢家，ML SB .0003为下边界赢家，均不扩网格。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 预设网格不证明连续全局最优。
- next discriminating step · 未来边界邻点属于新预注册调参，不改本轮结果。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q31 · pilot 与 finalist 种子重合
- historical status · BOUNDARY
- historical conclusion · All4 selected optimizer/pilotseed pairs have matching initialization/data/source metadata and exact20epoch draw prefixes in formal SN confirmation. Fresh processes do not supply independent tuning-validation seeds. Four-seed contrasts and CIs are conditional on frozen LR; fixed-reference results are retained separately.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 新调参2030/31与正式2032–39不重合；N3提名2032–35与确认2036–39分开，复用别名不计新n。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 仍是条件所选LR确认，不估计完整外层选择方差。
- next discriminating step · 保持分离与来源索引；不重做旧配置。
- sources · ["PRETEST_TRAINING_STAGE_CLOSURE.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q32 · 历史固定 SGD 数字变化来自哪里
- historical status · RESOLVED
- historical conclusion · The apparent fixedSGD v2-v3 selected-effect discrepancy is generated by changing evaluation population plus a small epoch-reselection component, with zero measured trajectory/numerical contribution. It is not a new training implementation failure.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 原fixedSGD读数差源于评价人口/小选轮差的结论保持；N0同预测三权重和新轮明确split。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不重新解释为旧训练数值错误。
- next discriminating step · 保持来源/人口/时钟，不重训旧轨迹。
- sources · ["METRIC_AND_POPULATION_DECOMPOSITION.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q33 · 只用 SN 调 LR 的估计对象
- historical status · BOUNDARY
- historical conclusion · Current claims are conditional commonLR sampling contrasts. No separate SB-optimal tuning or globally optimized SN/SB superiority is established or claimed.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · MEDIUM
- latest evidence · 同时给common eta q干预与等预算own估计对象；KR模型相同复用，ML ownSB .0003与common .001不同且均实际确认。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 有限网格性能不等于全局优化；own跨LR差不作纯q机制。
- next discriminating step · ML晚期优势以同LR新seed格证伪。
- sources · ["FINAL_COMPARISONS.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q34 · 一阶矩遥测混入二阶矩范数
- historical status · RESOLVED
- historical conclusion · 原exp_avg是sqrt(||m||²+||v||²)，8个实际Adam/AdaTask状态块独立核验后，最终254归档快照756800行全部刷新，compact1016组；序列化范数公式最大相对误差3.324e-11，原mixed与corrected m最大相对差99.973%。训练更新/预测/指标不受影响，无需重训。
- status at 2026 10 18 · RESOLVED
- latest review tag · HISTORICAL_FROZEN
- evidence strength · STRONG
- latest evidence · 原corrected_m_norm/v_norm修复及无训练改变结论保留，本轮不再全量刷新遥测。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 范数修正不识别状态因果。
- next discriminating step · 无需新增训练或工程审计。
- sources · ["原original_registry_entry证据链", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q35 · 稀疏遥测 lag 与真实 step lag
- historical status · RESOLVED
- historical conclusion · Cross-epochtelemetrylags measuregapsinobservations, not actualoptimizersteplags. Existinginitial50readoutnowusesonlybatch>=lag andcounts5/4/1 within6firstbatches. No performance/trainingchange. No causalconclusionhadused unfilteredlags.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 本轮保留真实optimizer step与锚计数；N3每draw从同状态重置，不将draw序列称连续记忆lag。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 没有新的连续步相关性/长期记忆证明。
- next discriminating step · 仅有具体时间相关假说才预设连续步窗口。
- sources · ["N3_DESIGN_ADDENDUM.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q36 · onset 程序不提供全族错误率保证
- historical status · BOUNDARY
- historical conclusion · Theprespecifiedclassifierisreportedasanoperationaldefinitiononly. No simultaneousFWER guarantee orproof ofabsenceofoverfit. Frozenbudget/thresholdsunchanged; earlyfixedhorizoncontrastsremainvisible.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 新主端点采用外部E10/20/50/100与AULC，不作全局onset/FWER保证。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 原操作性onset不是过拟合不存在证明。
- next discriminating step · 只有提出全局onset命题才校准同时程序。
- sources · ["FINAL_READOUT_PRETEST_REVIEW.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q37 · IID 批次置换与课程策略
- historical status · BOUNDARY
- historical conclusion · Equal-cardinalityIIDnondatadependentpermutationhasinvariantjointlaw, butactualwholeORDERincludesone shorttail(Q38), so theorem cannotestablishfullproductiondistributionequivalence. Existingexperimentvalidlyreadsconditionalrealizedfull-batch-set sensitivity only.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 本轮没有数据依赖课程策略实验；原随机ORDER条件路径结论保留。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · IID等长置换同分布不能证明课程收益；尾批因素原样保留。
- next discriminating step · 若策略成为目标另预注册独立确认。
- sources · ["CONDITIONAL_BRANCH_DECISIONS_PRETEST.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q38 · ORDER 也移动短尾批次
- historical status · BOUNDARY
- historical conclusion · FinalORDER1000armepochs/964tailmovesverified (old286/300 +new678/700), all4200epochs205800batchweightsandORIGINALtail-last verified. Samecontentmultisetdoesnotisolatepurecontentfromsize-clock.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 原短尾移动964/1000事实保留，新完整训练均保留尾40052(KR)/23660(ML)。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 本轮没有分离纯内容与size-clock的新ORDER分支。
- next discriminating step · 需要纯顺序主张时尾固定/移动分别处理。
- sources · ["FINAL_TRAINING_RUN_LEDGER.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

