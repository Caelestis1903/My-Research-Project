# Q1–Q53 问题去向 · 4/4

### Q39 · GPU 跨预算前缀数值复用
- historical status · RESOLVED
- historical conclusion · ActualGPU100->CPU50 full1000/200 arrays within1e-12; all4000epochchoices,onsets/selected/budgets exact. SourceRNG/epochseparableformula andactualcrossT support literal-parent-cache reuse; no approximate ornew bootstrap replicates.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 同配置父轨迹/别名复用不计新seed；每formal100纯model和7200预测模型SHA对应实际核验。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不推断所有CPU/GPU普遍bit相同。
- next discriminating step · 保持producer/model/pred索引，不重复prefix作为新证据。
- sources · ["TEST_READOUT_VALIDATION.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q40 · 状态消融的健康、幅度和学习进度
- historical status · BOUNDARY
- historical conclusion · UnderfixedLR.003 beta2zeroall4ownfinalbothqdiagnosticAUC=.5 withlargeLL/J; m-onlylearnsovertimebutlagsnativeAUC, whileLLcanimprove. Healthyv-onlycounterexample: fixedE50bothqabsoluteAUCimproves4/4yetgapinteraction3negative1positive; original22gapattenuation4positivechieflySNdegradation. Gapcollapsealonecannotidentifynecessaryhistoryorhealthyrescue.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 未重做破坏性beta2=0；N3使用原生状态的块norm×direction四格、实际范数与绝对AUC/LL/J。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · floor/gap修复不证明历史必要性；一步健康不代表长期。
- next discriminating step · 有新状态假说才健康保留长期控制。
- sources · ["C_LOCAL_AND_TOPOLOGY_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q41 · 自身早期窗口造成的环境表观翻转
- historical status · BOUNDARY
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 固定外部早期窗口且并列KR49步/ML5步每epoch；ML own早期负与晚期正的反例保留。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 同epoch、相同J或相同AUC均不消除环境bundle差异。
- next discriminating step · 未来明确外部steps/暴露estimand，不能同时匹配不同N的两钟。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q42 · 全局等范数没有隔离角度与块尺度
- historical status · NOT_IDENTIFIABLE_WITH_CURRENT_DESIGN
- historical conclusion · Globalnormequivalence isonescalarconstraint anddoesnotfix4blockmagnitudes. Existinginterventions jointlychangeangles/blockscales andlackcrossedcounterfactuals; whole-state local effects identified, pure-angle contribution not uniquely identified.
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 逐块交叉幅度/方向四格和交互已实际测量，方向未定义预设处理；实际落地范数/目标误差保留。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 单个全局范数不能隔离块尺度；局部方向作用仍非唯一长期原因。
- next discriminating step · 本轮局部实际门槛失败，长期拓扑未知。
- sources · ["N3_confirmation_summary/actual_block_update_norms.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q43 · MovieLens 的 seed 同时改变训练子集
- historical status · BOUNDARY
- historical conclusion · MLfourpairedseedreplicates jointlyvarytrainingsubset andoptimizationrandomness, withfixedvalidation. Report uncertaintyoverthiscoupledpipeline, notpurefixedtrainpopulationoptimization. Same-seedobjective-equivalentqcomparisons remainvalid.
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 固定subset_seed2022及行/分半SHA，独立optimizer2032–39；同人口优化随机性新24formal完整确认。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 未交叉多个subset，不能分解旧耦合总体方差。
- next discriminating step · 只有子集方差仍用于主张时才3subset×4optimizer交叉。
- sources · ["N5_confirmation_validation.json", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q44 · 破坏性控制改变共同早期窗口
- historical status · BOUNDARY
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 本轮外部窗口不由失败arm决定，未以beta2=0等破坏臂缩短共同早期问题。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 保留旧破坏控制/窗口边界。
- next discriminating step · 始终比较固定外部时钟及绝对健康。
- sources · ["FINAL_READOUT_PRETEST_REVIEW.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q45 · 长时钟读数只有预算条件下的部分种子支持
- historical status · BOUNDARY
- status at 2026 10 18 · RESOLVED
- latest review tag · RESOLVED
- evidence strength · STRONG
- latest evidence · 新120条全H100，各正式组8seed均有E100；旧N0 E100只有1–2seed的资格不更改，H200未触发。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 旧非随机缺失不能补成四seed；未触发更长预算不等于阴性。
- next discriminating step · 每端点继续给实际n/模型支持集。
- sources · ["FINAL_TRAINING_RUN_LEDGER.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q46 · 局部C的AUC阳性与loss/J冲突
- historical status · BOUNDARY
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 新N3 full embedding独立AUC小正、LL/J多数改善，但方向残差J/LL不统一、实际门槛失败；旧C阳性及loss冲突保留。
- excluded explanations · 见所引报告的干预或算术证据。
- remaining uncertainty · 不把attenuation接近SN称绝对健康，也不倒改旧联合门槛。
- next discriminating step · 保留多度量/路径/阶段反例；长期拓扑未触发。
- sources · ["C_LOCAL_AND_TOPOLOGY_ANALYSIS.md", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE

### Q47 · 宏评价、train-p与test-p评价的反转由哪些cell贡献？评价权重变化与域内人口变化如何区分？
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · N0同预测权重精确反转；新ML own macro−.010875、train-p+.000744(区间在±.003)、test-p−.013586。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · 权重算术已识别；不同split域内人口因果仍未识别。
- next discriminating step · 如要求人口因果，固定权重并独立操纵/抽样域内人口。
- sources · ["METRIC_AND_POPULATION_DECOMPOSITION.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q48 · 短pilot选出的LR赢家是否只优化早期速度，且双方等预算调参后采样差距是否保留？
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · KR H10/H100共同LR赢家不同；独立确认全量预算；ML own E100+.021145(8/8正)而selected−.010875(8/8负)。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · 有限网格/外部预算/选轮不同，own跨LR不是纯q。
- next discriminating step · 新独立seed固定ML人口完整q×LR(.0003,.001)，证伪纯LR/进度解释。
- sources · ["Q_LR_BUDGET_RESPONSE.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q49 · 域计数波动相对于域内样本噪声贡献多少，固定域配额是否改变downstream采样效应？
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 固定点计数项.001297%–.105936%，quota后约2倍trace保持；全程quota q差−.009191但I_quota−.003988 CI跨0。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · 固定点排除计数主导；长期不是纯trace中介，绝对lift未确认。
- next discriminating step · 后续仅针对具体剩余依赖/分布解释，不能用gap变化推断纯计数。
- sources · ["DOMAIN_COUNT_COUNTERFACTUAL.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q50 · C局部作用来自哪些子模块、幅度/方向及其交互？共享拓扑的长期作用是否成立？
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · MEDIUM
- latest evidence · 开发一次提名embedding/E10，独立两路径full各4/4正约3e−5；方向/实际界失败且MC达标，不补64；N4未触发。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · pointwise实际界结论限当前状态；长期拓扑未知。
- next discriminating step · 保持未触发状态，未来新假说单独预注册。
- sources · ["C_LOCAL_AND_TOPOLOGY_ANALYSIS.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q51 · 在相同theta、m/v历史及step下，Adam瞬时非线性是否把不同梯度分布映射为不同平均更新？
- status at 2026 10 18 · INCONCLUSIVE
- latest review tag · INCONCLUSIVE
- evidence strength · WEAK
- latest evidence · 同状态原生Adam/固定滞后分母/单位eta仿射SGD全部计算；原生ALL q对比/边际MC尺度.479–.624，固定分母比例.911–1.054。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · 边际RMS不是CI，有限bank非零范数不确认总体均值漂移；历史必要性未知。
- next discriminating step · 只有该均值问题成为核心时预注册向量/投影精度及固定draw预算，不增draw追阳性。
- sources · ["N2_FIXEDPOINT_ANALYSIS.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q52 · EMS/variance-adapted LR与MIS/OMIS现有工作是否已覆盖最直接的候选解释和方法？
- status at 2026 10 18 · BOUNDARY
- latest review tag · BOUNDARY
- evidence strength · STRONG
- latest evidence · 八原文逐式覆盖IS/variance、bucket、memory/order、EMS及MIS通用方案；D3/SAF目标不同等边界明确。
- excluded explanations · 以对应最终报告中明确反证/算术界为限
- remaining uncertainty · 有限检索不证穷尽；无新方法candidate/完整性能baseline声明。
- next discriminating step · 具体候选出现时比较对应原工作与公平调参成本。
- sources · ["LITERATURE_COVERAGE.md", "FINAL_NUMERIC_FINDINGS.json"]
- executed status · COMPLETE

### Q53 · KR无动量SGD共同eta的selected宏AUC q效应在±.003实际界内是否足够精确？
- status at 2026 10 18 · INCONCLUSIVE
- latest review tag · INCONCLUSIVE
- evidence strength · WEAK
- latest evidence · 区间同时包含实际伤害−.003与收益+.003，当前不支持等效或确认改善/损伤；不加seed直至显著。
- excluded explanations · 不是缺失H100或调参seed复用造成的n不足；轨迹完整且调参/正式分离。
- remaining uncertainty · 小n优化随机性和seed尾部变异；固定test人口条件的区间也不估计自然人口泛化。
- next discriminating step · 下一轮先指定置信宽度/实际界、样本预算和分布稳健性分析，再做独立确认；当前闭合，不追加seed搜索阳性。
- sources · ["FINAL_performance/primary_common_eta_Holm.json", "FINAL_performance/paired_seed_endpoints.csv", "FINAL_ANALYSIS.md"]
- executed status · COMPLETE_CURRENT_ROUND

