# 09｜结果报告、证据账本与研究上下文更新

## 1. 交付状态与基本规则

本目录交付的是 `PLANNED_NOT_EXECUTED` 的正式方案。数学推导、源码核对、方案审阅和轻量数值恒等式核验属于规划验收；它们不代表CCT实现已经通过GPU测试，也不代表任何新训练已完成。本次仅提交规划包，不向既有实验索引写入新性能结论。

未来执行时每条run有独立状态：`PLANNED`、`RUNNING`、`COMPLETE_VALIDATION`、`REUSED_EXACT`、`RECONSTRUCTED`、`FAILED_TECHNICAL`、`PAUSED`、`NOT_TRIGGERED`、`USER_STOPPED`。最终Test另记 `SEALED`、`FROZEN_PENDING_AUTHORIZATION`、`AUTHORIZED`、`COMPLETE`，不把Validation完整与Test未授权合并成“实验未完成”。

证据单位为训练seed。匹配对照、同轨迹读出、派生指标、开发复用、诊断克隆和物理重试分别登记。所有主表同时保留负结果、数值失败和未触发阶段，不能仅导出胜出版本。报告先给能够支持研究决策的结论，再列支持它的直接证据、适用范围和下一步。

## 2. 文件结构与唯一身份

代码放 `experiments/cct_20261130_v3/`，运行证据放 `artifacts/cct_20261130_v3/`，报告放 `research_reports/cct_20261130_v3/`。每条run的子目录为 `runs/{dataset}/{method_id}/{role}/seed_{seed}/{run_id}/`，role是 `dev`、`matched`、`competitive`、`sensitivity`、`conditional`、`refinement` 或 `cross_backbone`。B01/B02的主role为 `published`。物理尝试在其下另设 `attempt_{attempt_id}`；别名指向唯一完成run，不复制指标伪造新实验。

`run_id`由规范化科学配置、dataset、seed和source/data/projection/pair/view/selection身份生成；ID字符串本身不进入模型、pair或投影RNG。算法参数尚未从开发结果解析时仅有plan slot ID，不能提前冒充已冻结run。所有浮点参数写数值，哈希使用明确的规范JSON序列化，记录版本，不依赖无序字典或Python hash。

### 2.1 必交的研究级产物

| 文件 | 必须包含的内容 |
|---|---|
| `SOURCE_AUDIT.json`, `DATA_AUDIT.json`, `PARAMETER_MANIFEST.json`, `RNG_MANIFEST.json` | 03/10列出的真实源码、预处理、人口、参数分组及随机流身份；源码差异的实质影响 |
| `IMPLEMENTATION_REPORT.md`, `IMPLEMENTATION_REVIEW.md`, `CHECK_RESULTS.json` | 公式到函数映射、独立review、阻断项关闭、单元/等价/恢复/真实batch检查的实际结果 |
| `DEV_ROSTER.json`, `DEV_RESULTS.json`, `HPO_SELECTION.json` | 所有开发配置、完整50轮结果、选择/退化/技术失败、实际预算与reuse |
| `MATCHED_CONFIG_FREEZE.json`, `COMPETITIVE_CONFIG_FREEZE.json`, `REFINEMENT_FREEZE.json` | 分角色完整数值配置；原始C05身份永久保留；不能用competitive参数覆盖matched |
| `FORMAL_ROSTER.json`, `RUN_LEDGER.csv`, `ALIAS_MAP.json` | 必做与条件槽位、依赖、五seed覆盖、真实完成身份、条件触发证据与去重映射 |
| `SELECTED.csv`, `SIX_CELL.csv`, `EPOCH_METRICS.csv` | 选点、六格及完整逐轮Validation；Online/EMA独立，LL随AUC选点 |
| `PAIRED_SEED.csv`, `PAIRED_SUMMARY.csv` | 每个预注册对照的五seed原值、均差/SD/方向数/区间/逐格保护，不仅p值 |
| `MAIN_SELECTED.csv`, `MAIN_PAIRED.csv`, `MECHANISM_SELECTED.csv`, `ORGANIZATION.csv` | 从上述规范表导出的主方法、机制、粒度分表；保留来源主键 |
| `FACTORIAL_SEED.csv`, `FACTORIAL_SUMMARY.csv` | 总套件与历史组件两张三因子表；同seed二阶/三阶交互和读出相关性说明 |
| `RESOURCE.csv`, `BUDGET_LEDGER.json` | 训练、验证、诊断、HPO、search、重放、恢复与推理分项；真实开销和别名复用 |
| `MECHANISM_REPORT.md`, `FINAL_REPORT.md`, `NUMERICAL_APPENDIX.md` | selected优先的结论、必要机制、实际算法选择和全部数值索引 |
| `DECISIONS.json`, `CONDITIONAL_GATES.json` | 每个问题的结论、证据层、参照、阈值、适用范围、执行或不执行的下一步 |
| `VALIDATION_FREEZE.json`, `FINAL_TEST_ROSTER.json`, `TEST_ACCESS_LOG.jsonl` | 冻结候选/超参数/评价规则/模型状态、授权依据和实际Test访问记录 |
| `FINAL_REVIEW.md`, `CONTEXT_UPDATE_MANIFEST.json` | 独立结果核对、报告与原始表一致性、上下文更新的experiment ID及内容hash |

Test未授权时不生成空数字或伪Test表：交付完整Validation报告，`TEST_ACCESS_LOG`记录零次访问，清单标明等待授权。Test完成后新增同schema的 `TEST_SELECTED.csv`、`TEST_SIX_CELL.csv`、`TEST_PAIRED_*.csv`，不覆盖Validation表。

### 2.2 三张核心表的字段

`SELECTED.csv`一行对应一条逻辑run的一个readout/一个split：

`study_id, experiment_id, method_id, role, dataset, seed, backbone, readout, split, source_status, run_id, alias_of, config_hash, source_hash, data_hash, model_hash, selected_epoch, selected_global_step, selection_metric, selection_value, macro_auc, macro_logloss, traffic_auc, traffic_logloss, pooled_task_mean_auc, pooled_logloss, test_authorization_id`。

`SIX_CELL.csv`的主键是在上述run/readout/split下加 `domain_id,task_id`；列出 `count,positive_count,positive_rate,auc,logloss`。Domain/Task宏表由六格产生，不手工录数。Traffic权重来源写 `split_population`；固定Train权重的辅助版另设metric key。

`PAIRED_SEED.csv`包含 `comparison_id,method_run_id,reference_run_id,dataset,seed,role,readout_method,readout_reference,split,selected_epoch_method,selected_epoch_reference,delta_macro_auc,delta_macro_logloss,delta_d0t0_auc,...,delta_d2t1_auc,all_cells_protected`。六格保护在五seed均值层最终裁定，单seed列只用于描述。`PAIRED_SUMMARY.csv`记录 `n=5,mean,sd_ddof1,ci95_lower,ci95_upper,n_positive,n_negative,n_tie,minimum_cell_mean_delta,threshold_used,decision_status`。

缺失值使用明确NA和原因，不用0替代。缺seed时标 `INCOMPLETE`，不能先用n<5的平均进入正式排名。数值表保留足够精度（至少float64无损JSON或CSV 17位有效数字）；正文统一6位小数，裁定使用未四舍五入原值。

## 3. 报告章节与主图

`FINAL_REPORT.md`按如下顺序成文：

1. **当前结论与方法选择。** 原始CCT是否超过PAIR、Clean EMA、Gaussian EMA，哪些改进值得保留，是否达到最强发表模型目标；先说比较对象和证据状态。
2. **协议与来源。** 两数据、自然人口、五seed、50轮、选点/LL口径、同轨迹EMA、开发暴露、原样/适配/重构身份、Test授权状态。
3. **主性能。** 原始M3oE、Clean EMA、Gaussian EMA、PAIR_CCT、原A21及匹配PAIR、C07、原始CCT、无PAIR CCT与发表基线的绝对值和配对差。
4. **历史信息与使用方式。** matched表先区分历史内容和传输方向，competitive表比较允许调优后的实用竞争力；replay/KD真实剂量和成本同表。
5. **MDMT组织与参数作用。** 原生四粒度、H10–H13匹配来源池、P01–P05；已触发H20独立解释均值混合与斜率异质性。
6. **Gaussian/EMA组合与最终结构。** 两套三因子分解、具体修订选择、重复配置alias、固定epoch与独立selected的边界。
7. **稳健性、跨骨干和资源。** K/M/历史时标/投影salt，满足条件后的两骨干，显存/RAM/时间/推理开销。
8. **数学、实测作用与机制解释。** 引用06的同状态真实Adam更新、训练图/真实前向Jacobian区分、历史预测与selected的联系；不以中间指标代替性能。
9. **研究决策与适用条件。** 保留/简化/终止的具体算法构成，哪些问题已解决，哪些开放问题确实会影响下一步。

主图保持可复核：selected五seed配对差与CI；六格均值差和−.001保护线；标出每臂自身最佳点的50轮AUC/LL曲线；历史预测/系数/反转/实际更新剂量的前期轨迹；来源格×接收格的真实Adam影响；四粒度性能与成本；Gaussian/CCT/EMA交互。每图保留底表、生成脚本、轴标签、单位和source hash。使用标准绘图库输出SVG/PNG；不使用生成式图像表示数值。

## 4. 结论措辞与决策账本

每个判断写入 `DECISIONS.json`，字段为 `question_id,evidence_level,claim_layer,claim,comparison_ids,source_tables,scope,decision,required_next_action,optional_open_question`。证据强度沿用仓库 `STRONG/MEDIUM/WEAK`，claim_layer区分 `MATHEMATICAL_IDENTITY`、`EMPIRICAL_PERFORMANCE`、`CONTROLLED_UPDATE_EFFECT`、`MECHANISTIC_INTERPRETATION`、`GENERALIZATION`。

例如，q与p协方差等价、格内a零和、signed项对margin的导数符号是数学结论；C05−C02五seed增益是经验组件结论；同状态ON/OFF的真实Adam位移是受控局部作用；“收益来自抑制特征方向过度置信”需要对应控制及长期端点。某一解释仍未区分时，只收窄该解释，保留已经明确成立的性能或局部作用结论。

原始CCT失败但非负历史重加权成功时，报告“历史关联信息有价值，当前较优使用方式是非负重加权”，保留原始结果；若当前置信度/方差正则已经达到同类收益，则选择较简单形式并缩小历史必要性的主张。所有方法均未胜强底座时，完成规定报告并终止这条方法扩张，不追加无关网络或无限诊断。

AUC与LL出现取舍时按各自数值判断，不把LL下降改称排序提升，也不因LL上升抹掉稳定AUC收益。未达到+.002但五seed方向稳定且保护线通过时，按08记稳定小增量；对最强发表模型不足+.003时保留已成立组件结论，不宣称达成强方法目标。

## 5. 研究上下文更新

执行阶段分配统一实验编号：读取当时01中的最大已用EXP编号并加1，不复用历史空号，不在本规划预占编号。把 `study_id=cct_20261130_v3` 与实际EXP编号写入 `CONTEXT_UPDATE_MANIFEST`；C00/H20等是该研究内arm ID，不冒充全局EXP编号。

更新前先验收source、split、readout、五seed、对照和六格，再原子追加以下内容：

| 上下文文件 | 追加内容与限制 |
|---|---|
| `01_AI_EXPERIMENT_INDEX.md` | 一行实验干预/对照/主结论及报告链接；“当前可决策结论”只更新已有充分证据的条目。阶段未跑仅标planned，不填结果。 |
| `02_AI_EXPERIMENT_DETAILS.md` | 原始CCT定义、完整训练身份、matched/competitive角色、矩阵和实际完成情况；主要对照、受控机制、六格取舍、限制和后续决策。 |
| `03_EXPERIMENT_RESULTS.md` | 两数据五seed主selected绝对/配对数、Online/EMA、六格保护、LL、关键交互、资源与完整CSV路径；Validation/Test明确分节。 |
| 人类综述文件 | 只写本研究新增段落，不获取或读取旧内容；段落来源是已经验收的本研究报告，不推断该文件已有叙事。 |

AI不读取、搜索或批量加载 `mdmt_research_context/04_HUMAN_RESEARCH_REVIEW.md`。对已在工作树存在的文件，用只追加方式写入预先生成的 `HUMAN_REVIEW_APPEND.md`，例如二进制append打开目标并写入该fragment；不调用read/get，不回显旧内容，不借审阅要求绕过限制。用其他三个上下文与update manifest验证同一EXP编号；避免重复追加依靠manifest的fragment hash，而非读取04去重。若目标不在允许工作的本地树，保留已完成fragment和 `PENDING_WRITE_ONLY_APPEND` 状态，不下载被禁止读取的旧文件。最终交付明确该单项状态。

新增研究结果修订旧结论时保留旧实验本来的分割、协议和有效现象。尤其不能把EXP080 Test阳性与EXP083同协议Validation反向简单改写为“旧A21不存在收益”，也不能借旧Test结果替本轮选参。原始C05、负结果和未触发扩展的身份长期保留。

## 6. 最终独立核验与交付

结果reviewer与实现者、主要分析者独立，核对主表从原始epoch记录重选、五seed配对、六格保护、LL同点、配置/模型hash、Test权限、HPO与训练成本、conditional gate和上下文引用。只补会改变结果或算法选择的缺项，不把开放机制问题变成无限验收门。

交付须包含真实提交链接、各阶段完成数量、精确复用数量、技术失败、未触发项、最终算法形式、当前可以接受的结论和下一步。禁止把计划预算写成实跑数量，把短测试写成完整训练，把named RAM曾存在写成现在可读，或把冻结前访问Test写成合法最终评价。

完成标准：原始CCT和42个必做版本都有完整五seed结果或明确技术阻断；规定竞争表完成；已触发扩展完成；两套因子表/MDMT/成本/选点证据可追溯；研究决策与上下文一致。Test尚无授权时，完整Validation交付与冻结清单就是当前授权范围的完成状态。
