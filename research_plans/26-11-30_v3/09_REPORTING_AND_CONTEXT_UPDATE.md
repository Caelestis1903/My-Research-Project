# 09｜结果报告、证据账本与研究上下文更新（精简版）

## 1. 交付状态与基本规则

每条 run 有独立状态：`PLANNED`、`RUNNING`、`COMPLETE_VALIDATION`、`REUSED_EXACT`、`RECONSTRUCTED`、`FAILED_TECHNICAL`、`PAUSED`、`NOT_TRIGGERED`、`USER_STOPPED`。最终 Test 另记 `SEALED`、`FROZEN_PENDING_AUTHORIZATION`、`AUTHORIZED`、`COMPLETE`。

统计单位为训练 seed（5 seeds）。所有主表同时保留负结果、数值失败和未触发项，不能只导出胜出版本。

## 2. 文件结构与核心产物

代码放 `experiments/cct_20261130_v3/`，运行证据放 `artifacts/cct_20261130_v3/`，报告放 `research_reports/cct_20261130_v3/`。只在完整物理训练身份相同的情况下复用轨迹；run ledger 同时保留不同 `family_id/method_id/role/config_id/dataset/seed` 的逻辑槽和 `alias_of/run_id` 映射。`selection_hash` 记录 `protocol.json` 与 `experiment_matrix.json` 的已注册选参配置作为溯源，不对选参代码字节做强制过期拦截；训练源码或已存在依赖内容变化则产生新 `source_hash/run_id`。

### 2.1 必交产物

| 文件 | 包含内容 |
|---|---|
| `SOURCE_AUDIT.json`, `DATA_AUDIT.json`, `PARAMETER_MANIFEST.json`, `RNG_MANIFEST.json` | 当前源码、数据缓存、模型初始化与随机流身份 |
| `CHECK_RESULTS.json` | 单元测试（含 $p/q$ 等价与读旧写新）与两数据单轮冒烟结果 |
| `DEV_ROSTER.json`, `DEV_RESULTS.json`, `HPO_SELECTION.json` | 分轮的原始 PAIR/CCT 开发配置、完整50轮结果与每轮两seed排序记录 |
| `MATCHED_CONFIG_FREEZE.json`, `COMPETITIVE_CONFIG_FREEZE.json`, `REFINEMENT_FREEZE.json`, `FINAL_TRANSFER_FREEZE.json`（触发跨骨干转移时） | 分角色完整数值配置；competitive含C05/C06/M03/M04/M06五家族；转移冻结绑定最终方法、角色和两数据的正式来源 |
| `FORMAL_ROSTER.json`, `RUN_LEDGER.csv`, `ALIAS_MAP.json` | 31个核心版本、五个竞争家族正式选中项及条件槽位、完成状态与精确复用映射 |
| `SELECTED.csv`, `SIX_CELL.csv`, `EPOCH_METRICS.csv` | 独立选点、六格及逐轮 Validation（Online/EMA 独立，LL 绑定 AUC 选点） |
| `PAIRED_SEED.csv`, `PAIRED_SUMMARY.csv` | 预注册对照的五 seed 配对差、SD、95% CI、方向数与六格保护 |
| `MAIN_SELECTED.csv`, `MAIN_PAIRED.csv`, `MECHANISM_SELECTED.csv`, `ORGANIZATION.csv`, `SENSITIVITY.csv`, `CROSS_BACKBONE.csv` | 主方法、机制、原生粒度、核心敏感性与跨骨干分表 |
| `FACTORIAL_SEED.csv`, `FACTORIAL_SUMMARY.csv` | 总套件与历史组件两张三因子交互表 |
| `RESOURCE.csv`, `BUDGET_LEDGER.json`, `DECISIONS.json`, `CONDITIONAL_GATES.json` | 真实训练/验证耗时、显存开销、门控状态与算法选择决策 |
| `FINAL_REPORT.md` | 以 Validation selected AUC/LogLoss 为中心的主报告 |
| `VALIDATION_FREEZE.json`, `FINAL_TEST_ROSTER.json`, `TEST_ACCESS_LOG.jsonl` | 冻结清单与授权 Test 访问记录 |
| `CONTEXT_UPDATE_MANIFEST.json` | 上下文更新的 EXP 编号与内容 hash |

Test 冻结前，`FINAL_CANDIDATE` 必须包含 `comparison_families`；每项结构为 `{family_id, method:{method_id,role,readout}, references:[{method_id,role,readout}]}`。默认含 `C05_MAIN`、`C05_ONLINE` 和动态 `FINAL_METHOD`；`COMPETITIVE_FIXED_SHAPE`（C05 competitive 对 M03/M04 competitive）与 `COMPETITIVE_M03_M04` 是Validation配对产物，只有冻结前显式预声明时才扩展到Test。S2止损后仍可冻结默认家族。每个纳入Test的家族必须在 MovieLens、KuaiRand 两数据及正式 seeds 2022–2026 全部就绪；B00 以 C00/online 别名记录，不生成独立训练。配对按冻结 method/role/readout/data/seed 身份产生，任一端点缺失或选中状态不可读回时，该家族保持未完成，不能输出空表或完成标记。授权完成后新增 `TEST_SELECTED.csv`、`TEST_SIX_CELL.csv`、`TEST_PAIRED_SEED.csv`、`TEST_PAIRED_SUMMARY.csv`，不覆盖 Validation 表。

`FINAL_CANDIDATE.final_method` 固定为嵌套 `{method_id,role,readout}` 对象；`comparison_families` 位于 `FINAL_CANDIDATE` 顶层。
`FINAL_METHOD` family派生参照时剔除与最终method/role/readout完全相同的endpoint，其余强参照保留，避免候选等于主参照时生成自配对。

### 2.2 核心表字段

- **`SELECTED.csv`**：`study_id, experiment_id, method_id, role, dataset, seed, backbone, readout, split, source_status, run_id, alias_of, config_hash, source_hash, git_head_provenance, data_hash, model_hash, selected_epoch, selected_global_step, selection_metric, selection_value, macro_auc, macro_logloss, traffic_auc, traffic_logloss, pooled_task_mean_auc, pooled_logloss, test_authorization_id`。`source_hash`覆盖本地实际导入依赖的内容SHA-256；`git_head_provenance`单独记HEAD，不能由HEAD替代内容身份。
- **`SIX_CELL.csv`**：上述主键加 `domain_id, task_id`，列出 `count, positive_count, positive_rate, auc, logloss`。
- **`PAIRED_SEED.csv` / `PAIRED_SUMMARY.csv`**：完整五seed配对差与汇总（含 `family_id, method_id/role/readout, reference_method_id/role/readout, dataset, seed`；`n=5, mean, sd_ddof1, ci95_lower, ci95_upper, n_positive, n_negative, n_tie, minimum_cell_mean_delta, threshold_used, decision_status`）。另将五seed中用于HPO的2022/2023与未用于HPO的2024–2026描述性结果分开展示，不替代 `n=5` 主估计。

## 3. 主报告结构（`FINAL_REPORT.md`）

1. **核心结论与方法选择**：原始 CCT 相对 PAIR、Clean EMA、Gaussian EMA 与最强发表模型的 selected AUC/LogLoss 差与六格保护结果。
2. **协议与来源**：两数据、自然人口、五 seed、50 轮、选点/LL 口径及 Test 授权状态。
3. **主性能表（S2）**：`C00–C07` 与 `B01/B02` 的绝对值与配对差。
4. **机制对照与替代用法（S3）**：`M00–M10` matched 表、M02五锚梯度记录与 `C05/C06/M03/M04/M06` 五家族同形状强度扫描结果。
5. **原生 MDMT 粒度对比（S4）**：`C05 (CELL)` vs `H01–H03 (GLOBAL/DOMAIN/TASK)` 的性能与成本。
6. **Gaussian × CCT × EMA 组合与最终构成（S5）**：两套三因子表与最终修订选择。
7. **核心敏感性、跨骨干与资源成本（S6）**：`S01–S05`（$K, M, \beta_h$）、条件跨骨干结果及显存/时间账本。

## 4. 研究上下文更新

执行阶段分配唯一 EXP 编号（读取当时 `01_AI_EXPERIMENT_INDEX.md` 最大编号 +1），原子追加至 `01_AI_EXPERIMENT_INDEX.md`、`02_AI_EXPERIMENT_DETAILS.md`、`03_EXPERIMENT_RESULTS.md`。对 `mdmt_research_context/04_HUMAN_RESEARCH_REVIEW.md` 严格保持只写追加（`HUMAN_REVIEW_APPEND.md`），不读取旧内容。

## 5. 完成标准

31 个核心版本（或按 S2 止损决策确定范围）及已触发扩展均有完整五 seed 结果或明确技术记录；`SELECTED.csv` / `SIX_CELL.csv` / `PAIRED_SUMMARY.csv` / `RESOURCE.csv` 可追溯；Test 尚无授权时，交付完整 Validation 报告与冻结清单即完成当前授权阶段。
