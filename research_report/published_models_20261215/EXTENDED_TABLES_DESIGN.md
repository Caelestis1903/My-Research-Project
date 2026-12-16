# EXP088 扩展基线表 · DESIGN SPECIFICATION

## 1. 研究问题

如何把 HiNet、SDSP 和 AREAD 纳入 MovieLens-1M 与 KuaiRand-Pure 的最终选点 Test 对比，并从同一批正式凭证核算各模型的训练成本？

## 2. 待验证假设

三种新增模型的完整正式凭证满足既有 Test 端点协议，能生成同口径的性能与配对统计。SDSP 和 AREAD 的原生训练成本能沿既有 fit 账目分解并重算。全部模型按凭证和矩阵覆盖入表，性能数值不参与入表决策。

## 3. 改动变量

在 `tables.py` 增加可重复指定的 `--include-extra {HiNet,SDSP,AREAD}`，供 `--final-dir` 与 `--output-dir` 使用。每个参数纳入一个完整的双数据集五 seed 模型。默认名单为 MGOE、MMFI、MPT-Rec、STEM，新增模型按 HiNet、SDSP、AREAD 固定顺序追加。HiNet 使用 `mdmt` 单路，SDSP 和 AREAD 各使用 `mdr` 两路，后两者的成本和参数量覆盖两个任务模型。

## 4. 固定变量

沿用 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`、数据人口和六格定义、正式 seeds 2022–2026、Validation 六格 Macro AUC 的最早严格最高点、首个 LR 候选胜出精确并列、冻结配置与既有 Test 授权。沿用固定 EXP068 提交 `c8675ae2923c15b6965884b140b5b646690cd95e`、blob `a3d7aa3e2035f0b7ff55406e260fc59c880ba254`、11 个 `(arm, estimator)` 组合及三个 `online` 配对参照 M3oE、HyperGate、AutoIFS。导出只读取既有标量凭证。

## 5. 算法与统计

- 对所选名单重用 `read_matrix`、`read_seed(test_only=True)`、`verify_curves` 和 `read_historical`。EXP088 指标来自正式 `COMPLETE` 中的 `test.metrics`。核验冻结来源及配置哈希、人口和 Test 行指纹、选中 epoch 和路由状态、授权哈希，以及日志中唯一且顺序正确的授权和匹配的完成事件。EXP068 取固定来源中的 `checkpoint=selected`、`split=test` 端点。Validation 记录只用于核验选点。
- 以 `(source, model, arm, estimator, dataset, role, seed)` 校验完整键集及端点 ID 唯一性。主表发布六格和等权 Macro 的 AUC、LogLoss，以及五 seed 均值与样本标准差。沿用同数据集、同 seed、同区域、同指标的配对键及双方端点 ID。差值为模型减参照，AUC 正差和 LogLoss 负差记为胜。沿用双侧 95% Student t 区间。
- 按 [MGOE 设计 §2](../../experiments/published_models_20261215/MGOE/DESIGN.md#2-待检验假设)，将 MGOE 对其余八个 EXP068 组合的选中 Test 逐 seed 差值写入 `final/test_mgoe_variant_pairs.csv`。参照包括 `A0/fixed_ema` 和 `GAUSSIAN_A1/fixed_ema`，以及 `C_MIX`、`P01`、`C_MIX_P01_SERIAL_V1` 各自的 `online` 和 `fixed_ema`。复用逐 seed 配对字段和差值逻辑，以 `(arm, estimator, dataset, seed, role)` 定位参照，显示名用于展示。八个参照 × 两数据集 × 五 seed × 七区域 × 两指标，共 1,120 行，双方端点 ID 均可回连 `test_seed_metrics.csv`。
- 令 \(m\) 为纳入的正式 EXP088 模型数。最终四张 CSV 按下表核验行数。

| 文件 | 计算 | 默认 \(m=4\) | 全量 \(m=7\) |
| --- | ---: | ---: | ---: |
| `test_seed_metrics.csv` | \(10(m+11)\) | 150 | 180 |
| `test_performance.csv` | \(14(m+11)\) | 210 | 252 |
| `test_paired_seed.csv` | \(420m\) | 1,680 | 2,940 |
| `test_paired_summary.csv` | \(84m\) | 336 | 588 |

## 6. 受影响文件

实现集中在 [tables.py](tables.py) 的名单选择、`collect_endpoints`、`pairs`、`build_final` 和成本审计。输出为 `final/` 原四张性能表和新增 MGOE 配对表，在 README 链接五张表。成本沿用 `--output-dir` 的 `seed_cost.csv` 和 `cost_summary.csv`。输入接口见 [HiNet 审阅](../../experiments/published_models_20261215/HiNet/REVIEW.md)、[SDSP 训练入口](../../experiments/published_models_20261215/SDSP/train.py)、[SDSP 成本记录](../../experiments/published_models_20261215/SDSP/native.py)、[AREAD 训练入口](../../experiments/published_models_20261215/AREAD/run.py) 和 [AREAD 阶段记录](../../experiments/published_models_20261215/AREAD/training.py)。

## 7. 实现要求

**名单与发布。** 在正式 `raw/<model>/<dataset>/` 路径检查新增模型是否已开始。任一正式 seed 的官方 JSON、`CONFIGURATION_FROZEN.json` 或 `seed_<seed>_attempts/run_*/` 中的运行凭证即标记已开始。空目录与锁文件不计。最终导出要求已开始模型全部显式纳入，收到显式请求的模型均须通过双数据集十个正式端点的完整核验。缺失、重复、身份或授权异常、遗漏已开始模型均返回非零，并在写出前结束。默认审计可继续查看四个优先模型。显式扩展审计也要求新增模型的两个数据集齐全。所有校验通过后复用既有暂存与发布流程，保留确定性排序、端点血缘、相对凭证路径和原始数值精度。`final/` 的五张 CSV 均使用 `role=test`。

**成本审计。** 沿用 `seed_cost` 对参数、总 wall time、accelerator time、Test 成本与搜索成本的账目。原生阶段明细用 `fit_`、`extra_search_`、`all_fit_` 前缀分列表示保留 fit、额外 LR fit 和两者合计。保留 fit 与额外 fit 由 `LR_SEARCH.json` 的 `winner` 区分，2023–2026 的额外 fit 记零。训练成本覆盖整个实际 fit，包括选中 epoch 之后的训练。阶段时间采用浮点容差对账，计数精确对账。`cost_summary.csv` 汇总每个模型、数据集的五 seed 成本，阶段时间、行数、标签数、更新数与 forward 数可求和，内存峰值取最大值。

- **HiNet** 使用通用成本字段。共享路由的两任务模型参数按一个模型计。
- **SDSP** 从每个 `validation.training[]` 路由记录的 `phase=warmup|search` 分组汇总 `seconds`、`accelerator_seconds`、`rows`、`labels`、`optimizer_calls`。时间对照 fit 的 `warmup_train_seconds`、`warmup_train_accelerator_seconds`、`search_train_seconds`、`search_train_accelerator_seconds`。两组构成 `train_*`，其更新数合计等于 fit 的 `optimizer_calls`。同一组路由的 `refresh_cost` 记录验证后的几何与选择器耗时，构成 fit 的 `refresh_*`。原型训练的更新已经计入各路由。fit 时间和更新总数各按原字段计一次。
- **AREAD** 从正式 Validation 事件的 `training[].native_stages` 按 `stage` 聚合 `train_item_identity`、`augmentation_construction`、`warmup`、`mask_refresh`、`candidate_adaptation`、`candidate_scoring` 的 `seconds`、`accelerator_seconds`、`natural_rows`、`natural_labels`、`counterfactual_rows`、`counterfactual_labels`、`optimizer_calls`、`forwards`。与 `fit.cost.native_stages`、seed 2022 两个 LR 候选的 fit 成本、正式完成记录 `native_cost.{promoted_fit,extra_search,all_fits}` 对账。`mask_refresh` 计候选适配和打分之外的开销。组内阶段时间构成 `refresh_*` 的明细，取路由摘要一次。`train_item_identity` 在 seed 内一次性归给首个 fit，已计入该 fit 的 `cost.seconds` 且已从 `preprocessing.total_seconds` 扣除。沿用这些总额。`fit.cost.optimizer_calls` 记录外层 masked fit 更新，原生阶段更新之和等于 `native_optimizer_calls`，二者之和等于 `optimizer_calls_including_native`。同时保留三个口径。

## 8. 必要消融或核验

使用已有标量凭证或合成凭证核验导出。覆盖默认四模型、一个完整新增模型、三模型全量、显式请求但仅完成一个数据集、已开始却省略，以及角色错误或授权被篡改的输入。核对 MGOE 对同一 arm 两种 estimator 的参照 ID 各自匹配。为 SDSP 核对两个 phase 和 refresh 的对账，为 AREAD 核对首个 LR 为弃用候选和胜出候选时的共享成本归属。此次验证范围为导出与归账。

## 9. 日志要求

成功日志记录输出路径、所选模型与 EXP088、EXP068 端点数。失败日志定位到模型、数据集、seed、凭证或成本字段，覆盖错误列出缺失键。审计行通过既有结果、日志与 LR 搜索路径提供成本血缘。

## 10. Reviewer 验收条件

- 默认和全量分别对应表中四组行数。中间名单使用同一行数公式，主表与配对汇总每行均为五正式 seed。EXP068 固定组合、优先模型的既有端点值与配对值和原导出一致。独立核对 MGOE 补充表的 1,120 个完整配对键，及共用显示名的两个 estimator 的差值与端点 ID。
- 从官方已授权端点独立重算新增模型的 Macro、一个完整配对及其汇总。异常键、错误角色、拒绝授权、遗漏已开始模型或任一不完整新增模型使最终导出失败，已有交付在失败后保持原样。
- 成本阶段可由路由记录重算，保留 fit 与额外搜索合计相符，SDSP 的两套任务成本齐全，AREAD 的共享预处理和原生更新各计一次。最终性能产物只含选中 Test 指标及对应凭证和统计。

## 11. 否证条件

任一应发布模型缺少双数据集五 seed 正式端点，或任一发布值无法从选中 Test 凭证及其配对参照重算，即否证完整发布假设。若原生阶段无法与已记录的 fit 和搜索成本对账，或相同资源开销进入合计两次，即否证成本归账假设。
