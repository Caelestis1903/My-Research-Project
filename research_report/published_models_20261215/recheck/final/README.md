# EXP088 复查正式 Test 表

| 表 | 内容 |
| --- | --- |
| [test_recommendation.csv](test_recommendation.csv) | 六组原版与复查版的正式五种子（2022–2026，`n=5`）均值、样本 SD 和推荐来源。同时筛选 `region=macro` 和 `recommended=True`，按模型与数据集分组，从 `metric=auc` 和 `metric=logloss` 两行的 `mean` 列读取每组推荐基线的宏平均 AUC 和 LogLoss。参照行的推荐字段为空。 |
| [test_performance.csv](test_performance.csv) | 同一测试集上全部纳入读出的宏平均、六格及域与任务边际指标。按 `n=5` 取 2022–2026 五种子的正式结果，按 `n=4` 取 2023–2026 四种子的敏感性检查结果。两种结果均报告均值和样本 SD。 |
| [test_seed_metrics.csv](test_seed_metrics.csv) | 210 个选中端点的 Test 指标、支持量、轮次、配置、来源与授权凭证。包括本次 30 行、EXP088 原版 70 行和 EXP068 历史读出 110 行。 |
| [test_paired_seed.csv](test_paired_seed.csv) | 按数据集和种子配对的候选减参照差值，含端点身份。 |
| [test_paired_summary.csv](test_paired_summary.csv) | 配对均差、样本 SD、双侧 95% t 区间和胜平负。按 `n=5` 取正式比较，`n=4` 取 2023–2026 敏感性检查。 |

所有 CSV 指标均来自 `role=test` 的选中读出。AUC 越高越好，LogLoss 越低越好。整个五种子组的推荐来源由独立的 Validation 决策表确定。 [报告](../README.md) · [Validation 决策](../tables/validation_decision.csv) · [标量导出说明](../REPRODUCTION.md#从归档重建标量表)
