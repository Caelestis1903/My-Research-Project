# EXP088 复查正式 Test 表

| 表 | 内容 |
| --- | --- |
| [test_recommendation.csv](test_recommendation.csv) | 六组原版与复查版的均值、样本 SD 和推荐来源。按 `region=macro` 查看宏平均，按 `recommended=True` 取六组推荐基线。参照行的推荐字段为空。 |
| [test_performance.csv](test_performance.csv) | 同一测试集上全部纳入读出的宏平均、六格及域与任务边际指标，分别报告五种子和 2023–2026 的均值与样本 SD。 |
| [test_seed_metrics.csv](test_seed_metrics.csv) | 210 个选中端点的 Test 指标、支持量、轮次、配置、来源与授权凭证。包括本次 30 行、EXP088 原版 70 行和 EXP068 历史读出 110 行。 |
| [test_paired_seed.csv](test_paired_seed.csv) | 按数据集和种子配对的候选减参照差值，含端点身份。 |
| [test_paired_summary.csv](test_paired_summary.csv) | 配对均差、样本 SD、双侧 95% t 区间和胜平负。按 `n=5` 取正式比较，`n=4` 取 2023–2026 敏感性检查。 |

所有 CSV 指标均来自 `role=test` 的选中读出。AUC 越高越好，LogLoss 越低越好。整个五种子组的推荐来源由独立的 Validation 决策表确定。 [报告](../README.md) · [Validation 决策](../tables/validation_decision.csv) · [标量导出说明](../REPRODUCTION.md#从归档重建标量表)
