# EXP088 公开推荐模型复现

[选中 Test 性能主表](final/test_performance.csv)覆盖 MovieLens-1M 和 KuaiRand-Pure 的 Macro 与六个域任务对，含 AUC、LogLoss 的五 seed 均值和样本标准差，共 252 行。EXP088 的七个模型在两个数据集上各完成 seeds 2022–2026，每个 seed 读取一次选中 checkpoint 的 Test。70 个 EXP088 端点与 110 个 EXP068 读出合计 180 个端点。

- [逐 seed Test 指标与端点凭证](final/test_seed_metrics.csv)
- [对 M3oE、HyperGate、AutoIFS 的逐 seed 配对](final/test_paired_seed.csv)共 2940 行，[配对汇总](final/test_paired_summary.csv)共 588 行。
- [MGOE 对 EXP068 八个自研变体的逐 seed 配对](final/test_mgoe_variant_pairs.csv)共 1120 行。
- [完整研究报告](FINAL_REPORT.md)与[逐模型 Test 均值矩阵](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP088.md)
- [复现说明](REPRODUCTION.md)与[模型源码及运行入口](../../experiments/published_models_20261215/)。复现说明列出原论文、固定提交、本地适配、配置、命令及标量表重建流程。
- [逐 seed 成本与后端](tables/seed_cost.csv)、[图构建成本](tables/graph_cost_summary.csv)和[历史 EXP068 成本](raw/resources/exp068_costs.csv)
- [逐轮日志与选点、Test 授权凭证](raw/)、[控制台日志](raw/console/)、[资源与中断记录](raw/resources/)和[审计表](tables/)。审计表用于核对选点、覆盖、敏感性汇总和计算成本。
