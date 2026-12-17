# EXP091 · 四个公开模型的本地基线

在 EXP088 统一协议下，MultiFS–DeepFM 的 Macro AUC 在本次四个模型中两集均第一（MovieLens-1M 0.768222，KuaiRand-Pure 0.676271）。MovieLens-1M 的最低 Macro LogLoss 来自 STAR（0.503833），KuaiRand-Pure 来自 MultiFS–DeepFM（0.439257）。MultiFS 两组胜出配置的三域硬掩码均全保留，首轮 final 的 Train 字段位置全覆盖，因此本次 AUC 优势无法归因于特征筛选。与各自本地主参照配对，四个模型在 MovieLens-1M 对 M3oE、在 KuaiRand-Pure 对 HyperGate 的 Macro AUC 各为 0/5 胜。PLE 等与 M3oE 论文同名条目的较大差距根因待核查，四个模型可作为 EXP088 统一协议下的本地基线。 [主表](MAIN_TABLE.md) · [最终报告](FINAL_REPORT.md)

正式 GPU 归档含 130 条候选种子轨迹、3,060 轮训练（含 MultiFS 搜索）和 40 个冻结 Test 端点。首次中断的两组 KuaiRand 尝试在冻结前终止，Test 访问计数均为 0。独立审查记录 60 项 CPU 单测通过（训练 49 项，制表 11 项），离线重建的 8 份 CSV 与归档逐字节一致。 [复现说明](REPRODUCTION.md) · [正式原始收据](raw/) · [资源日志](raw/resources/) · [首次中断归档](interrupted/attempt_1/)

## 论文与复现入口

- 六格和 Macro 的 AUC、LogLoss、样本 SD、胜出配置和选点轮次。 [论文主对比表](MAIN_TABLE.md)
- 完整分析与研究上下文。 [最终报告](FINAL_REPORT.md) · [最终证据复核](EVIDENCE_REVIEW.md) · [EXP091 实验详情](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP091.md) · [EXP091 结果记录](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP091.md)
- 训练源码固定于 `912c88a9f94437d816093df8d75fd6384565014b`，离线表脚本随当前交付树归档。 [复现说明](REPRODUCTION.md) · [训练入口](../../experiments/published_models_20261217/examples/train.py) · [训练设计](../../experiments/published_models_20261217/DESIGN.md) · [训练审查](../../experiments/published_models_20261217/REVIEW.md) · [制表脚本](tables.py) · [制表设计](TABLES_DESIGN.md) · [制表复审](TABLES_REREVIEW.md)

## 归档数据表

| 内容 | CSV |
| --- | --- |
| Test 六格、域、任务及 Macro 的均值和样本 SD | [test_performance.csv](final/test_performance.csv) |
| 40 个 Test 端点的逐 seed 指标、选点、配置与收据路径 | [test_seed_metrics.csv](final/test_seed_metrics.csv) |
| 本地参照逐 seed 配对结果 | [test_paired_seed.csv](final/test_paired_seed.csv) |
| 本地参照配对汇总和胜平负 | [test_paired_summary.csv](final/test_paired_summary.csv) |
| 与 M3oE 论文同名表项的差值 | [paper_deltas.csv](final/paper_deltas.csv) |
| 全部候选的配置、选点与分阶段成本 | [candidate_seed_cost.csv](final/candidate_seed_cost.csv) |
| 正式八组的设备、人口与阶段成本 | [group_cost.csv](final/group_cost.csv) |
| MultiFS 各域硬掩码与 Train 字段位置覆盖 | [multifs_masks.csv](final/multifs_masks.csv) |
