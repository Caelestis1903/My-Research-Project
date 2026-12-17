# EXP088 公开推荐模型复现

**2026-12-17 三模型复查。** MPT-Rec 两组及 MGOE 的 KuaiRand-Pure 组推荐采用复查版。 [复查报告与冻结 Test](recheck/README.md) · [推荐版本表](recheck/final/test_recommendation.csv)

EXP088 在 MovieLens-1M 和 KuaiRand-Pure 上完成七个公开模型、五个 seed 的正式比较。70 个 EXP088 端点均来自 CUDA 训练。原来在 CPU 上训练的 34 条轨迹已从头重训并全部替换，七组双学习率搜索合计产生 41 条新 fit。35 条历史 CUDA 轨迹及通过原冻结核验的 MGOE KuaiRand 2026 端点继续沿用。EXP068 的 110 个历史选中读出按原版本沿用。 [完整研究报告](FINAL_REPORT.md) · [CUDA 设计](GPU_REPLAY_DESIGN.md) · [发布凭证](raw/resources/gpu_replay_publication.json) · [历史混合版](https://github.com/Caelestis1903/My-Research-Project/tree/ab874036811669f5aac74d7270394a726f735d23/research_report/published_models_20261215)

## 正式 Test 结果

- 五 seed 的 Macro 与六个域任务对的 AUC、LogLoss 均值及样本标准差，共 252 行。 [选中 Test 性能主表](final/test_performance.csv)
- 180 个选中 Test 端点、逐 seed 指标及凭证。 [逐 seed 指标](final/test_seed_metrics.csv)
- 对 M3oE、HyperGate、AutoIFS 的 2,940 条逐 seed 差值及 588 条配对汇总。 [逐 seed 配对](final/test_paired_seed.csv) · [配对汇总](final/test_paired_summary.csv)
- MGOE 对 EXP068 八个自研变体读出的 1,120 条逐 seed 配对。 [自研读出比较](final/test_mgoe_variant_pairs.csv)

## 复现及成本

- 原论文、固定公开源码提交、本地适配、配置、运行命令及标量表重建步骤。 [复现说明](REPRODUCTION.md) · [模型源码与运行入口](../../experiments/published_models_20261215/)
- 逐轮日志、选点与唯一 Test 授权可从逐 seed 端点表定位。MGOE KuaiRand 2026 以 0.005 训练，因新旧矩阵条目及获选学习率一致且原凭证通过核对，沿用原端点和原授权。 [原冻结](raw/MGOE/kuairand/CONFIGURATION_FROZEN_2026_ORIGINAL.json) · [沿用判定](raw/resources/gpu_replay_mgoe_kuairand_2026_decision.json)
- 当前正式矩阵的逐 seed 配置、运行设备、阶段开销和 MGOE 建图时间。 [逐 seed 成本](tables/seed_cost.csv) · [成本汇总](tables/cost_summary.csv) · [图构建成本](tables/graph_cost_summary.csv) · [EXP068 历史成本](raw/resources/exp068_costs.csv)
- 34 个替换端点及 41 条新 fit 的执行记录，含启动、退出、资源采样及 NVML 观测缺口。 [重训执行汇总](raw/resources/gpu_replay/execution_summary.json) · [资源原始日志](raw/resources/gpu_replay/) · [控制台](raw/console/gpu_replay/) · [历史中断台账](raw/resources/interrupted_attempts.tsv)
