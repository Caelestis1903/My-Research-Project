# EXP091 独立科研证据复核

## 1. 判定

**PASS**。正式八组的来源、人口、训练预算、选点和 Test 收据相互吻合，八张正式 CSV 可离线重建。四个模型的 AUC 与 LogLoss 可作为固定 EXP088 协议下的论文主表结果。MultiFS 的 AUC 排名、同口径主参照比较、硬掩码判读和公开论文差距的限定均有归档依据。 [最终报告](FINAL_REPORT.md) · [论文主表](MAIN_TABLE.md)

## 2. 逐项核验

| 要求 | 核验结果 |
| --- | --- |
| 冻结实现与原机制 | 实际训练目录与 `912c88a9f94437d816093df8d75fd6384565014b` 一致。核对了 MMoE 的无偏置任务门与共享专家、PLE 两层 CGC 及等权双任务 BCE、STAR 的星形权重组合、MultiFS 的搜索／阈值／回绕与新建 final Adam。启动配置、成员路由、标签数量和独立梯度路径所需的结构与设计相符。既有独立实现审查记录 49 项测试通过。离线制表初审的掩码边界 **MAJOR** 已由制表复审关闭，后者记录 11 项通过。 [设计](../../experiments/published_models_20261217/DESIGN.md) · [实施报告](../../experiments/published_models_20261217/CODER_IMPLEMENTATION_REPORT.md) · [模型审查](../../experiments/published_models_20261217/REVIEW.md) · [制表规格](TABLES_DESIGN.md) · [制表实施报告](TABLES_IMPLEMENTATION.md) · [制表复审](TABLES_REREVIEW.md) |
| GPU、人口与任务 | 八组均为 RTX 3090、FP32、单线程，启动收据将进程内 `cuda:0` 映射到两张实体卡，八份正式退出码均为 0。3,060 轮的训练和 Validation 的 CUDA 时间、已分配显存均为正。相同数据集的指纹、字段及自然分割人口通过固定 EXP088 口径验收。逐轮核对 `domain_rows`、成员路由及标签行数，每行消费两项标签。MovieLens 的域标签由年龄组定义，KuaiRand 由 `tab=0/1/4` 定义。 [正式进程](raw/resources/groups.tsv) · [设备](raw/resources/gpu.csv) · [复现说明](REPRODUCTION.md#数据选参和读出) |
| 预算与选点 | 每集 MMoE／PLE／STAR／MultiFS 各有 4／4／2／3 个候选，均覆盖 2022–2026。逐轨迹由原始六格 AUC 重算 130 条曲线，按未舍入的 Validation 峰值选轮次、五峰均值选候选。2,860 轮 final 和 200 轮 search 的角色清楚。峰值 E3–30，末轮 E20–40，峰后 10–17 轮，130 条均按 patience 结束。每条末轮训练目标在各成员均较峰轮下降，Validation AUC 全降且 LogLoss 全升。40 条获选轨迹中，37 条的 Validation LogLoss 最小值在另一个轮次。 [候选归档](final/candidate_seed_cost.csv) · [训练阶段分析](FINAL_REPORT.md#训练阶段与预算) |
| STAR PN | 源码使用训练域内可微均值、总体方差，缩放 `γ × γ_d`，平移 `β + β_d`，域移动统计衰减 `.99`，评估读取冻结域统计。缺席域跳过，单例方差为零。491 轮 Train 的两任务种子成员都逐域核对了批数和余数，MovieLens 尾批 1,949／599／1,619，KuaiRand 尾批 782／1,898／1,452。状态几何与摘要包含 PN 缓冲。 [PN 源码](../../experiments/published_models_20261217/STAR/model.py) · [组成本与原日志入口](final/group_cost.csv) |
| 中断和正式 Test | 首轮 KuaiRand 的 MMoE、MultiFS 各留 403、224 轮日志，配置冻结、Test 授权及端点事件数均为 0。中断目录与重跑的源码、人口收据逐字节一致。627 轮按候选、seed、阶段、轮次对齐的 Validation 字典，以及 17＋8 个已完成 fit 的选中轮和状态摘要均相同。正式八组各有一次冻结、一次授权、一次 Test 预处理及五个已选端点。40 个端点的状态摘要在 Validation 峰、冻结、授权、单 seed 结果、事件及组汇总中一致。冻结源码在恢复后核验模型状态，并由同次预测计算 AUC 与 LogLoss。 [中断档](interrupted/attempt_1/) · [Test 门代码](../../experiments/published_models_20261217/runner.py#L490) · [端点索引](final/test_seed_metrics.csv) |
| 指标、主表与研究上下文 | 从 40 份原始结果逐 seed 重算六格、域、任务、Macro 的双指标，核对各格支持和基率，并核对 96 个汇总行的均值及分母为 4 的样本 SD。主表的全部均值、SD、粗体最优和选点，以及 03 数表的六格、Macro、逐 seed 指标与轮次均一致。两集的最高 Macro AUC 来自 MultiFS（0.768222／0.676271），逐一对另三个新增基线均为 5/5 胜。最低 Macro LogLoss 分别为 MovieLens STAR 0.503833、KuaiRand MultiFS 0.439257。README、最终报告和 EXP091 的 01、02、03 对这些正式结果使用同一口径。 [性能 CSV](final/test_performance.csv) · [主表](MAIN_TABLE.md) · [01 索引](../../mdmt_research_context/01_AI_EXPERIMENT_INDEX.md#续录--exp091) · [02 详情](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP091.md) · [03 结果](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP091.md) |
| 同口径配对和域任务解释 | 固定基底 `f2ead526` 的两份历史表摘要匹配。独立重算 11,040 个配对差、2,208 个汇总和描述性 95% t 区间。AUC 正差、LogLoss 负差计胜。八组对数据集主参照的 Macro AUC 均 0/5 胜、区间全负、联合门槛均未通过。MMoE 对 PLE 的 Macro AUC 两集各 2/5 正差、区间跨零，两边方向判据均未达到。MultiFS 相对 KuaiRand HyperGate 的 LogLoss 改善为 3/5、区间跨零。KuaiRand 最大域 d1 的点击与长观看 AUC 差异向，低支持域的两任务基率与基线 AUC 也不同。现有证据以固定切分和五种子为条件，域规模的解释力仍弱。`98f8743b` 的三组复查只作为版本提示，数值与原文一致，固定配对与端点未替换。 [配对逐 seed](final/test_paired_seed.csv) · [配对汇总](final/test_paired_summary.csv) · [域任务分析与历史版本](FINAL_REPORT.md#同口径比较与域任务结构) |
| MultiFS 硬掩码 | 60 个任务成员与硬掩码事件相符。两个获选配置的 20/20 成员各域保留整个槽位集合，首轮 final 的自然 Train 字段遮挡为零。MovieLens C3 的共享层少 6 个普通类别 OOV 槽位，重建共享掩码与三域全开掩码得到 `4875fbd2c9adcbe358916aa0798839502da7c43fd63b35d7d2cceb7afd2c09c9`，吻合 10/10 成员摘要。KuaiRand C2 仅遮挡一个 Train 字段位置，C3 为 9/10 成员有遮挡，单成员比例上限 13.3682%。证据否证本地获选配置会筛出域间不同特征的预期。对 AUC 增益的机制归因仍需报告所列固定回绕状态下的 Validation 对照。 [掩码及日志行号](final/multifs_masks.csv) · [机制分析](FINAL_REPORT.md#multifs-硬掩码及机制检验) |
| 论文偏差和异常 | 对照 M3oE 原文表 1–2 核验人口及 48 行同名论文值和差值。区分本地六格等权 Macro 与论文 Overall，六格 LogLoss 只有本地端。用公开六格复算 AUC，最大舍入差约 0.000067，无法解释 KuaiRand PLE d0t1 的 +0.095769、STAR d1 两格的 +0.052335／+0.057446 等差距。公开实现的切分、预处理及训练配置仅作为排查线索，现有报告保留根因待核查。MultiFS 的稀疏率和性能来自其原文三套单任务数据，对照 AutoIFS 结果表未见目标两集的 MultiFS 端点。 [论文差值](final/paper_deltas.csv) · [M3oE 表 1–2](https://arxiv.org/html/2404.18465#S3.T2) · [MultiFS 表 2](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=7) · [MultiFS 表 5](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=8) · [AutoIFS 表 2](https://arxiv.org/html/2512.13396v1#S5.T2) |
| 复现和成本 | 用指定隔离 Conda 环境在两个临时目录重建，八张 CSV 均与正式归档逐字节一致。八组耗时、显存峰值和进程累计 RSS 已与组成本对照。环境收据有 50 项锁定版本匹配，两卡温控活跃有记录。复现说明提供冻结源码、配置、环境、输入指纹和单独的标量重建入口。 [复现说明](REPRODUCTION.md#离线重建与核对) · [组成本](final/group_cost.csv) · [环境收据](raw/resources/requirements_verification.txt) · [温控记录](raw/resources/thermal-retry-0125.txt) |

## 3. 缺陷与偏差

**MINOR，已关闭。** 最终报告成本段原先的 54.1／56.8 分钟容易被理解为两个阶段的时长。复算得到 MovieLens 和 KuaiRand 的搜索训练加对应 Validation 分别为 54.05490 和 56.76011 分钟。修订后的第 107 行明确了两个数据集各自合计的口径，与正式成本表相符。 [最终报告成本段](FINAL_REPORT.md#正式运行复现质量与成本) · [组成本列](final/group_cost.csv)

## 4. 本次修正

本次新增独立证据复核。报告作者修改成本句，经复核通过。README 已链接本复核。

## 5. 剩余限制

归档保留状态摘要及标量读出，可复算表格和配对统计。逐样本预测与权重驻留于正式运行过程，归档复核的范围为状态摘要、评价入口及标量一致性。固定切分的五 seed 区间描述该切分内的种子变异。公开论文差距和首轮通信中断的根因待确认，当前证据支持本地适配基线和已标明范围的机制结论。 [复现说明](REPRODUCTION.md#离线重建与核对) · [公开差距](FINAL_REPORT.md#公开论文偏差与异常审查)

## 6. 实验与交付

现有正式结果可用于本地适配主表与固定历史版本的配对比较，冻结实现与归档足以支持这两项交付。
