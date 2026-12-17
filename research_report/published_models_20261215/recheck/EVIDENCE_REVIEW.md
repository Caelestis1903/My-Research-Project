# EXP088 三模型复查独立证据审阅

**结论 · PASS。** 三组采用复查版的决定可由冻结的 Validation 标量复算，五张正式 Test 表与已授权的端点相符。报告可按同一固定划分上的训练种子比较发布。MPT-Rec 的预算诊断、MGOE 的数据集间反向结果和 MMFI 的短程数值诊断得到各自对照的支持。 [复查报告](README.md) · [公共设计](../../../experiments/published_models_20261215/recheck/DESIGN.md)

## 端点、选型和替换

从原始轨迹独立复算 42 个最早 Validation 峰值、六组候选赢家和 30 个正式端点的选点。30 份 Test 授权均绑定相应组配置、状态和选点摘要，原版与复查的 Test 行键及分割指纹逐对一致。五种子正均差且至少四胜的规则选出 MPT-Rec 两组和 MGOE KuaiRand。后者去除筛选种子后仍为三胜四对，MMFI KuaiRand 则为两胜四对。 [复查原始记录](raw/) · [历史原始记录](../raw/) · [Validation 决策](tables/validation_decision.csv)

210 行端点均为 `role=test`，其中复查 30 行、EXP088 原版 70 行、EXP068 历史读出 110 行。核对了六格支持数和汇总，并逐项重算 2,016 行性能、10,080 条配对和 4,032 行配对汇总，包括样本 SD、t 区间和胜平负。表索引与 CSV 一致，性能和配对汇总的 `n=5` 对应 2022–2026，`n=4` 对应 2023–2026，推荐表使用五种子整组。EXP068 的 110 个读出来自 70 条历史轨迹。四种子检查检验结论对筛选种子的敏感性，两种分析均复用原 EXP088 已读出的同一批 Test 样本。区间衡量固定划分上的种子波动，未作多重比较调整。 [五张 Test 表](final/README.md)

## 解释力度

- **STRONG · MPT-Rec 的预算与排序。** 种子 2022 固定 batch 4000、LR .001 时，前十轮全部 Validation 指标和各域 GRL 最大系数与原轨迹逐轮一致。继续训练后，两组峰值分别在第 43、46 轮增加 .076053、.023561。正式 Test 的增益来自各自获选的长预算组合，两组五种子 AUC 均改善，六格分别有 30/30 和 29/30 个种子×格上升。KuaiRand 的 d2 LogLoss 升 .01831，宏 LogLoss 四个种子变差。两组 AUC 仍各有五次落后于 STEM。当前专章正确写明缩小 batch 同时改变轮内 GRL 系数日程，近似对齐更新数的曲线仍含该变化，以及样本曝光、重分配和正则施加次数的差异。 [MPT-Rec 专章](MPT-Rec.md) · [预算读出](tables/mpt_rec_milestones.csv) · [GRL 实现](../../../experiments/published_models_20261215/MPT-Rec/model.py#L86)
- **STRONG · MGOE MovieLens 的排序下降。MEDIUM · KuaiRand 的排序改善。** MovieLens 的六格 AUC 均值全降，宏 AUC 五种子全降。KuaiRand 对原版四胜，区间跨零。它相对 HyperGate 的宏增益为 +.006012，长观看 d2 格为 −.035747，宏 LogLoss 高 .021117，联合标准仍未通过。种子 2022 两种背景配置下的尺度方向一致，当前干预共同改变宏邻居和微观历史聚合幅度。同状态读出显示频数校正降低 LogLoss，冷用户分组显示嵌入切换的收益随历史覆盖而异。 [MGOE 专章](MGOE.md) · [尺度实现](../../../experiments/published_models_20261215/recheck/MGOE/model.py) · [Test 配对](final/test_paired_summary.csv)
- **WEAK · MMFI 的稳定收益。STRONG · 受测单步的数值分叉。** KuaiRand 的复查 AUC 与 LogLoss 平均改善，但 2023 和 2026 双项恶化。峰后 Validation LogLoss 恶化有所减轻。两个数据集的原版和复查版仍各有五个种子在后期 Train BCE 下降而 Validation LogLoss 上升。普通模式三批的已记录最早差异均在成对嵌入反向，局部 `index_select` 重放支持重复索引梯度累加解释，严格模式的同模式副本三个单步均一致。历史中断尝试还存在提交和缓存差异，完整轨迹能否重复及其 AUC 贡献仍待检验。 [MMFI 专章](MMFI.md) · [重放日志](mmfi_repeat/probe-01.jsonl) · [中断账目](tables/interrupted_attempts.csv)
- **WEAK · 域规模作为主因。** KuaiRand 最大域 d1 在三种复查中均有正的平均 AUC 差，MGOE 的两个低支持域方向相反，MMFI 最大增益却出现在 MGOE 下降的 d2。HyperGate 的最低点击 AUC 在 d2，最低长观看 AUC 在 d0。现有结果支持按参照、任务、正例支持和训练阶段判断难度，跨模型的小域获益与大域退化模式缺乏重复证据。 [逐种子六格与支持](final/test_seed_metrics.csv) · [域与任务对照](README.md#域任务与证伪)

## 成本、论文对照和后续检验

重算的 510.1768 进程分钟对应保留 fit，326.0300 对应落选 fit，计入 MGOE 额外 Validation 诊断后的搜索为 326.2703，30 次 Test 端点为 2.9731。34 次启动中四次在 Test 授权前中断，缺失结束回执，152.74 进程分钟是观测下界。两卡各 3,688 MiB 为采样驻留峰值，最长采样间隔 348.919 秒。MMFI 探针的 33.4768 秒单列。 [逐 fit 成本](tables/fit_cost.csv) · [逐种子成本](tables/seed_cost.csv) · [资源采样](resources/samples.jsonl) · [中断账目](tables/interrupted_attempts.csv)

核对原论文表后，MPT-Rec 对 STEM、MGOE 对 STEM 及硬稀疏 MMFI 对 HiNet 的论文比较方向与报告一致。MPT-Rec 本地评测覆盖两个已知任务，论文另有新任务提示微调。MGOE 的论文四行为图和 Taobao 公开预处理限定了历史覆盖。MMFI 的原论文 ALL 按任务合域，本地按论文式合域后 KuaiRand 仍落后 HiNet，原版和复查分别低 .021641 和 .020133。各论文的相对胜负依赖其标签、样本、输入和训练协议，本地排序差距的来源尚未由协议对照识别。 [MPT-Rec 论文对照](MPT-Rec.md#论文结果与本地协议) · [MGOE 论文对照](MGOE.md#论文优势与本地评测) · [MMFI 论文对照](MMFI.md#论文结果与本地协议)

已核验总览的 MPT-Rec 归因、专章的 GRL 描述和正式表索引的种子范围修订。优先用同人口五种子交叉配对检验 MPT-Rec 的 batch 和 LR，比较同轮与近似同累计步数的六格，并并列读出各域的 GRL 系数。若步数对齐后差距仍持续，增加更新次数的单变量解释减弱。正式归档已完成，现有结论可用归档标量核验。 [归档重建](REPRODUCTION.md#从归档重建标量表) · [证伪比较](README.md#域任务与证伪)
