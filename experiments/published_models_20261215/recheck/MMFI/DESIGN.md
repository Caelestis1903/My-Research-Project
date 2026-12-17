# MMFI 复查实验设计

## 1. 研究问题

在 EXP068 固定协议下，MMFI 的早期验证峰值和 KuaiRand 的六格波动主要对应成对交互的稀疏读出、训练正则化和优化配置，还是在保留这些机制的候选中持续存在？

论文的原始实验是 AliExpress 四域和 TenRec 两域的 CTR/CTCVR。TenRec 实验采样了 QK-video，加入用户历史点击字段，同时报告各域和合并人口的 AUC。本次追踪 MovieLens-1M 和 KuaiRand-Pure 的匹配基线差异。论文表 3、4 用于核对机制和配置，比较基准使用相同 EXP068 人口、任务、种子和读出的已发表基线。 [论文 §4.1–4.2](https://doi.org/10.1145/3651312) · [EXP068 协议](../../../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP068.md)

## 2. 假设与既有证据

- **H1，硬稀疏成对读出限制 KuaiRand 的泛化。** 在相同训练配置下，官方软稀疏读出提高 Validation Macro AUC，且改善可见于多个域任务格。六个成对打分器的权重、偏置和 BN 仿射参数共 `6 × (4P² + 3P)`。KuaiRand `P=528` 时占 6,700,320 / 6,829,558 个参数，MovieLens `P=21` 时占 10,962 / 415,767 个参数。KuaiRand seed 2022 原入选点的六格硬掩码零值率为 `.714–.839`，旧 `3e-4` 候选达到 `.691–.980`，其 `d0t1` AUC 仍从 `.61679` 上升到 `.64282`。高零值率给出了可检验路径，单格反例表明稀疏率与 AUC 的关系需要受控比较。**结构证据 STRONG，性能归因 WEAK。** [本地成对打分与读出](../../MMFI/model.py#L46) · [KuaiRand Validation 轨迹](../../../../research_report/published_models_20261215/raw/MMFI/kuairand/seed_2022_attempts/run_4sfyl3bt/events.jsonl)
- **H2，训练正则化不足。** MovieLens 的五个历史 CUDA 种子均在 epoch 2–3 达到选中点，最后一个 epoch 的训练 BCE 更低、Validation Macro LogLoss 更高，五个种子中 29/30 个域任务格的 AUC 从选中点到末次验证下降。KuaiRand 五个种子在 epoch 4–5 达到选中点，也出现相同的训练 BCE 和 Validation Macro LogLoss 分化。seed 2022 的 MovieLens Macro AUC `.75075→.73992`，Macro LogLoss `.53231→.56710`。KuaiRand 为 `.66443→.63623` 和 `.45679→.61473`。两数据集旧 `3e-4` 的最好 Macro AUC 分别为 `.74646` 和 `.65553`，KuaiRand 在 epoch 12 才达到该值。25 epoch 上限没有限制旧入选点。论文报告 MLP dropout `.2`，公开模型的实际任务塔无 dropout。**轨迹证据 STRONG，dropout 归因 WEAK。** [MovieLens Validation 轨迹](../../../../research_report/published_models_20261215/raw/MMFI/movielens/) · [KuaiRand Validation 轨迹](../../../../research_report/published_models_20261215/raw/MMFI/kuairand/) · [公开模型](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/mmfi.py#L78) · [论文 §4.1.4](https://doi.org/10.1145/3651312)
- **H3，公开默认优化配置转移不充分。** 公开默认使用 Adam `1e-3`、batch 2048。论文 AliExpress 是 `5e-4` / 2048，TenRec 是 `1e-4` / 512。KuaiRand 天然 Train 域行数为 `172782 / 1743898 / 89452`，Validation 为 `2692 / 246232 / 1843`。`d1` 的训练任务正例率为 `.378/.256`，验证为 `.210/.112`。`d0t1` 验证正例为 101。历史选中点 `d0t1` 跨种子 AUC 区间 `.61679–.67469`，`d2t0` 为 `.60952–.65250`，`d1t1` 为 `.69245–.72062`。样本数、正例率、分布变化及打分器容量分别记录。每域已知行数只用于解释估计精度和梯度更新覆盖。**配置与人口差异 STRONG，BN 和优化归因 WEAK。** [KuaiRand Train 与 Validation 人口记录](../../../../research_report/published_models_20261215/raw/MMFI/kuairand/seed_2022_attempts/run_4sfyl3bt/POPULATION.json) · [公开训练器](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/main.py#L290) · [论文 §4.1.4](https://doi.org/10.1145/3651312)

已有全文复审和映射权重的混域数值检查覆盖 pair 枚举、混合门和全批 BN、硬软两种读出及梯度。当前评估路径使用冻结 BN、逐行真实域路由和确定性的 `ReLU(tanh)` 或 softmax。公开和本地评估前向均无随机选对或随机采样操作。三项新配置都保留同一机制版本和输入。唯一成对读出开关是论文与源码均已提供的硬、软读出。 [本地全文复审](../../MMFI/REVIEW.md#full-paper-re-review--2026-12-15) · [本地前向](../../MMFI/model.py#L126)

## 3. 改动变量

旧对照使用已冻结的历史 CUDA Validation 轨迹，硬稀疏、`1e-3`、batch 2048、dropout 0。以下全部为 seed 2022 新 Train/Validation 候选，按表中次序处理候选间精确同分。

| `id` | 成对选择 | 任务塔隐藏 dropout | MovieLens `lr` / `batch_size` | KuaiRand `lr` / `batch_size` | 对照与识别范围 |
| --- | --- | ---: | ---: | ---: | --- |
| `tower_dropout` | 硬 | 0.2 | `1e-3` / 2048 | `1e-3` / 2048 | 对照历史硬模型识别新增正则化 |
| `soft_pair` | 软，`τ=1` | 0 | `1e-3` / 2048 | `1e-3` / 2048 | 对照历史硬模型识别已发表的成对读出变体 |
| `paper_recipe` | 硬 | 0.2 | `5e-4` / 2048 | `1e-4` / 512 | 对照 `tower_dropout`，MovieLens 只改 LR，KuaiRand 识别 LR 与 batch 的组合 |

`τ=1` 沿用公开实现以保持一阶选择相同。论文 §4.2.4 在 TenRec 搜索了温度与专家数。本次固定原模型的四共享、两局部专家，使用论文的训练参数测试配置转移。 [论文 §4.1.4、§4.2.4](https://doi.org/10.1145/3651312) · [公开软稀疏分支](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/mmfi.py#L63)

## 4. 控制变量

沿用 EXP068 自然 80/10/10 分割、Train 拟合编码与 OOV、特征和标签、域定义、重复行处理、六格指标和 FP32 后端。单个原生 MDMT 成员输出 `[B,2]`，训练覆盖原有行与两任务各一次。保留独立的一阶/成对嵌入和投影、逐元素成对交互、场景任务条件、双流复用的分支门、共享及各域任务专家、一阶权重与域任务偏置。MovieLens 为 6 个类别字段和 `age`，KuaiRand 为 33 个类别字段。场景列用于条件和路由。Train 的各分支 BN 保留混域整批统计和单例尾批回退，Validation 使用冻结统计。固定 Adam `(0.9,0.999)`、`eps=1e-8`、耦合 `weight_decay=1e-6`、每 epoch 自然全样本 shuffle 和等权两任务 BCE。沿用最少 4、最多 25 epoch 和 5 次严格不改善的 patience。每个 epoch 都可选点，最高六格 Validation Macro AUC 同分取最早 epoch。 [历史 MMFI 配置](../../MMFI/__init__.py) · [共享训练循环](../../runner.py#L355)

## 5. 算法定义

沿用成对 token $I_i=w_i(E_a\odot E_b)$，其中 $i$ 是严格上三角的一对字段。每个域任务分支生成 token 专家混合，线性投影及 BN 后得到 $s_i$。硬读出为 $u=\sum_i r_i\max(0,\tanh s_i)I_i$，$r_i$ 为局部可学习 readout。软读出为 $u=\sum_i\alpha_iI_i$，$\alpha=\operatorname{softmax}(s/\tau)$，两个候选读出都对样本成对交互评分。一阶 token 的 softmax 和读出在全部候选中相同。

设 $g=\partial L/\partial u$。硬读出对当前 token 的 BN 后分数梯度为 $1_{s_i>0}(1-\tanh^2 s_i)r_i\langle g,I_i\rangle$。软读出的对应梯度为 $\alpha_i\langle g,I_i-u\rangle/\tau$。硬路由的非正区间切断该样本对应分数的直接梯度。密集打分投影与全批 BN 仍可把其他成对 token、同批样本的梯度传回来。软读出保留连续梯度，其归一化及移除硬分支 $r_i$ 也改变读出尺度。H1 的因果比较以完整的官方读出变体为单位。 [论文式 (9)–(10)](https://doi.org/10.1145/3651312) · [本地读出](../../MMFI/model.py#L67)

`tower_dropout` 和 `paper_recipe` 在每个任务塔既有 `Linear → BatchNorm → ReLU` 后加 `Dropout(p=0.2)`，覆盖三个隐藏层。训练时独立采样掩码并以 `1/(1-p)` 缩放，评估时为恒等。任务输出层、专家的仿射路径、分数和权重计算沿用现有实现。 [公开 MLP 的层顺序](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/layers.py#L19)

## 6. 模块、入口与来源

- 在 `experiments/published_models_20261215/recheck/MMFI/model.py` 提供 `ROUTING='mdmt'` 和既有 `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)` 接口。调用 `experiments.published_models_20261215.MMFI` 原模型构建器。分支实现复用 `_Cell` 已有两种读出。任务塔只在 `tower_dropout > 0` 时装入 dropout。 [原模型与入口](../../MMFI/model.py#L85)
- 共同复查入口以候选 ID 和完整解析配置标记每次训练。每项 `model_module` 为相对路径 `MMFI.model`，对应 `experiments.published_models_20261215.recheck.MMFI.model`。`soft_pair` 的 `overrides={hard_sparse: false, tower_dropout: 0}`。`tower_dropout` 的 `overrides={tower_dropout: 0.2}`。`paper_recipe` 的 `overrides={tower_dropout: 0.2, batch_size: 2048}` 或 `{tower_dropout: 0.2, batch_size: 512}`。各自独立 `lr` 见第 3 节。运行器继续使用共享的 EXP068 数据、指标及选择逻辑。原模型、配置和历史原始记录保持归档状态。 [共享协议接口](../../runner.py#L116)
- MMFI 上游 commit `1bfaf547b032132bea8a6f270e2260ef1954b62b`，核对 `models/mmfi.py`、`models/layers.py` 和 `main.py`。本地全文 `3651312.pdf` SHA-256 `f6cabe5db895536cac48210773e82be6c584ef67c700fd3303f22bc0f396ab5e`。 [论文](https://doi.org/10.1145/3651312) · [固定公开源码](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b)

## 7. 实现要求与运行预算

同种子先以配置副本中的 `hard_sparse=true` 构建原硬模型，再按实际候选设置塔和读出。`soft_pair` 将六个 `pair_reduce` 置为 `None`，同时将实际模式和报告中的 `hard_sparse` 设置为 `false`，保持其余成对专家、门控、打分、任务塔及 BN 的初始化逐张量一致。移除项在创建 optimizer 之前完成，软模式有效参数分别少 `6P`。任务塔 dropout 使用无参数模块，添加在 ReLU 之后。参数顺序和初值继续对应原模型。先构建完整硬模型再改读出也固定了初始化随机流消费，以便和历史硬轨迹作同种子比较。正式候选复用同一独立 shuffle 生成器，dropout 使用已追踪的训练 RNG。推理载入完整模型和 BN 缓冲，使用 `eval()`。

每候选完成所属数据集的 Train/Validation 筛选后，按最高 Validation Macro AUC 冻结唯一新配置，保留 seed 2022 实际选中的内存状态。仅使用该配置运行 seeds 2023–2026，并为全部五个 seed 保留各自的选中状态。共同协议用配对的 Validation 结果决定是否达到替换门槛，最终 Test 仅用于已冻结的新赢家，各 seed 只作一次读出。历史 CUDA hard 轨迹用作对照。

MovieLens 每 epoch 391 次更新。KuaiRand batch 2048 为 980 次，batch 512 为 3919 次，Train 曝光均为 2,006,132 行。两种 batch 需分别记录每 epoch 时间和累计 optimizer step。KuaiRand seed 2022 历史两次 `2048` fit 共跑 27 epochs，原首选 epoch 5，旧低 LR 候选 epoch 12。每个新候选上限为 25 epochs，每个数据集最多 7 次 fit，含 seed 2022 的三个候选和四次后续训练。历史 CUDA Train 加 Validation 的单 epoch 中位用时为 MovieLens 约 8–18 秒，KuaiRand 约 200–269 秒。旧 KuaiRand B2048 训练每进程 PyTorch 峰值约 `1333 MiB allocated / 1528 MiB reserved`，新 B512 降低按 batch 缩放的激活部分。用首个实际 CUDA epoch 更新成本，按逐卡 8192 MiB 会话显存与 RAM `<90%` 管理完整进程占用。 [历史 GPU 训练与资源](../../../../research_report/published_models_20261215/REPRODUCTION.md#cuda-数据与资源)

## 8. 必需对照

1. `soft_pair` 对历史同 seed 硬模型。先检查六格及两个任务，排序所得收益单独与 Macro LogLoss、硬掩码零值和拟合阶段相对照。
2. `tower_dropout` 对历史同 seed 硬模型。检查早期选中点、峰后损失变化和六格 AUC，同时记录训练 BCE。该比较仅改变正则化。
3. `paper_recipe` 对 `tower_dropout` 及历史同 seed 硬模型。MovieLens 区分 dropout 与降低 LR 的净影响，KuaiRand 识别 `1e-4 + 512` 的组合影响。相同 epoch 对齐样本曝光，另外对齐累计更新次数看优化阶段。各域独立轨迹用于定位受影响的任务格。

## 9. 记录要求

每次训练记录模型/来源摘要、解析配置和数据/分割摘要，训练种子和 shuffle 种子、Batch size、有效 LR、实际 epoch、累计更新次数、Train 覆盖、每任务 BCE、活跃参数量、两流字段/成对计数及截止原因。每一验证点记录六格 AUC、LogLoss、正负样本数、Macro AUC / LogLoss、各域及任务均值、精确零掩码比例及对应分母，保留完整曲线和选中值。沿用模型 eval 输出的 `zero_masks` 和 `total_masks`，在既有 Validation 前向中使用真实域路由聚合各格计数。掩码分母为该域已评估人数乘 `P`。无需额外训练前向、梯度探测或改变训练模式。软候选同时记录模式，其 softmax 权重的零值率与硬遮罩的零值率反映各自的读出机制。记录有效配置、选中 epoch、状态身份、GPU 训练/验证时间、PyTorch 峰值、NVML 完整进程驻留及 host RAM。候选的筛选开销和正式推理开销各自记录。比较使用历史同 seed、同数据集的 Validation 指标和共同协议的已发表 Test 配对结果。

## 10. 审阅验收

- 用同种子构建原硬模型和复查基础配置，逐张量核对初值、无 dropout 路径的 logits 与训练 loss。`soft_pair` 的保留张量与硬模型初值一致，参数差为 `6P`。`tower_dropout` 对应仿射/BN 初值一致，新增模块位置及每个塔的数量正确。确认模块装入、CLI 解析、默认合并和冻结配置使用同一实际候选。
- 在包含三个域和两任务的小型混域 fixture 覆盖 `(F,P)=(7,21)` 与 `(33,528)`。用易于手算的案例检验成对权重和读出，硬 `s≤0` 的掩码与直接分数梯度为零、正分数有有限梯度，软系数沿 `P` 维归一且在非退化测试中各分数有有限梯度。一阶权重沿字段维保持归一。真实模型两分支执行前向、反向和至少一次 Adam 更新，检查嵌入、成对打分和任务塔收到有限梯度。
- 对同一权重和 BN 缓冲检查 eval 模式多次推理、变更 RNG 状态及调整 minibatch 分组后同一行输出一致，容许 FP32 算术误差。检查按域 eval 与冻结 BN 后全分支前向再选域的输出一致，评估无 BN 更新或训练标签读取。验证计数等于实际域行数乘 `P`，尾批保留原始行。
- 核对矩阵是表列三项新候选，全部从相同种子初始化。历史对照来自已有五条正式 CUDA 轨迹。共同入口对 candidate ID、完整超参数、代码/数据身份和选中状态作冻结核验，并复用 seed 2022 已评分状态。模拟精确同分，分别验证 epoch 的最早规则和候选表顺序。实际复查文件按共同协议留存 Train/Validation 轨迹和一次 Test 授权记录。

## 11. 可证伪条件与结论边界

- 如果 `soft_pair` 的 seed 2022 Validation Macro AUC 与历史 hard 相当或更弱，或提升局限于孤立格且其他格回落，则本轮结果不支持原硬读出是主要限制。即使软读出胜出，归因对象仍是论文定义的完整读出，零梯度、归一化和读出尺度的独立效应本设计无法识别。
- 如果 `tower_dropout` 没有提高选中 Validation Macro AUC 或缓和选中后广泛的六格 AUC/LogLoss 恶化，则否定这项任务塔 dropout 可纠正旧曲线的假设。若 LogLoss 改善但 AUC 无收益，分别报告校准和排序。
- 如果 `paper_recipe` 相对 `tower_dropout` 未改善，或选中点后曲线仍普遍恶化，则没有证据支持这组论文优化参数可以解决异常。报告 KuaiRand 的 batch/LR 联合效果和各自的更新预算。若某候选到 epoch 25 仍连续刷新最优，记录预算边界下的结果和未观测的后续阶段。
- 只在筛选 seed 出现的改善是 WEAK。新赢家的配对结果依照共同协议验收，汇报五 seed 均值、离散度、同向 seed 数和六格差值。固定人口下某些域的收益不能抵消其他域的已观测回落。同时检查各域对参照的既有水平。原论文排名的差异可能继续由输入、任务和聚合协议解释，设计结论限于两套 EXP068 数据与所列的候选。
