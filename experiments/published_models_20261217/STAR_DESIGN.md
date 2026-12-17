# DESIGN SPECIFICATION · STAR

## 1. 研究问题

在 EXP088 的固定人口、特征和六格评价协议下，完整的 STAR 多域单任务模型在 MovieLens-1M 与 KuaiRand-Pure 上表现如何？比较对象包括同协议已发表基线，以及 M3oE 论文的 STAR 行。此阶段交付代码和独立审查后停在 RUN 前，等待用户授权。

## 2. 假设

逐数据集检验 STAR 是否达到项目的排序改进门槛。与该数据集 EXP068 主参照配对，预设五 seed 平均 Test ΔMacro AUC ≥ `+0.003`，且六格各自的平均 ΔAUC ≥ `−0.001`。MovieLens 的主参照为 M3oE online，KuaiRand 的主参照为 HyperGate online。另报逐任务和逐域 AUC、LogLoss、配对区间与 seed 方向。LogLoss 独立判读。

## 3. 变化变量

每个任务训练独立的三域 STAR。两数据集均采用 `candidates = [{"lr": 0.001}, {"lr": 0.0005}]`。第一项是论文 §4.1 的 Adam 学习率，第二项检验较小步长。每批至多 2000 行，沿用论文 §4.1。固定 Adam `betas=(0.9,0.999)`、`eps=1e−8`、`weight_decay=0`、常数学习率。训练轮数和预算边界复核按共同设计执行。 [STAR CIKM 2021 §4.1](https://arxiv.org/pdf/2101.11427v5#page=7)

## 4. 固定变量

- 使用 EXP088 的 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`、原行序划分与行键、Train 拟合的词表和年龄 MinMax 缩放、词表 OOV `0`、全部自然样本及六格标签。域 ID `0` 是有效域。MovieLens `d0/d1/d2` 为年龄 `{1,18}/{25}/{35,45,50,56}`，任务为 `rating>3` / `rating>4`。KuaiRand `d0/d1/d2` 为 `tab=0/1/4`，任务为 `is_click` / `long_view`。 [EXP088 设计与人口](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md) · [复现说明](../../research_report/published_models_20261215/REPRODUCTION.md#数据路由与选点)
- CUDA FP32。正式 seed 为 `2022–2026`。两个成员按 `route_seed = seed + 100000 × task_id` 独立初始化和生成批次顺序，各自使用本任务标签。训练采用原生 BCE 与 PN 统计缓冲区。选点使用 online 参数及同步 PN 缓冲区。

## 5. 算法

1. **输入。** 由 EXP088 schema 按字段顺序拼接公共表示 `z`。除域 ID 外，每个类别用独立 16 维 embedding，同任务的三域共享表，OOV 可学习。已缩放的年龄按一个 FP32 标量拼入。`domain_indicator` 用作路由，并查出所属域的 16 维可学习向量 `e_d` 作为辅助网络输入。公用字段编码器可与其他模型复用同一实现，两个 STAR 任务成员独立构造实例。
2. **Partitioned Normalization。** 对每次训练前向的域样本集合 `I_d` 按特征计算 `μ_d = mean(z[I_d])` 与 `v_d = mean((z[I_d] − μ_d)²)`，方差除数为 `|I_d|`。归一化结果为 `((γ ⊙ γ_d) ⊙ (z − μ_d) / sqrt(v_d + ε)) + β + β_d`。所有 γ 初始为 1，所有 β 初始为 0。三个域各持有并注册持久 FP32 缓冲区 `E_d`、`V_d`，初始化为 0、1。每次训练前向对出现的域在无梯度区更新一次 `E_d ← .99 E_d + .01 stopgrad(μ_d)`，`V_d ← .99 V_d + .01 stopgrad(v_d)`。训练归一化路径保留批内统计量的梯度。`|I_d|=0` 时跳过该域，`|I_d|=1` 时按公式取该行作为均值、总体方差为 0，照常更新并训练。Val/Test 从当前成员的冻结缓冲区分别读取所属域 `E_d,V_d`，始终沿用该域 γ、β 组合，保持缓冲区不变。`ε=1e−6` 和 `.99` 是本地常数选择，论文 §3.3 给出统计形式，未规定具体常数。 [STAR §3.3，式 (3)–(4)](https://arxiv.org/pdf/2101.11427v5#page=5)
3. **Star Topology FCN。** 对同域 `h` 执行 `h ← φ(h @ (W_l ⊙ W_{d,l}) + b_l + b_{d,l})`。主路层宽为 `[100,64,1]`，前两层 ReLU，末层线性。每层的共享和私有矩阵、偏置各自注册，分域计算后按原批次位置写回。所有矩阵按有效输入/输出维度独立 Xavier uniform 初始化，偏置为 0。采用 QunBB 的两个公开主路隐藏宽度，并把论文的逐层因子分解应用到标量输出层。主路依次经过输入 PN、两层 ReLU 和线性输出。 [STAR §3.4，式 (5)–(6)](https://arxiv.org/pdf/2101.11427v5#page=5)
4. **Auxiliary Network 与目标。** 辅助路使用 `concat(z,e_d)`，经共享 `Linear(…,64) → ReLU → Linear(64,1)` 得到 `s_a`。辅助矩阵 Xavier uniform、偏置全零，类别和域 embedding 初始化 `Normal(0,0.01)`。保持论文规定的两层辅助路，在本地使用 64 个隐藏单元。`s_m` 为 STAR 主路标量，模型返回 `[B,1]` logits `s_m+s_a`。两路均为零 dropout，归一化只在主路入口。每步对当前批次的本任务标签计算 mean `BCEWithLogits(s_m+s_a,y_t)`，评价统一应用一次 FP32 sigmoid。原论文工业实现的 DIEN 历史行为和特征群由 EXP088 已有公共特征接替。 [STAR §3.1、§3.2、§3.5，式 (7)–(8)](https://arxiv.org/pdf/2101.11427v5#page=6)
5. **训练批次。** 保留 §3.2 的单域训练批。每个 route、每个 epoch 以 route RNG 对该成员的 `d0,d1,d2` Train 位置各生成一次无放回排列，依次切块，保留各域尾块，再以同一 RNG 对合并后的批列表做一次随机排列。域批次数由自然样本数决定。对 `B=2000`，MovieLens 每成员每轮 401 批，域尾为 `1949/599/1619` 行，KuaiRand 为 1004 批，域尾为 `782/1898/1452` 行。验证和推理允许任意混域、单域、单样本批次，输出始终按输入行序。 [STAR §3.2](https://arxiv.org/pdf/2101.11427v5#page=4)
6. **选点。** 每个候选覆盖两个任务成员和五个 seeds。每轮训练完两个成员后，按原行键组装 `[N,2]` 并计算六格 Validation AUC/LogLoss。每个 seed 保留六格等权 `math.fsum(AUCs)/6` 的严格最高分和相同 epoch 的两个成员状态，严格并列取最早。候选以五个 seed 各自最高 Validation 分的等权平均比较，严格并列按候选顺序。冻结胜者配置、源和人口标识、各 seed 的两成员选点及状态摘要后，才用对应冻结状态获取同一次 Test 的 AUC 和 LogLoss。模型状态含 PN buffers，全程位于内存。

## 6. 受影响模块与来源审查

新增 `experiments/published_models_20261217/STAR/{__init__.py,model.py,config.json}`。共享 trainer 调用 STAR 的构造、批次和普通单任务路径。沿用 EXP088 loader、schema、指标及行键组装。用本地 PyTorch 实现论文公式，以下两个第三方版本仅用作可审查的参考。

| 固定来源 | 已核对的差异 |
| --- | --- |
| [Scenario-Wise-Rec `60e63e596b3adc20a18bf9faddaf30f6f3c038c4` · star.py](https://github.com/Xiaopengli1/Scenario-Wise-Rec/blob/60e63e596b3adc20a18bf9faddaf30f6f3c038c4/scenario_wise_rec/models/multi_domain/star.py#L78-L118) · [MLP](https://github.com/Xiaopengli1/Scenario-Wise-Rec/blob/60e63e596b3adc20a18bf9faddaf30f6f3c038c4/scenario_wise_rec/basic/layers.py#L231-L264) | PN affine 和 FCN 权重组合符合论文。PN 在 train/eval 都用整批 `emb` 算均值方差，各域分支在全批上做 BN 后才掩码，且对标量主路输出使用 BN/ReLU。辅助 MLP 用同一扁平 `emb`，直接域向量依赖调用者将域作为字段传入，并在隐藏层额外使用 BN。 |
| [QunBB/RecSys `b145ae5e4cf9d4ca2c399fffd19e71885b396a20` · star.py](https://github.com/QunBB/RecSys/blob/b145ae5e4cf9d4ca2c399fffd19e71885b396a20/recsys/multidomain/star.py#L45-L97) · [PN/FCN](https://github.com/QunBB/RecSys/blob/b145ae5e4cf9d4ca2c399fffd19e71885b396a20/recsys/layers/interaction.py#L130-L279) · [PredictLayer](https://github.com/QunBB/RecSys/blob/b145ae5e4cf9d4ca2c399fffd19e71885b396a20/recsys/layers/core.py#L11-L63) | TensorFlow 先按域掩码，以每域 BN 处理当前或移动统计量。affine 的 γ 使用相加，且空域保护仅包围输出写回，BN 调用在其之前。主路用逐层相乘的隐藏 FCN，最终 scalar 由非星形的共享 `PredictLayer` 投影，最终 sigmoid 前另有可学习 bias。辅助路拼接明确的域 ID embedding，额外应用独立 PN，再过两个隐藏层和预测层。 |

论文用 Alibaba 19 域、工业序列特征和按用户展示量加权 AUC。本地采用 EXP088 人口和等权六格。M3oE 论文表 2 的 STAR Macro AUC/LogLoss 为 MovieLens `.7608/.5111`、KuaiRand `.6472/.4468`。最终质量审查对照其六格 AUC 与整体 LogLoss，结合人口、特征、批次和选点解释差值。原论文或 M3oE 数值不作为合格阈值。 [STAR §4](https://arxiv.org/pdf/2101.11427v5#page=7) · [M3oE 表 2](https://arxiv.org/html/2404.18465#S3.T2)

## 7. 实现要求

- `ROUTING = "mdr"`。`build_model(feature_specs, *, num_domains, num_tasks, config, train_data)` 需要 `num_domains=3,num_tasks=1`，模型前向读取 `Batch.x`、`Batch.domain`。共享 trainer 以 EXP088 风格将任务标签列及其 member 绑定在同一 `Batch`。
- STAR 模块导出 `iter_train_positions(domain_ids, batch_size, generator)`，接收 Train 分区 CPU 一维整数域向量和 route 的持久 `torch.Generator`，产出相对于整个 Train 分区的一维 LongTensor 批次位置。共享 trainer 每个训练 epoch 调用一次，沿用其余构造、优化和指标逻辑。验证及测试仍用其现有顺序分批入口。
- 使用独立 `Parameter` 对象保存各域私有 FCN、PN affine 和域 ID embedding。当前域外分支跳过，且共享 trainer 在每步前调用 `optimizer.zero_grad(set_to_none=True)`。无本域样本的步骤保留该域私有参数、PN 缓冲区与 Adam 状态，包括经过前次更新后的历史。共享参数及本批域私有参数进入同一 Adam 优化。

## 8. 必要消融

正式端点保留完整 STAR。两个学习率候选构成同机制优化对照。实现审查用手算张量将正确 PN 与全批 PN、推理时重算矩、错误的 γ 相加区分，另用手算因子分解及辅助贡献区分最终拼接和输出路径。此轮复现范围包含这些组件级验证，额外的消融训练需另有研究问题。

## 9. 日志

用共享格式保留模型和配置版本、候选顺序、路线和种子、原始划分身份、每成员每轮 Train 样本数和各域批数/尾批行数、训练 BCE、累计步数、耗时和资源。每个候选与 seed 保留逐轮 Validation 六格 AUC/LogLoss/支持和两项 Macro、选点 epoch、预算边界检查、五 seed 汇总与冻结凭证。授权后每个 seed 保留 Test 六格 AUC/LogLoss/支持和两项 Macro，提供均值、样本 SD 和与同协议参照的逐 seed 配对结果。

## 10. 审查验收

- 人工设定不同域的均值、方差、γ 和 β，以混域张量核对公式及原行序写回。用域中两个不同样本区分方差分母 `N` 与 `N−1`。两次训练前向精确核对递推，覆盖单例和空域。扰动另一域样本时，固定本域行的训练主路输出和该域缓冲区更新保持一致。
- 预置不同域缓冲区，验证 `eval()` 下目标行单独、与异域行同批、与不同同域行同批或输入重排时分数一致，缓冲区不变。内存状态恢复后复现同一分数。
- 手设主路参数与辅助路参数，验证逐层乘权加偏置、最终线性标量、显式域 embedding 和相加后单次 sigmoid。反传核对共享权重、被路由域的私有参数和辅助网络。先用域 A 做一次 Adam 更新，再仅训练域 B 并核对域 A 私有参数、PN 与 Adam 状态逐项保持。两个任务成员参数和缓冲区独立。
- 用小型位置和标签张量验证 route RNG 可重现、各域尾块出现、每轮原始 Train 行恰出现一次、固定全域标签列及推理结果回填。复用共享选择器检查五 seed 平均胜者、每 seed 两成员同轮冻结、精确并列规则和 Test 授权门。设计和代码审查只使用小型人工张量，无需真实数据或训练实验。

## 11. 否证条件

逐数据集，配对平均 ΔMacro AUC 小于 `+0.003`，或任一格配对平均 ΔAUC 小于 `−0.001`，则该数据集的排序改进假设未通过。LogLoss 单独报告其均差与方向。任何域统计、梯度路由、训练人口或选点身份违反验收，先修正实现并核查受影响的轨迹，使用合格轨迹裁定性能。
