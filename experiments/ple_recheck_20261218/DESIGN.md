# PLE-MTL 训练协议复核 · DESIGN SPECIFICATION

## 1. 研究问题和复现目标

在 EXP091 已冻结的 PLE-MTL 域内双任务实现和 EXP088 统一评价协议上，复核 M3oE 论文公开学习率及示例 batch 所代表的训练条件能否解释 PLE-MTL 与论文 Table 2 的性能差距。两数据集分别分析模型排序能力和预测概率质量。

EXP091 的 Review 已通过，当前 PLE 两级 CGC、专家注册、末层共享专家使用、任务梯度及域内独立路由均有审查证据。保留此实现作为对照。MovieLens 与 KuaiRand 的首要待解释量分别为整体 LogLoss 和整体 AUC、LogLoss。 [EXP091 设计与审查](../published_models_20261217/REVIEW.md) · [EXP091 结果](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP091.md)

对数据集 \(D\) 和指标 \(m\in\{\mathrm{AUC},\mathrm{LogLoss}\}\)，定义五种子均值相对偏差

\[
r_{D,m}=100\frac{\overline{m}_{D,\mathrm{local}}-m_{D,\mathrm{Table2}}}{m_{D,\mathrm{Table2}}}.
\]

当两数据集共四个指标均满足 \(|r_{D,m}|\le1.5\%\)，本次复现精度目标达到。使用原精度计算并独立列出四项正负偏差。

| 数据集 | 指标 | EXP091 五种子均值 | 论文 | 原相对偏差（%） | 目标区间 |
| --- | --- | ---: | ---: | ---: | --- |
| MovieLens | AUC | 0.761027 | 0.7518 | +1.23 | [0.740523, 0.763077] |
| MovieLens | LogLoss | 0.508877 | 0.5649 | −9.92 | [0.5564265, 0.5733735] |
| KuaiRand | AUC | 0.666486 | 0.6274 | +6.23 | [0.617989, 0.636811] |
| KuaiRand | LogLoss | 0.453890 | 0.5405 | −16.02 | [0.5323925, 0.5486075] |

表 2 中 PLE-MTL 的六格 AUC 均值（按原表舍入值计算）分别为 0.751767 和 0.627433，与 Overall AUC 一致于表格精度。该表没有逐格 LogLoss。官方公开评价代码另有直接在全人口调用 AUC/LogLoss 的行为，表 2 的各基线 LogLoss 汇总与完整选点过程仍缺直接证据。因此本地目标按统一等权 Macro 比较，公开差距用作复现精度及原因的量化观测。 [M3oE Table 2](https://arxiv.org/pdf/2404.18465v3) · [官方 evaluator](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/trainers/ctr_trainer.py)

## 2. 假设和来源证据

- H1（学习率） M3oE §3.3 给出 MovieLens 初始学习率 0.01、KuaiRand 初始学习率 0.003，而 EXP091 的冻结配置为 0.001 和 0.0003。增加十倍 LR 可能改变早期优化、过拟合速度、AUC 峰值及选中状态的 LogLoss，进而解释论文与本地的差距。§3.7 的 LR 网格和最佳值直接针对 M3oE，论文未披露 PLE-MTL 的完整单独配置。此处检验采用该公开学习率的可复核假设。 [M3oE §3.3、§3.7](https://arxiv.org/pdf/2404.18465v3)
- H2（实际更新频率） M3oE 固定提交的 MovieLens 官方示例以 batch=40960、WD=1e-5、50 epoch、Adam 训练 MDMTRec。EXP091 以 batch=2048、WD=1e-6 训练 PLE，二者每轮更新次数和梯度方差不同。在纸面 LR 下比较这两个明确来源的 batch 值，分辨 LR 与 batch 条件引起的变化。40960 的依据来自 MovieLens；KuaiRand 使用相同值属于该训练条件跨数据集的待检验外推。固定 WD 以隔离 batch。 [官方训练入口](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py) · [官方脚本](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_MDMT.sh)

M3oE 官方提交 `1b30217477836cac8f9bb68329a91e1c805aa4f5` 公开的是 MDMTRec 模型和 MovieLens 示例，没有 PLE-MTL 训练入口或 KuaiRand 训练入口。官方模型的专家数描述涉及 M3oE 自身的模块，故维持 EXP091 已获选的 PLE 每组两专家。官方示例的 WD 与 layer normalization、第三方 PLE 实现的 BatchNorm 和 dropout 都属于现有来源中的不同模型或适配选择。PLE 原文 §5.1.3 使用单层专家、两级抽取、ReLU 及 [256,128,64] 路径，EXP091 的隐藏层、任务塔及 gate 已与原理核对。此次对照依据来自可明确指定的 LR 和 batch，作者的精确 PLE-MTL 超参数仍待证实。 [PLE 原论文](https://doi.org/10.1145/3383313.3412236) · [M3oE 固定仓库](https://github.com/Applied-Machine-Learning-Lab/M3oE/tree/1b30217477836cac8f9bb68329a91e1c805aa4f5) · [第三方 PLE 固定源码](https://github.com/easezyc/Multitask-Recommendation-Library/tree/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428) · [EXP091 MTL 设计](../published_models_20261217/MTL_DESIGN.md)

官方 MovieLens zip 的 git blob id 为 `cd93bef4054ed861897e3c3acc14a73a5d865ead`，解压 CSV SHA-256 为 `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4`，与项目 EXP091 源数据匹配。官方入口有先筛域、切分前拟合词表和年龄缩放的实现差异，完整数据与切分方法仍须分别判断。此次严格沿用 EXP091 人口、Train 拟合和评价。 [官方数据与作者回应](https://github.com/Applied-Machine-Learning-Lab/M3oE/issues/1#issuecomment-2352135149) · [EXP091 复现说明](../../research_report/published_models_20261217/REPRODUCTION.md)

## 3. 变化变量与实验矩阵

每个候选、每个数据集使用 seeds 2022、2023、2024、2025、2026，单种子轨迹含三个独立域双任务成员。EXP091 四个候选的完整 Validation 历史作为已验收控制证据。

| 数据集 | 配置 | LR | 训练 batch | 每组专家 | 数据来源或比较意义 |
| --- | --- | ---: | ---: | ---: | --- |
| MovieLens | EXP091 C3 | 0.001 | 2048 | 2 | 冻结控制 |
| MovieLens | R1 | 0.01 | 2048 | 2 | 仅改变 LR |
| MovieLens | R2 | 0.01 | 40960 | 2 | R1 基础上改变 batch |
| KuaiRand | EXP091 C4 | 0.0003 | 2048 | 2 | 冻结控制 |
| KuaiRand | R1 | 0.003 | 2048 | 2 | 仅改变 LR |
| KuaiRand | R2 | 0.003 | 40960 | 2 | R1 基础上改变 batch |

执行新增 R1、R2 共 20 条五种子候选轨迹。每个数据集在两个纸面 LR 候选全部完成 Validation 后选取其最优配置，并只评价该配置的五个已选状态一次 Test，共 10 个新增 Test 端点。EXP091 四个历史候选与两个新候选共同组成统一协议下的 Validation 搜索空间。最优配置若属于历史候选，统一协议仍使用原冻结结果；若属于新候选，则使用本次相应结果。历史四个候选未获选者仅使用原 Validation 记录。该规则使新增正式 Test 对应一个预先声明的纸面 LR 复核组，同时保留统一协议的质量选参义务。

历史 Validation 五种子峰值 Macro AUC 均值，按 C1–C4 排列，用于确定复核控制及后续选参对比：

| 数据集 | C1 | C2 | C3 | C4 |
| --- | ---: | ---: | ---: | ---: |
| MovieLens | .749537987 | .748819130 | **.749650164** | .748679320 |
| KuaiRand | .668746055 | .668739058 | .669744542 | **.671214597** |

来源为 EXP091 原始 `CONFIGURATION_FROZEN.json` 两份，运算用原精度。 [MovieLens](../../research_report/published_models_20261217/raw/PLE/movielens/CONFIGURATION_FROZEN.json) · [KuaiRand](../../research_report/published_models_20261217/raw/PLE/kuairand/CONFIGURATION_FROZEN.json)

## 4. 固定变量

- 继承 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`，自然原行序 80/10/10、全量样本、Train 拟合词表与年龄缩放、原字段、原标签、原行键、OOV、自然尾批。MovieLens 的域为年龄 {1,18}/{25}/{35,45,50,56}，标签为 rating>3/rating>4，Train 各域 155949/318599/325619 行，Validation 100021 行。KuaiRand 域为 tab=0/1/4，标签 is_click/long_view，Train 各域 172782/1743898/89452 行，Validation 250767 行。每轮完整读取 100% Train 和 Validation，每格每条标签在评价中计一次。
- 复用 EXP091 PLE 模型的 16 维字段 embedding、Xavier 初始化、两层 CGC [256,128]、[64] 塔、每组 K=2、线性无偏置 gate、ReLU、两任务等权 BCEWithLogits、衰减率均为 1、在线状态，域间完全独立。
- Adam betas=(0.9,0.999)、eps=1e-8、coupled weight_decay=1e-6、固定 LR。保持 FP32、禁用 AMP/TF32、同样的 backend 设置和线程。每域成员以 `seed+100000×route_id` 独立初始化及产生无放回批序，独立优化器。
- 每种子以 EXP091 预算运行（min=20, max=50, patience=10）；若第 50 轮是本轨迹严格最高点，沿用延长至 75 轮的流程。某候选若至少两种子最高点落在 E75，保留预算审查状态，审查该曲线及充分预算后完成同条件延长，随后才可冻结评价。训练时间、每轮更新数与选中 epoch 随 batch 变化，均记录实际值。与旧轨迹配对采用其相同 seed 和原预算协议。
- 禁止改变自然行数、标签定义、样本权重（含重采样）、域划分方式、龄段含义、指标聚合、概率输出、checkpoint 选择规则或用论文数值作为选参目标。历史配置、权重哈希、原始日志、端点、源码和报告均保留其冻结身份。

[EXP088 人口及协议](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md) · [EXP068](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP068.md) · [EXP091](../published_models_20261217/DESIGN.md)

## 5. 数学、选点与评价定义

训练保持 PLE 原式及实现。域 \(d\) 内的成员参数为 \(\theta_d\)，每个 batch \(B\) 执行

\[
 L_d(\theta_d;B)=\frac{1}{2|B|}\sum_{i\in B}
 \sum_{t=0}^1\mathrm{BCEWithLogits}(f_{d,t}(x_i;\theta_d),y_{it}).
\]

各成员以候选 LR 和 batch 执行既有 Adam 更新。每轮更新次数应为 \(\sum_d\lceil N_d/b\rceil\)，每次遍历完整自然样本，保留尾批。

| 数据集 | Train / Validation / Test 总行数 | batch=2048 各域更新数（总数） | batch=40960 各域更新数（总数） |
| --- | --- | --- | --- |
| MovieLens | 800167 / 100021 / 100021 | 77/156/159（392） | 4/8/8（20） |
| KuaiRand | 2006132 / 250767 / 250767 | 85/852/44（981） | 5/43/3（51） |

行数及 Train 逐域支持量已核对 EXP091 两份人口元数据收据。 [MovieLens](../../research_report/published_models_20261217/raw/PLE/movielens/POPULATION.json) · [KuaiRand](../../research_report/published_models_20261217/raw/PLE/kuairand/POPULATION.json)

对每个 seed \(s\)、候选 \(c\)、完整三域同步轮次 \(e\)，沿用未舍入的 Validation 六格等权 AUC

\[
 V_{c,s,e}=\frac{1}{6}\sum_{d=0}^2\sum_{t=0}^1 \mathrm{AUC}_{\mathrm{Validation},d,t}(c,s,e),\quad
 e^*_{c,s}=\min\arg\max_e V_{c,s,e},\quad S_c=\frac{1}{5}\sum_s V_{c,s,e^*_{c,s}}.
\]

纸面 LR 获选配置 \(c_R=\arg\max_{c\in\{R1,R2\}} S_c\)，精确并列选 R1。统一协议获选 \(c_U=\arg\max_{c\in\{C1,C2,C3,C4,R1,R2\}}S_c\)，并列按所列顺序。完整五种子结果及历史对照选参统计确定后冻结两项选择，包含配置、每 seed 的三个选中 RAM 状态哈希、对应的 Validation AUC/LogLoss、源身份与人口身份。纸面 LR 复核是否接近公开数值与它是否成为统一协议最佳配置是两个独立观测。

Test 仅使用冻结的 \(c_R,e^*_{c_R,s}\)，每个 seed 同一批预测产生六格 AUC、六格 LogLoss、两项 Macro。沿用 EXP091 通用评价器的原始概率、指标实现、等权和防止重复行计分检查。汇总使用五 seed 均值、样本 SD（分母 4）。禁止在同一 seed 内为 LogLoss 改换 epoch、从候选 Test 选择配置或基于公开结果追求性能下降。

## 6. 受影响文件与实现边界

新增目录 `experiments/ple_recheck_20261218/` 专用于此次复核。所有训练产物写入新的报告原始日志目录（建议 `research_report/ple_recheck_20261218/raw/`）。历史目录 `experiments/published_models_20261217/` 与其报告路径只读。

- `config_movielens.json`、`config_kuairand.json` 两份数据集配置，按第 3–4 节声明固定 base、R1/R2 的 lr 与 batch_size。加载时验证候选顺序、数据集固定 LR、其余参数逐项匹配 EXP091 获选配置。
- `examples/train.py` 新入口接收模型 PLE、dataset、config、data、output、cache-dir、seeds、device、threads、authorize-test。输出目录须不存在，支持绝对服务器数据路径，从该 examples 目录运行。用明确的 `--authorize-test` 参数和本次复核组的固定范围执行冻结后的评价。
- `runner.py` 为本次有限矩阵的薄入口与冻结、收据流程。复用 `published_models_20261217.PLE.build_model`、该 runner 的 `fit`、`run_candidates`、`candidate_score`、`budget_review`、`population_identity`、`raw_identity`、`restore_members`、`score_split`、`state_digests`、`state_geometry`、资源成本与日志函数，以及其导入的 EXP088 `Population`、`Packed` 等。原 runner 的 `resolved_configs` 与 `verify_group` 对 EXP091 四候选结构作硬编码约束，当前入口须按上述 R1/R2 和历史比较作本地配置校验与冻结校验，避免修改或替换历史 runner 的全局设置。保留原训练/评价主体。
- New source receipt 必须覆盖此次新配置、入口、runner、DESIGN、整个复用模型及运行时实际依赖（利用旧 `source_receipt` 的固定源码清单，再记录本次新增路径与 SHA-256）。登记 EXP091 源码提交 `912c88a9f94437d816093df8d75fd6384565014b`、旧两份 freeze 收据的哈希、所有实际配置、运行源码提交和环境。核验 EXP091 历史源码及人口与其冻结记录相符。

## 7. 实施与运行要求

1. `Population.fit_arrays()` 只获取 Train 和 Validation 内容。应用 EXP091 同样的 seed、数据和人口身份检查。历史比较只读取已有 freeze 统计与既有报告，新增 Test 输入数组在完整配置选择和冻结、授权、选中 RAM 状态核验前不可加载。支持精确并列取首位 R1。
2. 使用实际 CUDA，按 start.md 与仓库当前资源约束检查 nvidia-smi、PyTorch CUDA、环境版本；为本次代码版本准备独立环境，按 `requirements-phase0-3.lock`。从新 examples 目录命令行显式传绝对数据路径 MovieLens `/home_new/xzf/datasets/ml-1m/ml-1m.csv`、KuaiRand `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`、配置、输出、种子与设备，创建必要运行目录。FP32 模式沿用原 runner。
3. 由当前会话的 runner 管理训练。逐卡检查当前显存及功耗均低于上限 85%，主机 RAM <90%，本会话逐 GPU 训练进程显存合计达到 8 GiB 后不再新增并发。每启动并完成分配后重新测量；各卡独立调度。若 R2 实际出现 OOM，先排除并发、核对该卡可用容量、保留完整错误与尝试记录，使用足够容量的 CUDA 单卡按原 batch 重试。确实容量不足则该候选记为未完成并报告约束，依据新审核的统一配置处理，严禁静默修改 batch 或 CPU 训练。
4. 获选权重及候选当前训练状态只在内存中持有，候选完成后释放落选权重。写入配置、源身份、人口身份、每个 seed 的最优 epoch 和状态哈希的冻结收据，重新验证两纸面配置完整性、五 seed 全覆盖、历史控制身份、原精度选参结果、预算审查、三个域 RAM 状态的几何和 hashes。Test 授权收据写成后才读取 Test；每个 seed 验证载入状态哈希并执行一次既有完整评价器。只保留日志、哈希、统计及源码，禁止训练权重、checkpoint 与 optimizer 文件落盘。
5. 冻结授权前发生技术中断时，在新输出路径按原配置重跑并保留失败记录。授权后中断时保留已有 Test 端点，排查真实失败，任何补齐端点需遵循冻结配置与 seed 并重新验证完全相同的选中状态哈希；已完成的 Test 不重复评价。

## 8. 必要对照和消融

- R1 对历史 C3/C4（相同 batch、专家数、架构、数据、选择规则及 seed）识别 LR 单因素对 Validation 曲线、最优 epoch、峰值 AUC 和该点 LogLoss 的作用。
- R2 对 R1（同纸面 LR）测量 batch 对上述统计及训练更新频率的作用。配对均值、各 seed 方向、六格表现与训练损失共同解读。
- 纸面 LR 获选配置对历史冻结控制进行正式 Test 相同 seed 配对，分别对照原论文整体和六格 AUC。若 R2 获选，正式 Test 衡量 LR 与 batch 整体作用，LR 和 batch 各自影响依据 Validation 对照。R1、R2 落选端点保留 Validation 证据。
- 统一协议的历史最优与两新配置按第 5 节共同选参。对照 EXP068/088 及 EXP091 MMoE 等已有相同协议基线的性能，逐任务、逐域分析，不新增无关模型训练。

## 9. 日志与分析输入

沿用 `events.jsonl`、`SOURCE.json`、`POPULATION.json`、`CONFIGURATION_FROZEN.json`、`TEST_AUTHORIZED.json`、`seed_<seed>.json`、`TEST_SUMMARY.json` 与失败收据命名。冻结 JSON 包含两新候选完整轨迹摘要、原历史四候选的收据身份和验证分数、\(c_R,c_U\) 与计算次序；授权收据包括冻结哈希、候选唯一身份、五种子及三个成员的选中状态哈希。记录
- 逐成员路由 seed、参数量、实际 LR/batch/WD、每轮训练行数、标签数、更新数、联合和两个任务的 BCE 及权重；
- 每轮完整 Validation 的六格与 Macro AUC/LogLoss、peak/end gap、最高点轮次、停止/延长原因和所选状态；
- 五份正式 Test 每份同选点六格与 Macro AUC/LogLoss、均值、SD、数据支持量、与历史控制逐 seed 的配对差（均差、方向次数、95% t 区间）、与论文四项相对偏差及逐格 AUC 差、各格标签基率；
- 运行环境、GPU UUID、PID、墙钟、GPU 耗时、RSS、CUDA allocated/reserved 峰值与并发准入实测。区分本次新成本及引用的历史成本。

域规模使用自然 Train 行数，难度参照同协议基线的各域各任务 AUC，结合训练阶段分别解读任务和模型差异。研究分析记录 STRONG、MEDIUM、WEAK 证据强度、相反方向结果、配对稳定性、竞争解释与大小域改善/下降的实际取舍。

## 10. 独立 reviewer 验收

- 实际源码、CODER IMPLEMENTATION REPORT 与本设计一致，历史文件未改。配置解析验证两个 LR 与两个 batch 精确到位，其余固定训练参数与获选 EXP091 配置一致；运行日志能识别实际 optimizer LR 与每轮 batch 更新数。
- 两个数据集各五 seed、每组两种新候选、三域成员及全自然行数正确。R1/R2 的批序来自同一随机种子。确认每个 epoch 预期 optimizer step 数与实际一致，完整尾批被纳入，100% Validation 计分。模型数学与原 review 的旧证据继续有效。
- 分数独立复算，每 seed 的最早最高点、五峰均值、R1/R2 获选规则与全部六个候选的统一协议获选规则吻合。验证历史候选只引用已验收的冻结 Validation 统计。
- 用合成张量或现有协议测试核验新配置、选择逻辑、授权前 Test 访问拒绝、配置/人口/源哈希/状态不匹配的拒绝；选中状态包含三个域的全部有效参数，恢复时哈希一致。
- Test 门只允许一个纸面 LR 获选配置，覆盖五个 seed。落选、训练中、缺失候选、未授权、预算待审查及获选状态未验证均禁止访问 Test 内容。AUC 与 LogLoss 由同一状态同次评价产生。新增目录无权重、checkpoint 或优化器状态文件。
- 只有独立 reviewer 作出 PASS 或 PASS WITH FIXES 且阻塞已修正后运行；实际 GPU 日志和收据齐备后按原精度核算四项目标。Reviewer 通过表示实验实施可靠，性能达标由结果独立判定。

## 11. 证伪、后续调查和停止条件

H1 的预测是 R1 相对历史控制能在五 seed 的完整 Validation 曲线中产生可重复的优化或概率质量变化。H2 的预测是 R2 相对 R1 能产生随实际更新频率改变的稳定差异，且可由训练损失、Validation 曲线与六格位置解释。分别以配对均差及五 seed 方向检验，4/5 以上同方向为重复证据，方向混杂或差异处于种子波动范围内削弱对应解释。正式复现目标按第 1 节独立验收。若原超标指标绝对相对偏差均缩小并达到目标，同时原已达标项继续达标，支持该训练条件能解释偏差。若绝对偏差改善但仍超标，结论为部分解释；若偏差持平、扩大或达标项越界，削弱训练条件解释。对于 LR 与 batch 联合条件，以 R1/R2 Validation 对照限定单因素归因。

四项达标后结束此复核。未达标时，利用已有 Validation 与源证据按下列路径定位具体问题，并完整报告本次结果。

1. 若预算审查触发，保持原条件补足训练预算，并按同一 Validation 选择流程完成。先处理实际训练、人口或计分错误；确认错误影响了训练、输出或比较后，按原协议修复并重跑受影响组，保存原失败记录。
2. 若某域、某任务的 AUC 或 LogLoss 差异异常，复核该格 Train/Validation 自然支持量、标签分布与批消费、训练 BCE、选择轮次和预测概率质量。关联公开数据处理及总体口径差异，寻找独立源证据。
3. 若取得作者实际 PLE-MTL 的训练脚本、精确 WD、专家/塔结构、归一化、任务权重或分割聚合定义等具体可归因的新证据，则为其独立记录来源和因果影响路径，优先使用最小单因素 Validation 对照。此类新证据下的进一步正式复现须先形成独立设计并审查，其设置和正式读出条件在新一轮 Test 前即由来源与验证规则确定。若仅证实作者的数据划分与统一 EXP091 不同，记录口径差异，统一协议保持固定。
4. 若当前来源核查、预注册矩阵、预算和实现检查均完成且没有新增可验证的协议错误或源证据，结束当前有限实验，注明未达标的指标、实际偏差及无法确定的作者配置。公开数值与本地总体差距属于待解释结果，禁止以论文数值误差作为训练、选择或新的 Test 候选生成条件。
