# EXP088 · 七个公开推荐模型在统一三域双任务协议下的比较

MovieLens-1M 上，七个新基线的 Macro AUC 在五个配对 seed 上均低于 EXP068 的 M3oE。KuaiRand-Pure 上，MGOE 的 Macro AUC 最高，较 HyperGate 平均高 0.003053。该差值来自三个域一致的点击排序收益，伴随两个域的长观看 AUC 下降和整体 LogLoss 上升。HiNet 在 KuaiRand 上取得最低 Macro LogLoss，并在五个 seed 上均优于 HyperGate。 [选中 Test 主表](final/test_performance.csv) · [配对汇总](final/test_paired_summary.csv)

## 实验与适配

EXP088 沿用 EXP068 的 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`，匹配数据版本、有序样本人口、自然 80/10/10 划分、标签和评价指标。每个 seed 的 Macro AUC 与 Macro LogLoss 对六格等权。每个模型和数据集在 seed 2022 上按配置顺序试两个初始学习率，各轨迹取 Validation Macro AUC 最早最高点。同分先取首个学习率。原选中状态直接晋级，其余四个 seed 在冻结的初始学习率下独立初始化并执行相同选点规则。冻结配置、状态和样本身份后，每个正式 seed 取得一次 Test 读数。 [公共设计](../../experiments/published_models_20261215/DESIGN.md) · [划分、配置和选点](REPRODUCTION.md#数据路由与选点) · [逐 seed 选点和凭证](final/test_seed_metrics.csv)

| 模型 | 本地比较中的成员与主要适配 |
| --- | --- |
| MGOE | 每域一个双任务模型。保留宏图、专家融合、级联与频数校正，用 Train 重建双侧图和历史，修正邻居注意力轴及参数注册，用评分阈值或点击与长观看映射两任务事件。 |
| MMFI | 一个联合 MDMT 模型。保留场景–任务条件、成对交互与硬稀疏读出，采用公开实现的向量读出和 BatchNorm/ReLU 塔。两数据集分别有 21 和 528 个字段对。 |
| MPT-Rec | 每域一个双任务模型。采用公开 `two_task` 流程，保留任务提示、共享和融合预测损失、梯度反转及每两轮的 Train 潜在任务重分配。 |
| STEM | 每域一个双任务模型。复用已有 embedding 和专家层，保留共享及任务特有 embedding 和跨任务专家的梯度限制。 |
| HiNet | 一个 CGC 修正后的联合 MDMT 模型。保留 SEI、SAN 和六个预测塔，按四专家归一化 CGC，并用观测域的两项标签计算 BCE。 |
| PLE+SDSP | 两个独立的三域单任务 MDR 成员。保留 PLE、选择性共享和原型重建，以及 5 epoch 热身和随后的逐任务域选择，加入自然尾批。 |
| AREAD | 两个独立的三域单任务 MDR 成员。保留 MMoE、HEI、HEMP 和 Train 反事实增强，将掩码刷新改为全局步，隔离候选采样流并修正候选状态及域索引。 |

这七组结果对应以固定公开源码和论文为依据、迁移到本项目输入与评价协议的实现。原论文的数据、场景及标签定义、选点策略和个别实现细节随模型而异。例如 MMFI 全文复审核实论文的标量推导、dropout 和超参数与公开实现存在差异，本地沿用后者。每个模型的论文、公开提交、本地改动、运行入口和独立审查均有记录。 [复现说明](REPRODUCTION.md#论文公开实现与本地适配) · [MMFI 全文复审](../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15)

七个模型均完成设计、实现、独立审查、正式执行与结果分析。两个数据集的 14 组均覆盖 seeds 2022–2026，共 70 条正式独立轨迹，未完成组合为零。核验覆盖 104 份源码文件、14 份配置冻结，以及 70 个官方端点的单次 Test 授权、选中状态和最早 Validation 最大值。正式性能来自封存的 Test 标量。EXP068 提供 110 个历史选中读数，来自 70 条训练轨迹，`online` 和 `fixed_ema` 共用底层轨迹时各自保留读数。合并后共 180 个端点、2,520 个指标值，核对了 252 行均值与样本标准差、4,060 个逐 seed 差值及 588 行配对汇总和区间。 [完整性表](tables/cohorts.csv) · [原始端点与凭证](raw/) · [逐 seed 指标](final/test_seed_metrics.csv) · [表格重建](REPRODUCTION.md#从官方标量记录重建表格)

## 选中 Test 的 Macro 性能

表值为五 seed 均值 ± 样本标准差。三个历史公开模型均使用 EXP068 的 `online` 读数。

| 来源与模型 | MovieLens AUC ↑ | MovieLens LogLoss ↓ | KuaiRand AUC ↑ | KuaiRand LogLoss ↓ |
| --- | ---: | ---: | ---: | ---: |
| EXP088 MGOE | 0.746638 ± 0.001956 | 0.568538 ± 0.007509 | **0.685166 ± 0.002931** | 0.463769 ± 0.007190 |
| EXP088 MMFI | 0.764279 ± 0.001023 | 0.506819 ± 0.003672 | 0.651639 ± 0.007751 | 0.473897 ± 0.022940 |
| EXP088 MPT-Rec | 0.659240 ± 0.005043 | 0.551556 ± 0.001783 | 0.607096 ± 0.014485 | 0.439809 ± 0.003016 |
| EXP088 STEM | 0.763083 ± 0.000486 | 0.508483 ± 0.001650 | 0.654843 ± 0.001273 | 0.444745 ± 0.004632 |
| EXP088 HiNet | 0.754067 ± 0.006234 | 0.511224 ± 0.001460 | 0.679185 ± 0.002628 | **0.427409 ± 0.002148** |
| EXP088 PLE+SDSP | 0.771255 ± 0.001688 | **0.493879 ± 0.001963** | 0.651001 ± 0.001157 | 0.440569 ± 0.000850 |
| EXP088 AREAD | 0.767357 ± 0.001163 | 0.499295 ± 0.002188 | 0.669871 ± 0.005928 | 0.440117 ± 0.008929 |
| EXP068 M3oE | **0.775190 ± 0.001136** | 0.494891 ± 0.004690 | 0.671907 ± 0.006145 | 0.437172 ± 0.002751 |
| EXP068 HyperGate | 0.771412 ± 0.001267 | 0.498554 ± 0.002287 | 0.682113 ± 0.001449 | 0.440590 ± 0.003848 |
| EXP068 AutoIFS | 0.772425 ± 0.000868 | 0.496094 ± 0.001845 | 0.678597 ± 0.003397 | 0.432992 ± 0.003248 |

表中粗体为所列公开模型的各列最优均值。EXP068 自研组合的 AUC 最高点分别为 MovieLens 上 `GAUSSIAN_A1/fixed_ema` 的 0.779357 ± 0.000393，以及 KuaiRand 上 `P01/fixed_ema` 的 0.680609 ± 0.005528。自研组合的最低 LogLoss 分别为 `C_MIX/online` 的 0.494027 ± 0.002953 和 `GAUSSIAN_A1/fixed_ema` 的 0.434283 ± 0.002164。KuaiRand 上 MGOE 比 P01 的该读数高 0.004557（AUC 4/5 胜），LogLoss 高 0.028301（0/5 胜）。 [全部模型与六格](final/test_performance.csv) · [MGOE 对八组自研读出的配对](final/test_mgoe_variant_pairs.csv) · [EXP088 六格结果](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP088.md) · [EXP068 结果](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP068.md)

## 配对表现与证据强度

主要参照为 MovieLens 的 M3oE 和 KuaiRand 的 HyperGate。差值为模型减参照，AUC 越高、LogLoss 越低越好。双侧 95% Student t 区间反映固定 Test 划分上配对训练 seed 的波动，样本量为五。去除用于选学习率的 seed 2022 是敏感性分析。**STRONG** 表示在此协议下五 seed 方向一致且有相应的效应重复证据，**MEDIUM** 表示方向得到多数 seed 支持、区间或参照敏感性仍留有不确定性，**WEAK** 表示微小、方向混合或随 seed 子集反转的差异。区间按单项计算，六格和多模型分析涉及多重比较。 [逐 seed 配对](final/test_paired_seed.csv) · [五 seed 配对汇总](final/test_paired_summary.csv) · [四 seed 敏感性及任务、域边际](tables/paired_summary.csv)

**MovieLens，STRONG。** 七个新模型的 Macro AUC 在五个 seed 上均低于 M3oE。最接近的 PLE+SDSP 差值为 −0.003934，95% 区间 [−0.005573, −0.002295]，`rating > 3` 与 `rating > 4` 分别低 0.001946 和 0.005923。AREAD 居新模型第二，Macro AUC 差值为 −0.007833。MMFI、STEM、HiNet、MGOE 和 MPT-Rec 两项任务的平均 AUC 也均低于 M3oE。MGOE 的两任务差值分别为 −0.017436 和 −0.039668，六格均五次落后，Macro LogLoss 升高 0.073647。 [五 seed 配对](final/test_paired_summary.csv) · [任务边际](tables/paired_summary.csv)

**MovieLens 的 LogLoss，WEAK。** PLE+SDSP 均值 0.493879，低于 M3oE 0.001012（3/5 胜），去掉 seed 2022 差值反为 +0.001104。它也低于 AutoIFS 0.002215（4/5 胜），五 seed 区间含零。其余六个新模型的平均 Macro LogLoss 均高于 M3oE。 [逐 seed 配对](final/test_paired_seed.csv) · [敏感性汇总](tables/paired_summary.csv)

**KuaiRand 的 MGOE Macro AUC，MEDIUM。** 对 HyperGate 的 +0.003053 在五 seed 中四胜，95% 区间 [−0.001341, +0.007447]。去掉 seed 2022 后为 +0.003215（3/4 胜），区间仍含零。唯一负差为 seed 2026 的 −0.000112，对应 KuaiRand MGOE 的唯一 CUDA 轨迹，四条 CPU 轨迹的平均配对差值为 +0.003844。现有配对无法区分 seed 与设备后端的影响。对 M3oE 和 AutoIFS 的平均 AUC 差值分别为 +0.013259 和 +0.006569，均为五胜。两个数据集共 14 项主要 AUC 对比中，其余 13 项各自五次落后。按预先规定的实用门槛，平均 Macro AUC 至少增加 0.003 且每格平均差值至少为 −0.001，两数据集均无达标模型。MGOE 在 KuaiRand 通过总均值门槛，`d0t1` 和 `d2t1` 平均 AUC 分别下降 0.012919 和 0.031923。 [公开参照配对](final/test_paired_summary.csv) · [逐 seed 配对](final/test_paired_seed.csv) · [逐 seed 设备记录](tables/seed_cost.csv) · [预设门槛](../../experiments/published_models_20261215/DESIGN.md#2-hypothesis)

**KuaiRand 的 MGOE 任务分化，STRONG。** `is_click` AUC 平均高 0.017089，三个域各五次提高。`long_view` 平均低 0.010982，五次低于参照。d1 两项任务的 AUC 均提高，d0 和 d2 的长观看下降，其中 d2 五次下降。Macro LogLoss 平均高 0.023179，五次均较差，最大格差在 `d1t1`（+0.075596）。MovieLens 的两项任务均呈 AUC 下降，显示 KuaiRand 的点击优势依赖数据和任务条件。 [六格配对](final/test_paired_summary.csv) · [任务边际](tables/paired_summary.csv)

**KuaiRand 的 HiNet LogLoss，STRONG 对 HyperGate，MEDIUM 对 AutoIFS。** HiNet 的 Macro LogLoss 为 0.427409，对 HyperGate 平均差 −0.013180、五胜，95% 区间 [−0.017969, −0.008392]。按域看，d1 与 d2 分别低 0.036515 和 0.010080，d0 高 0.007054，三个方向均在五 seed 重现。对 AutoIFS 平均差 −0.005583（4/5 胜），区间 [−0.011670, +0.000505]。HiNet 对 HyperGate 的 Macro AUC 低 0.002928（0/5 胜，95% 区间 [−0.005977, +0.000122]），d1 和 d2 的平均 AUC 分别高 0.005520 和 0.002407，d0 低 0.016709。 [主要及次要参照配对](final/test_paired_summary.csv) · [域边际](tables/paired_summary.csv)

KuaiRand 上 STEM 的 d1 平均 AUC 高 0.002983（4/5 胜），d0 和 d2 则低 0.059815 和 0.024977（均 0/5 胜）。MMFI 和 MPT-Rec 在三域及两任务的平均 AUC 均落后。PLE+SDSP 三域的平均 AUC 也落后，Macro LogLoss 仅低约 0.000020。AREAD 在 `d1t0` 平均 AUC 近乎持平（+0.000051），该域长观看 LogLoss 低 0.012686（5/5 胜）。AREAD 和 MPT-Rec 的 Macro LogLoss 平均分别低 0.000473 和 0.000780，均为 **WEAK**。去掉 seed 2022 后 AREAD 的差值变为 +0.001856，MPT-Rec 降至 −0.000881（2/4 胜），两者对 AutoIFS 的五 seed 平均 LogLoss 均较高。 [逐格差值](final/test_paired_summary.csv) · [域、任务及敏感性汇总](tables/paired_summary.csv)

## 域规模、标签与解释

MovieLens 的 d0、d1、d2 对应年龄组 `{1,18}`、`{25}`、`{35,45,50,56}`，t0 和 t1 为 `rating > 3` 和 `rating > 4`。KuaiRand 的三个域对应 `tab=0`、`tab=1`、`tab=4`，任务为 `is_click` 和 `long_view`。训练规模取自然 Train 行数，Test 支持按实际正、负样本数列出。参照 AUC 为主要历史模型的两任务等权平均，用于描述给定参照的排序难度。 [数据和路由](REPRODUCTION.md#数据路由与选点)

| 数据集与域 | Train 行数 | Test 行数 | t0 正 / 负（正例率） | t1 正 / 负（正例率） | 参照 AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens d0 | 155,949 | 27,687 | 14,281 / 13,406（51.6%） | 4,964 / 22,723（17.9%） | 0.777735 |
| MovieLens d1 | 318,599 | 41,434 | 22,072 / 19,362（53.3%） | 7,031 / 34,403（17.0%） | 0.787789 |
| MovieLens d2 | 325,619 | 30,900 | 18,099 / 12,801（58.6%） | 6,324 / 24,576（20.5%） | 0.760044 |
| KuaiRand d0 | 172,782 | 2,613 | 228 / 2,385（8.7%） | 120 / 2,493（4.6%） | 0.665131 |
| KuaiRand d1 | 1,743,898 | 246,284 | 51,847 / 194,437（21.1%） | 27,415 / 218,869（11.1%） | 0.713693 |
| KuaiRand d2 | 89,452 | 1,870 | 1,100 / 770（58.8%） | 827 / 1,043（44.2%） | 0.667514 |

MovieLens 的 d2 拥有最多训练行，参照 AUC 却低于 d1 和 d0。KuaiRand 的两个较小域 d0 与 d2 参照 AUC 相近，正例率和 Test 正例支持相差较大，HiNet 在这两个域的 AUC 与 LogLoss 差值方向相反。STEM 和 MGOE 在 KuaiRand 的最大域 d1 均取得正的域平均 AUC 差值。这些结果对跨模型的“小域改善、大域退化”给出反例，域规模作为主要解释的证据为 **WEAK**。KuaiRand 的 d1 行占比由 Train 的 86.9% 增至 Test 的 98.2%，六格等权会给予稀有单元和高流量单元相同权重。Test 实例在五 seed 间复用，配对区间的适用范围是该划分上的训练波动。 [原始 Train 频数](REPRODUCTION.md#数据路由与选点) · [Test 支持及参照指标](tables/seed_metrics.csv) · [域与任务边际](tables/paired_summary.csv)

任务语义、流量分布、输入信息和优化阶段均可形成竞争解释。MGOE 从实体 ID、时间和 Train 图与历史取得额外信息，图边和历史选择又依赖本地事件定义，其成绩反映这组输入与模型的共同作用。HiNet 的 SAN 末层 ReLU 在 MovieLens 的 seeds 2023–2026 和 KuaiRand 的 seeds 2022–2023 初始时将三个域的打分归零，打分器与场景 embedding 的梯度路径随之关闭，迁移权重固定而 SEI 表征继续学习。AREAD 仅在掩码候选适配中采用 Train 反事实行，保留供给样本正标签并改写域，重复抽样受有限供给集约束。MovieLens 两任务的供给样本为 201、70 行，各抽 80,016 次，KuaiRand 为 157、3,466 行，各抽 200,613 次。候选搜索依赖这一生成假设和重复度。不同目标与路由、原生阶段和停止条件同时变化，性能比较对应完整模型及适配流程。 [MGOE 图协议](REPRODUCTION.md#数据路由与选点) · [HiNet SAN 审查](../../experiments/published_models_20261215/HiNet/REVIEW.md#5-remaining-risks) · [AREAD 增强与审查](../../experiments/published_models_20261215/AREAD/REVIEW.md#frozen-train-audit)

区分训练预算和模型、数据适配差异的后续实验可先用 MPT-Rec。原配置的选中点在第 10 轮上限的比例为 MovieLens 5/5、KuaiRand 4/5。PLE+SDSP 的 KuaiRand 结果也有 3/5 在第 20 轮达到最优。可预注册 MPT-Rec 的固定 10 轮和延长至 30 轮两条 Validation 轨迹，保持同 seed、特征、任务和起始学习率，并在同一设备上以匹配更新预算的 M3oE 或 HyperGate 作为参照。若 MPT-Rec 延长后反复缩小验证差距，预算不足解释获得支持。若差距保持且曲线稳定，该解释受到削弱。 [原始配置](raw/configs/MPT-Rec.json) · [选点与停止记录](tables/seed_cost.csv)

## 训练预算、资源与完成状态

下表参数量合计每个 seed 的所有成员。epoch 按 seeds 2022–2026 顺序列出。Fit 是保留轨迹从构建到停止的五 seed 平均分钟数，含训练、原生回调与 Validation。搜索是 seed 2022 落选学习率的一次额外拟合时间。峰值显存为五 seed 中最大的 PyTorch 预留显存，CUDA 使用 RTX 3090。参数、成本和阶段按实际模型配置报告，预算、后端和共享设备负载存在差异。 [逐 seed 配置、设备、更新次数和成本](tables/seed_cost.csv) · [成本汇总](tables/cost_summary.csv) · [EXP068 历史成本](raw/resources/exp068_costs.csv)

| 数据集 | 模型 | 参数 | 初始 LR | 选中 epoch | 设备 | Fit / 搜索（分钟） | 峰值预留显存（MiB） |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| MovieLens | MGOE | 5,773,656 | 5e−3 | 5, 6, 6, 5, 4 | CPU | 197.5 / 180.6 | — |
| MovieLens | MMFI | 415,767 | 1e−3 | 3, 4, 3, 4, 3 | CPU | 29.0 / 20.3 | — |
| MovieLens | MPT-Rec | 272,052 | 1e−3 | 10, 10, 10, 10, 10 | CPU | 5.2 / 2.8 | — |
| MovieLens | STEM | 4,219,185 | 1e−3 | 5, 4, 5, 6, 5 | CPU | 19.9 / 31.8 | — |
| MovieLens | HiNet | 1,642,671 | 3e−4 | 19, 10, 4, 12, 4 | CUDA | 1.4 / 1.4 | 314 |
| MovieLens | PLE+SDSP | 598,014 | 1e−2 | 10, 6, 7, 12, 9 | CUDA | 2.1 / 2.9 | 58 |
| MovieLens | AREAD | 1,748,430 | 1e−3 | 8, 11, 9, 9, 8 | CUDA | 26.5 / 10.2 | 130 |
| KuaiRand | MGOE | 7,458,246 | 5e−3 | 1, 1, 1, 2, 2 | CPU ×4、CUDA ×1 | 542.0 / 457.1 | 470 |
| KuaiRand | MMFI | 6,829,558 | 1e−3 | 5, 4, 5, 5, 5 | CUDA | 35.7 / 74.6 | 1,528 |
| KuaiRand | MPT-Rec | 282,420 | 1e−3 | 10, 10, 2, 10, 10 | CPU | 22.5 / 19.6 | — |
| KuaiRand | STEM | 5,245,041 | 5e−4 | 10, 9, 11, 12, 10 | CPU | 89.4 / 88.2 | — |
| KuaiRand | HiNet | 3,566,457 | 3e−4 | 16, 14, 11, 14, 15 | CUDA | 10.3 / 9.0 | 398 |
| KuaiRand | PLE+SDSP | 430,592 | 1e−3 | 20, 17, 20, 20, 19 | CUDA | 20.4 / 6.4 | 84 |
| KuaiRand | AREAD | 2,894,926 | 5e−4 | 19, 15, 13, 16, 20 | CUDA | 58.3 / 45.9 | 218 |

正式端点由 34 条 CPU 轨迹和 36 条 CUDA 轨迹产生。KuaiRand MGOE 的 CPU Fit 平均约 11.266 小时，CUDA seed 2026 为 0.101 小时，表内该组跨后端均值用于成本对账。70 条保留 Fit 累计 88.349 进程小时，14 条落选学习率候选累计 15.849 小时，两项合计 104.198 进程小时。各模型无独立预训练。MPT-Rec 的重分配平均耗时 0.59 / 3.51 分钟（MovieLens / KuaiRand）。PLE+SDSP 热身训练平均为 0.79 / 4.45 分钟，之后的域选择阶段训练为 1.21 / 15.29 分钟。AREAD 的物品身份投影、增强构建、热身、掩码刷新、候选适配和打分合计平均 4.36 / 7.77 分钟。上述阶段时间均已纳入 Fit。MGOE 图及行键的冷启动构建时间为 34.26 / 312.09 秒，五 seed 共享摊销为每 seed 6.85 / 62.42 秒。实测创建、已有缓存及图访问收据可分别核对。 [逐 seed 和原生阶段成本](tables/seed_cost.csv) · [图访问](tables/graph_access.csv) · [图成本](tables/graph_cost_summary.csv)

15 次未完成尝试均发生于 Test 授权前，单列于中断台账。KuaiRand 的 MMFI seed 2022 在 CPU 上中断前已记录 100,920.833 秒墙钟时间。用户明确每张物理卡的 8,192 MiB 上限累计本会话进程的实际显存，进程数不限，调度仍按整卡当前显存和功耗及物理容量检查。随后两个学习率候选在同一 CUDA 后端均从随机初始化完整执行，CPU 快照标记为已替代并清理。该 CPU 尝试与其他中断尝试均在正式 Fit 累计之外。 [中断台账](raw/resources/interrupted_attempts.tsv) · [CPU 交接及清理凭证](raw/resources/mmfi_kuairand_2022_cpu_handoff.json) · [会话准入记录](raw/resources/session_admission_20261216.jsonl) · [扩展执行和资源](raw/resources/EXP088_supplement_execution_20261216.json)
