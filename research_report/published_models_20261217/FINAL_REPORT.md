# EXP091 公开基线补充实验

在固定的 EXP088 切分和种子 2022–2026 下，MultiFS–DeepFM 在四个新增模型中两套数据的 Test Macro AUC 都最高，逐个与其余三个模型配对均为 5/5 胜（**STRONG**）。MovieLens-1M 的最低 Macro LogLoss 来自 STAR，KuaiRand-Pure 则来自 MultiFS–DeepFM。四个模型相对各自同口径主参照的 Macro AUC 均为 0/5 胜，也均未达到预设的宏均增益与逐格下限。MultiFS 获选配置的 20 个种子×任务成员在三个域均保留整个输入，直接否证了本地获选配置能在域之间筛出不同特征的预期（**STRONG**）。主表可使用这四个模型在 EXP088 协议下的本地适配结果。 [论文主表](MAIN_TABLE.md) · [正式性能](final/test_performance.csv) · [配对统计](final/test_paired_summary.csv) · [硬掩码](final/multifs_masks.csv)

## 实现与公开版本

| 模型 | 本地架构与主要适配 |
| --- | --- |
| MMoE，KDD 2018 | 每个域独立训练一个双任务模型。两个任务各用无偏置 softmax 门混合同域的专家池，再由各自的塔读出。固定参考实现用带偏置门及 `[512,256]` 专家，本地采用论文的无偏置门、单层 256 宽 ReLU 专家和 `[128,64]` 塔。论文的 Census-income 与工业实验使用各自的任务、优化与选参设置。 [论文](https://doi.org/10.1145/3219819.3220007) · [固定 PyTorch 实现](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/mmoe.py) · [本地设计](../../experiments/published_models_20261217/MTL_DESIGN.md) |
| PLE，RecSys 2020 | 每个域独立训练一个双任务模型。两层 CGC 各有任务专属专家与共享专家，第一层有共享门，末层的共享专家由两任务门读取。参考代码还注册一个末层未调用的共享门，本地只构造参与计算的门。两层专家宽 256 和 128，任务塔宽 64。每行两标签均可观察，任务权重固定为 0.5 和 0.5，衰减率均为 1。MMoE 与 PLE 都采用 logits BCE 和 Validation 选点，固定参考的训练入口采用概率 BCE 并逐轮读取 Test。 [论文](https://doi.org/10.1145/3383313.3412236) · [固定 PyTorch 实现](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/ple.py) · [固定参考训练入口](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/main.py#L151) · [本地设计](../../experiments/published_models_20261217/MTL_DESIGN.md) |
| STAR，CIKM 2021 | 每个任务独立训练一个三域模型。主路逐层相乘共享与域私有权重、相加偏置，末层也使用星形分解。辅助路接收公共特征和独立域向量，两路 logits 相加。本地沿用论文的单域批次和域内 Partitioned Normalization（PN），保留尾批。Scenario-Wise-Rec 在训练和推理均计算整批统计，QunBB 使用域内 BN，但将 PN 的 γ 相加，末层走共享投影。原论文工业历史特征及展示量加权 AUC 在本地适配中对应 EXP088 的固定字段与六格等权评价。 [论文 §3.2–4.1](https://arxiv.org/pdf/2101.11427v5#page=4) · [Scenario-Wise-Rec](https://github.com/Xiaopengli1/Scenario-Wise-Rec/blob/60e63e596b3adc20a18bf9faddaf30f6f3c038c4/scenario_wise_rec/models/multi_domain/star.py#L78-L118) · [QunBB](https://github.com/QunBB/RecSys/blob/b145ae5e4cf9d4ca2c399fffd19e71885b396a20/recsys/multidomain/star.py#L45-L97) · [本地设计](../../experiments/published_models_20261217/STAR_DESIGN.md) |
| MultiFS–DeepFM，WSDM 2024 | 每个任务独立训练一个三域模型。沿用作者 AliCCP 配置的共享嵌入、二阶 FM 和三域专属 MLP，原代码无独立一阶分支。作者三域入口关闭 BN、零 dropout，论文实验节报告使用 BN。本地逐轮打乱自然 Train 并逐行处理混合批，上游按分域文件首行路由、跨轮复用批列表。三域正则按自然批域占比加权，系数按论文目标定义及作者三域入口对应。 [论文](https://doi.org/10.1145/3616855.3635859) · [固定作者代码](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py) · [本地设计](../../experiments/published_models_20261217/MULTIFS_DESIGN.md) |

STAR 的 PN 在训练时使用当前域批次的可微均值和总体方差（分母为域内样本数），单例方差为零，缺席域跳过更新。缩放为 `γ × γ_d`，平移为 `β + β_d`。域移动统计用 0.99 衰减率，`epsilon=1e-6`，两者均为本地固定值。Validation 和 Test 按每行所属域读取冻结统计。 [实现与独立审查](../../experiments/published_models_20261217/REVIEW.md#2-逐项核验)

MultiFS 先训练共享门、三域私有门和阈值，搜索温度由 1 升至 100，目标由域 BCE、三倍共享 BCE、稀疏项和重叠项组成。搜索末轮按门权重严格大于零和作者阈值规则生成硬掩码，并记录与论文布尔并集的差异。随后将共享嵌入和三个 MLP 回绕到首轮搜索结束状态，保留末轮门、阈值和硬掩码，以空状态 Adam 用固定掩码训练 final。共享视图仍由三个头共同监督。 [作者掩码与回绕](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L43-L75) · [本地设计与源码](../../experiments/published_models_20261217/MULTIFS_DESIGN.md)

## 固定评价与五种子结果

使用 EXP088 的 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。沿原行序按 80/10/10 划分，保留原行键、自然样本及所有尾批。词表和 MovieLens 年龄缩放在 Train 拟合，普通类别的 OOV 编号为 0，域编号 0 是有效值。MovieLens 的八个输入字段和 KuaiRand 的 34 个类别字段沿用项目协议。各成员保有独立的参数、Adam 和随机流，未加入 EMA 或 HA-VAT。 [共用设计](../../experiments/published_models_20261217/DESIGN.md) · [字段、输入指纹和启动方式](REPRODUCTION.md)

| 数据集 | 域 d0 / d1 / d2 | 任务 t0 / t1 | Train / Validation / Test | 各域 Train | 各域 Test |
| --- | --- | --- | --- | --- | --- |
| MovieLens-1M | 年龄组 {1,18} / {25} / {35,45,50,56} | rating > 3 / rating > 4 | 800,167 / 100,021 / 100,021 | 155,949 / 318,599 / 325,619 | 27,687 / 41,434 / 30,900 |
| KuaiRand-Pure | tab=0 / 1 / 4 | is_click / long_view | 2,006,132 / 250,767 / 250,767 | 172,782 / 1,743,898 / 89,452 | 2,613 / 246,284 / 1,870 |

一轮完成全部成员的训练后，按原行位置和任务列回填 logits，用一次 FP32 sigmoid 计算三域×双任务的 AUC 和 LogLoss。两项 Macro 分别等权平均六格。MMoE、PLE、STAR、MultiFS 每数据集分别搜索 4、4、2、3 个候选，批大小依次为 2048、2048、2000、4096。每个候选跑完五个种子。各 seed 按未舍入 Validation Macro AUC 在 final 选峰，精确并列取最早轮，再用五个峰的均值选候选，并列取配置中的首项。各组先冻结胜者和五个状态，经正式授权后打开一次 Test，每个 seed 一次预测同时生成两项指标。 [复现说明](REPRODUCTION.md) · [冻结示例](raw/MultiFS/kuairand/CONFIGURATION_FROZEN.json) · [授权示例](raw/MultiFS/kuairand/TEST_AUTHORIZED.json)

下表为 Test Macro 的五 seed 均值 ± 样本 SD，轮次按 2022、2023、2024、2025、2026 排列。学习率为 Adam 初始学习率，C 编号为各模型配置中的候选次序。六格双指标、域和任务均值以及逐 seed 状态收据见主表和明细。 [论文主表](MAIN_TABLE.md) · [全部分区均值及 SD](final/test_performance.csv) · [40 个正式端点](final/test_seed_metrics.csv)

| 数据集 | 模型 | AUC ↑ | LogLoss ↓ | 胜者参数 | 五个选中轮 |
| --- | --- | ---: | ---: | --- | --- |
| MovieLens-1M | MMoE | 0.760661 ± 0.000479 | 0.504922 ± 0.002364 | C1，LR .001，8 专家 | 7 / 6 / 7 / 8 / 7 |
| MovieLens-1M | PLE | 0.761027 ± 0.000545 | 0.508877 ± 0.005336 | C3，LR .001，每组 2 专家 | 7 / 12 / 7 / 9 / 7 |
| MovieLens-1M | STAR | 0.763982 ± 0.000248 | **0.503833 ± 0.001972** | C1，LR .001 | 5 / 5 / 4 / 6 / 6 |
| MovieLens-1M | MultiFS–DeepFM | **0.768222 ± 0.000524** | 0.504758 ± 0.001871 | C3，LR .001，搜索 10 轮 | 4 / 5 / 5 / 5 / 5 |
| KuaiRand-Pure | MMoE | 0.665885 ± 0.004878 | 0.449975 ± 0.003973 | C4，LR .0003，4 专家 | 16 / 18 / 17 / 21 / 15 |
| KuaiRand-Pure | PLE | 0.666486 ± 0.004791 | 0.453890 ± 0.011815 | C4，LR .0003，每组 2 专家 | 17 / 16 / 16 / 21 / 24 |
| KuaiRand-Pure | STAR | 0.661059 ± 0.004149 | 0.446579 ± 0.006916 | C2，LR .0005 | 23 / 30 / 16 / 23 / 17 |
| KuaiRand-Pure | MultiFS–DeepFM | **0.676271 ± 0.001524** | **0.439257 ± 0.004764** | C1，LR .0003，搜索 5 轮 | 11 / 7 / 12 / 8 / 9 |

### 训练阶段与预算

设计规定 final 至少 20 轮，距最近一次严格峰值至少 10 轮方可早停。若 E50 严格刷新则用原参数、Adam 和随机流连训，最多到 E75。130 条完整轨迹的峰值分布在 E3–30，末轮在 E20–40，峰后均有 10–17 轮，全部由 patience 结束。相对 AUC 选中轮，130 条轨迹末轮的训练目标在各成员均下降，Validation Macro AUC 均下降且 Macro LogLoss 均上升。获选的 40 条轨迹中，37 条在 AUC 选中轮的 Validation LogLoss 高于该轨迹 final 的最小值。LogLoss 曲线用于诊断，正式读出一律使用 AUC 选点。 [预算设计](../../experiments/published_models_20261217/DESIGN.md#L34) · [全部候选曲线索引](final/candidate_seed_cost.csv)

以 KuaiRand PLE C4 seed 2026 为例，E17 到 E24 的三域训练目标分别由 0.19791 降至 0.17301、0.49558 降至 0.48019、0.57395 降至 0.53967。Validation AUC 由 0.67154 升至 0.67284，同时 LogLoss 由 0.44094 升至 0.46254。末轮 E34 退至 0.65889 / 0.49187。正式端点是 E24，Test LogLoss 为 0.47370。这条曲线展示了继续优化训练目标、改善排序和改善概率损失之间的分离。 [Validation 轨迹](raw/PLE/kuairand/events.jsonl#L725-L745) · [正式端点](raw/PLE/kuairand/seed_2026.json)

MovieLens 的四组 Test AUC 均值均高于各自所选 Validation AUC 均值，KuaiRand 四组则均低于。固定历史参照在两集也各有 9/10 个模型同方向，例外分别是 MPT-Rec 和 SDSP。这种跨模型的一致性提示共同切分条件可能影响结果（**MEDIUM**）。现有记录无法确定具体原因。 [本次 Validation 与 Test](final/test_seed_metrics.csv) · [历史逐 seed 对照](final/test_paired_seed.csv)

## 同口径比较与域任务结构

预设主参照是 MovieLens 的 M3oE online（AUC 0.775190，LogLoss 0.494891）和 KuaiRand 的 HyperGate online（AUC 0.682113，LogLoss 0.440590）。配对差为本地减参照，95% t 区间描述同一固定切分的五个种子，不反映切分间变异。八组 AUC 配对均为 0/5 胜且区间全负（**STRONG**）。预设门槛要求宏均差至少 +0.003、六格平均差各不低于 −0.001，八组均未通过。KuaiRand 的 MultiFS–DeepFM 对主参照的 LogLoss 差为 −0.001333，3/5 更低，区间 [−0.007952, +0.005287]（**WEAK**）。 [判定门槛](../../experiments/published_models_20261217/DESIGN.md) · [两项指标完整区间](final/test_paired_summary.csv)

| 数据集 | MMoE ΔAUC [区间] | PLE ΔAUC [区间] | STAR ΔAUC [区间] | MultiFS–DeepFM ΔAUC [区间] |
| --- | --- | --- | --- | --- |
| MovieLens | −.014529 [−.015949, −.013109] | −.014162 [−.015265, −.013060] | −.011207 [−.012739, −.009676] | −.006967 [−.008163, −.005771] |
| KuaiRand | −.016228 [−.022632, −.009823] | −.015627 [−.020946, −.010308] | −.021053 [−.025979, −.016128] | −.005841 [−.009001, −.002682] |

在固定的 EXP068/088 十个历史 online 参照与四个新模型中，MultiFS–DeepFM 两集均排 AUC 第五。KuaiRand 历史 MGOE AUC 最高（0.684688），其 LogLoss 为 0.465299，历史最低来自 HiNet（0.427409）。同在 KuaiRand，MultiFS 相对本地 M3oE 的 AUC 为 +0.004365，4/5 胜，区间 [−0.001877, +0.010606]，其中 d1t1 落后 0.005650，宏 LogLoss 高 0.002085。相对本次 MMoE 和 PLE，MultiFS 的 KuaiRand d0t0 AUC 也分别低 0.008936 和 0.009282。组级排序和逐格表现给出不同信息。 [历史与本次配对](final/test_paired_summary.csv) · [六格实测](final/test_performance.csv)

十个历史参照、十四模型名次及历史 Validation→Test 方向固定于 `f2ead526`。EXP088 的初始 LR 用 seed 2022 筛选，其余种子沿用胜者，KuaiRand MGOE 的 2026 端点沿用既有正式记录。本次每个候选用五个种子选参，两批的选参投入有别。随后发布的 EXP088 复查 `98f8743b` 建议替换 MPT-Rec 两组及 KuaiRand MGOE。复查的五种子 online Test AUC / LogLoss 均值分别为 MPT-Rec MovieLens 0.759235 / 0.511933、KuaiRand 0.647779 / 0.442470，MGOE KuaiRand 0.688125 / 0.461706。本报告配对仍使用冻结历史端点。采用复查数值，MultiFS 在两集仍排第五，两项主参照判断相同。 [历史口径](../published_models_20261215/REPRODUCTION.md#数据路由与选点) · [历史端点来源](final/test_paired_seed.csv) · [EXP088 后续复查](https://github.com/Caelestis1903/My-Research-Project/blob/98f8743b34bb2df7133b575326574971c975d8f9/research_report/published_models_20261215/recheck/README.md)

M3oE 论文表 2 两集均报告 MMoE 的 Overall AUC 高于 PLE。本次预设方向检验要求正均差且至少 4/5 正差才支持该方向，非正均差且至少 4/5 非正差才反对，两集均未达到任一门槛（**WEAK**）。相减方向为 MMoE−PLE，六格顺序均为 d0t0、d0t1、d1t0、d1t1、d2t0、d2t1。MovieLens 的 LogLoss 方向在五个种子上重复（**MEDIUM**），区间仍跨零。KuaiRand 只有 2/5 更低，2026 单次差达到 −0.023382，拉低了五 seed 均差（**WEAK**）。 [预设 MMoE–PLE 判定](../../experiments/published_models_20261217/MTL_DESIGN.md) · [逐种子配对](final/test_paired_seed.csv) · [M3oE 表 2](https://arxiv.org/html/2404.18465#S3.T2)

| 数据集 | 宏 AUC 均差 [95% t 区间] | AUC 正差 | 六格 AUC 均差 | 宏 LogLoss 均差 [95% t 区间] | LogLoss 更低 |
| --- | --- | ---: | --- | --- | ---: |
| MovieLens | −.000366 [−.000886, +.000154] | 2/5 | −.001434 / −.002115 / +.000112 / +.000318 / −.000253 / +.001174 | −.003956 [−.011522, +.003611] | 5/5 |
| KuaiRand | −.000601 [−.006679, +.005477] | 2/5 | −.000346 / −.003222 / −.001750 / +.000879 / −.001755 / +.002589 | −.003915 [−.017588, +.009758] | 2/5 |

MovieLens 的 d2 有最多 Train 行（325,619），主参照的域均 AUC 却最低（d0/d1/d2 为 0.777735 / 0.787789 / 0.760044）。MultiFS 相对主参照的三域 AUC 均差为 −0.005555 / −0.007492 / −0.007855，t0 和 t1 分别为 −0.003809、−0.010126。KuaiRand 中 d1 占 Test 的 98.2%，d0t1 只有 120 个正例（4.59%），d2t1 有 827 个（44.22%），每格仍占 Macro 的 1/6。HyperGate 的域 AUC 为 0.665131 / 0.713693 / 0.667514，MultiFS 的配对域均差为 −0.016893 / −0.001986 / +0.001354，其中 d2 仅 3/5 胜。d1t0 的 +0.002873（5/5）与同域 d1t1 的 −0.006844（0/5）并存，KuaiRand 的 t0 和 t1 均差分别是 −0.005022、−0.006661。 [域任务支持](final/test_seed_metrics.csv) · [主参照配对](final/test_paired_summary.csv)

这些格内分化表明规模单独不足以解释增减，未见普遍的小域改善、大域下降模式。基线 AUC 用于描述当前切分上的相对难度，规模、基率和正负例支持量分别记录。模型跨域或跨任务的共享方式、容量、基率、稀疏支持和选点均是竞争解释，现有证据无法判定因果（**WEAK**）。 [域任务性能](final/test_performance.csv) · [逐种子配对](final/test_paired_seed.csv)

## MultiFS 硬掩码及机制检验

两个获选配置共 20 个 seed×任务成员。每个成员的三域掩码均保留所有槽位，首轮 final 的 Train 字段位置全覆盖，达到预设的否证条件（**STRONG**）。MovieLens 的 C3 共享掩码为 12,307/12,313，三域私有分支各补回 6 个槽位。按人口收据的字段顺序计算，六个普通类别的 OOV offset 为 `[0, 5401, 9064, 9068, 9090, 12291]`。构造共享掩码仅这六位为零、其余位和三个域均为 `float32(1+exp(-.5))`、`ticket=True` 的状态，`state_digest` 为 `4875fbd2c9adcbe358916aa0798839502da7c43fd63b35d7d2cceb7afd2c09c9`，与 C3 的 10/10 成员硬掩码摘要相符。MovieLens 全部候选的三域都完整保留。 [人口与字段](raw/MultiFS/movielens/POPULATION.json) · [掩码统计和原日志行号](final/multifs_masks.csv) · [否证条件](../../experiments/published_models_20261217/MULTIFS_DESIGN.md#11-可证伪条件)

MovieLens C3 比 C2 的选参分数高 0.000027，只在 3/5 种子领先。两候选搜索首轮训练分量和 Validation 完全相同，搜索长度改变了温度进程及后续打乱随机流，现有比较无法分离这些因素。KuaiRand 获选 C1 的共享和三域均保留 2,797/2,797。落选 C2 的 10 个成员合计只屏蔽一次 Train 字段出现，C3 的 9/10 成员存在实际遮挡，按单成员的样本×字段位置统计，比例为 0–13.3682%。C3 的五 seed 选参均值比 C1 低 0.000340。完整模型仍包含三域头、共享与域视图监督、搜索和回绕，较高 AUC 无法归因于特征筛选。 [掩码统计](final/multifs_masks.csv) · [候选选参分数](final/candidate_seed_cost.csv)

MultiFS 原论文的表 2 覆盖三套单任务数据的七个场景。MultiFS–DeepFM 的 AUC 在 AliExpress-1 为 .7437 / .7402，AliExpress-2 为 .7370 / .7504，AliCCP 为 .6278 / .6049 / .6260，在各场景均高于原文的全特征 DeepFM。表 5 的 MultiFS–DeepFM 共享保留率依次为 30.02%、23.90%、61.95%，域私有率介于 1.12% 和 7.01%。这些数值展示了原实验可见的稀疏性，目标数据与协议均不同。在核查的两篇目标数据公开对照中，M3oE 表 2 可参照 MMoE、PLE 和 STAR，AutoIFS 将 MultiFS 列入相关工作，其离线结果表没有 MultiFS 的目标数据端点。 [MultiFS 表 2](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=7) · [MultiFS 表 5](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=8) · [AutoIFS 结果表和参考文献](https://arxiv.org/html/2512.13396v1#S5.T2)

最小机制检验是从同一首轮回绕状态出发，固定批序、更新步数、掩码缩放、三个域头与辅助损失，配对比较共享及域掩码全开对照和实际有遮挡的 KuaiRand C3 硬掩码。预先约定只比较配对 Validation 表现，若全开不劣，则结果不支持筛选收益。本轮尚未做这项检验。

## 公开论文偏差与异常审查

下表对照 M3oE 表 2 的同名行。论文数值除以 100 后以本地五种子均值减去论文数值。Overall 列先给论文 AUC / LogLoss，再给本地 Macro 对应偏差，六格仅公布 AUC。三域全人口总数与 M3oE 表 1 一致，分别为 MovieLens 210,747 / 395,556 / 393,906，KuaiRand 178,087 / 2,236,414 / 93,165。公开 MovieLens 脚本先拟合年龄缩放和类别编码再切分，且单域模式先筛域。本地先以全数据原行序划分，再在 Train 拟合和分域路由。官方 trainer 的逐格和整体读出有各自的聚合口径，论文也未公开各基线完整的配置、切分与选点对应关系。 [M3oE 表 1–2](https://arxiv.org/pdf/2404.18465v3) · [官方 MovieLens 入口](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py#L21) · [官方固定源码](https://github.com/Applied-Machine-Learning-Lab/M3oE/tree/1b30217477836cac8f9bb68329a91e1c805aa4f5) · [精确数值和差值](final/paper_deltas.csv)

| 数据集 | 模型 | 论文 Overall AUC / LogLoss | ΔAUC / ΔLogLoss | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MovieLens | MMoE-MTL | .7590 / .5127 | +.00166 / −.00778 | −.00197 | −.00342 | +.00105 | −.00096 | +.00871 | +.00615 |
| MovieLens | PLE-MTL | .7518 / .5649 | +.00923 / −.05602 | −.00124 | +.00600 | +.00804 | +.00282 | +.01356 | +.02637 |
| MovieLens | STAR | .7608 / .5111 | +.00318 / −.00727 | +.00090 | +.00455 | +.00020 | +.00136 | +.00763 | +.00465 |
| KuaiRand | MMoE-MTL | .6505 / .4407 | +.01538 / +.00927 | +.03052 | +.02545 | +.01007 | +.01308 | −.00602 | +.01880 |
| KuaiRand | PLE-MTL | .6274 / .5405 | +.03909 / −.08661 | +.06557 | +.09577 | +.01912 | +.02740 | +.00024 | +.02622 |
| KuaiRand | STAR | .6472 / .4468 | +.01386 / −.00022 | −.01037 | −.01022 | +.05233 | +.05745 | −.02149 | +.01545 |

PLE 的 KuaiRand d0t1 差值达 +0.09577，本地该格样本 SD 为 0.01814，MovieLens 的整体 LogLoss 也低 0.05602。STAR 的 KuaiRand d1 两任务分别高 0.05233 和 0.05745，d0 两格均低于公开值。MMoE 的 KuaiRand AUC 高 0.01538，LogLoss 同时高 0.00927。对表中已公布的六格取算术平均，所得 AUC 与论文 Overall AUC 的最大绝对差约 0.000067，落在原表舍入尺度内，远小于 PLE 和 STAR 的较大差距。公开入口显示的预处理和路由差异提供了核查线索，缺少匹配配置和切分的证据，根因待核查（**WEAK**）。 [公开表 2](https://arxiv.org/html/2404.18465#S3.T2) · [本地分格统计](final/test_performance.csv)

本地独立审查已核对参数注册和梯度路径、域任务路由、STAR 的 PN、MultiFS 的搜索与回绕、损失与标签、数据指纹和训练预算，以及授权前冻结、冻结状态恢复与双指标同端点。全部 3,060 轮日志的 `domain_rows`、路由和标签行数符合自然人口，逐行两标签均齐。STAR 的 491 轮中，两任务成员的各域批数均为该域样本量除以 2,000 后向上取整，记录的域尾分别为 MovieLens 1,949 / 599 / 1,619，KuaiRand 782 / 1,898 / 1,452，与人口余数一致。审查未确认影响结论的实现错误，本地适配的复现质量由这些检查和正式收据支持。 [训练实现独立审查](../../experiments/published_models_20261217/REVIEW.md) · [八组运行轨迹索引](final/group_cost.csv) · [正式端点核验](TABLES_REREVIEW.md)

## 正式运行、复现质量与成本

正式运行冻结于 `912c88a9f94437d816093df8d75fd6384565014b`，在两张 RTX 3090 上以 FP32 训练，禁用 AMP 和 TF32。八个正式进程均以 0 退出。130 次 fit 的 3,060 轮中，200 轮为 MultiFS search，每轮训练和 Validation 都保有正的 CUDA event 时间和已分配显存。八组共 40 个冻结 Test 端点，五种子的两项指标均出自各自同一选中状态。50 个锁定包版本精确匹配，训练实现与制表器共 60 项单测通过，两次离线制表生成的八张表逐字节一致。归档保存日志、源码与数据指纹、授权和状态摘要，训练权重驻留 RAM。 [运行与复现说明](REPRODUCTION.md) · [环境包验收](raw/resources/requirements_verification.txt) · [正式进程索引](raw/resources/groups.tsv) · [制表复审](TABLES_REREVIEW.md)

北京时间 2026-12-18 00:23–00:25 首轮监督通信中断，KuaiRand 的 MMoE 和 MultiFS 在配置冻结前终止，退出回执缺失，两组 Test 访问均为 0。中断根因待确认。RAM 状态随进程丢失，两组于 00:27 按同一冻结提交、候选次序和五种子从头重跑。首轮的 403 + 224 轮单列归档，正式结果仅计完整矩阵。重跑与首轮两对 `SOURCE.json`、`POPULATION.json` 字节一致，按候选、seed、阶段和轮次对齐的全部 627 轮 Validation 字典一致，已完成的 17 + 8 个 fit 的选中对象和状态哈希也相同。 [复现说明](REPRODUCTION.md#训练入口与运行环境) · [首轮归档](interrupted/attempt_1/)

下表以正式组为单位，调参计入落选候选、训练设置、search、final 和对应 Validation，分阶段细项及更新步见成本 CSV。Test 秒数为预处理、恢复和评价合计，显存为各阶段记录的已分配 / 已预留峰值。MultiFS 的搜索训练与对应 Validation 合计耗时在 MovieLens 上约为 54.1 分钟，在 KuaiRand 上约为 56.8 分钟。STAR 的模型参数较少，两个数据集分别为 54.1 万和 64.3 万，MultiFS 则为 522.3 万和 739.9 万。 [组级成本](final/group_cost.csv) · [候选成本、更新步和参数](final/candidate_seed_cost.csv)

| 数据集 | 模型 | 调参分钟 | Test 秒 | 进程峰值 RSS MiB | 峰值显存 MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| MovieLens | MMoE | 109.6 | 14.65 | 1,454 | 125 / 142 |
| MovieLens | PLE | 90.9 | 6.87 | 1,519 | 197 / 270 |
| MovieLens | STAR | 167.0 | 30.21 | 1,562 | 31 / 40 |
| MovieLens | MultiFS | 199.9 | 8.45 | 1,820 | 691 / 774 |
| KuaiRand | MMoE | 138.5 | 8.04 | 2,543 | 162 / 198 |
| KuaiRand | PLE | 203.8 | 8.98 | 2,554 | 249 / 324 |
| KuaiRand | STAR | 236.1 | 9.77 | 2,145 | 59 / 98 |
| KuaiRand | MultiFS | 210.0 | 6.37 | 2,519 | 915 / 1,046 |

主机 RSS 是从该进程启动至采样时的累计高水位。设备共享，两卡在 01:25 的采样中均记录软件温控降速，耗时仅描述本组运行条件下的观察成本。五 seed 的重复性以原切分为条件，跨切分变异和公开论文差距根因仍待证实。 [RSS 审查](../../experiments/published_models_20261217/REVIEW.md#3-发现的问题) · [温控记录](raw/resources/thermal-retry-0125.txt)
