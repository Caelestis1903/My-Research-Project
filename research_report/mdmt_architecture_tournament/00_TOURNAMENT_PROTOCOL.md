# Scheme 1 执行协议

本轮在 KuaiRand 与 MovieLens 上比较乘性交互主模型、参数匹配的加性交互对照，以及两项同协议基线。每个正式实验均使用 2022、2023、2024、2025、2026 五个种子。Stage 1 完成全部配对后统一判定是否进入 Stage 2。[设计规格](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md) · [登记矩阵](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/tournament/run_matrix.json)

## 数据与训练

| Stage 1 数据集 | 拟合集 | 验证集 | 有效域×任务单元 | 每轮优化步数 |
| --- | ---: | ---: | ---: | ---: |
| KuaiRand | 冻结 Train 中的 1,905,825 行 | 同一 Train 的固定留出集 100,307 行 | 6 | 1,862 |
| MovieLens | 冻结 Train 全部 800,167 行 | 官方 Validation 全部 100,021 行 | 5 | 782 |

KuaiRand 按域和两个标签的联合取值分层，从冻结 Train 中取约 5% 留出。各层先取行数的 1/20 向下取整，再按余数分配名额。层内按固定盐值 20261212 与行 ID 的哈希排序选取。所有模型共用相同划分、自然频率和种子对应的逐轮行序。MovieLens 按赛事约定屏蔽域 0 的任务 1（d0t1），其余五个单元计入损失、指标及配对。d0 中两个任务各自都有正例，两个标签的联合取值 (0,1) 缺失。原始标签保持冻结值。[划分与掩码实现](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/common/data_whitelist.py)

| Stage 1 实验臂 | 配置 | 两个数据集合计轨迹 |
| --- | --- | ---: |
| `S1_DUAL_INTERACTION` | 共享流和条件流均取字段向量逐元素乘积 | 10 |
| `S1_LINEAR_PAIR_REPLACE` | 两条流均改用字段向量之和除以 √2，参数、损失和优化设置与主模型相同 | 10 |
| `BASE_M3_WD` | M3 固定配置，按同协议训练一次 | 10 |
| `BASE_HYPERGATE_WD` | HyperGate 固定配置，按同协议训练一次 | 10 |

所有正式轨迹训练 50 轮，每轮使用全部拟合行。批大小 1,024，保留末批。使用 FP32，关闭 AMP 与 TF32。Adam 固定学习率 0.001，β 为 (0.9, 0.999)，ε 为 1e−8。KuaiRand 与 MovieLens 的权重衰减分别为 1e−5、1e−4。Scheme 1 对有效标签取主 BCE 与辅助 BCE 的均值后相加，按参数组施加衰减，梯度范数上限为 5。基线使用各自登记的目标函数，对可训练参数施加衰减。每次更新后计算衰减率 0.999 的 EMA，仅用于验证。[各臂配置与损失定义](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12/experiments/mdmt_architecture_tournament)

## 验证、配对与晋级

每轮分别验证在线模型和 EMA。对每条轨迹，在 50 轮中按完整精度选取在线 Validation Macro AUC 最大的最早轮次。两个视图均报告该轮以及固定第 10、50 轮。各域、各任务及整个数据集的宏平均对其有效单元等权。Traffic AUC 与 Traffic LogLoss 按验证单元自然行数加权。每个任务另行跨域合并计算 pooled AUC 和 LogLoss，再对两个任务的 pooled AUC 等权平均，对 pooled LogLoss 按有效标签数加权。[指标](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/common/metrics.py) · [选轮规则](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/common/selection.py)

同数据集、划分、种子、预算、掩码与视图下计算“主模型减参照”。AUC 的正差和 LogLoss 的负差分别表示改善。基线按所选在线 Macro AUC 的五种子均值择高，同分按标识符字典序选定，所有种子与单元共用该基线。性能门槛取五个配对差的等权均值。逐种子差、正差个数、样本标准差、自由度 4 的双侧 95% t 区间及五个留一均值作为描述统计。[配对及原始数值](paired_comparison.csv)

各数据集须同时满足主模型相对匹配对照的 ΔMacro AUC ≥ +0.0010、每个有效单元 ΔAUC > −0.0010，以及主模型相对最强同协议基线的 ΔMacro AUC ≥ +0.0005。另须至少一个数据集相对匹配对照的 ΔMacro AUC ≥ +0.0015。路由要求正式记录完整、有限、身份一致、Test 访问计数为零，且方案实验臂无意外模块塌缩标记。LogLoss 单列报告。[路由实现](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/experiments/mdmt_architecture_tournament/common/tournament.py)

Stage 0 以有限步数检查实现和资源。Stage 1 登记 40 条正式轨迹，其中包括 20 条一次性基线。只有 Stage 1 晋级才在两个数据集的官方划分启动 Stage 2，登记主模型、匹配对照与去条件流三臂的五种子记录。身份相符时沿用 MovieLens 的主模型、对照及基线，KuaiRand 官方基线按锁定的存档核验。Stage 2 的已发表参照门槛为两个数据集各自 ΔMacro AUC ≥ +0.0030，所有有效单元的 ΔAUC ≥ −0.0010，同时主模型须在两个数据集上均超过最强同协议基线与匹配对照。[Stage 0 复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12/research_report/mdmt_architecture_tournament/REVIEW_STAGE0_RAM.md) · [Stage 1 筛选结果](stage_1_screening_summary.md) · [最终决定](final_decision.md)
