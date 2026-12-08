# EXP087 科学复核

**最终裁决为 PASS。** [实验报告](../direction_a_phase1_20261208/REPORT.md)的筛查结论、证据强度与后续决策符合预注册及原始记录。已核对历史五种子的 d1 均差 +.004282、d2 均差 −.004877 和 d2 配对样本 SD .002367。最后一项纠正了原方案的 .0040。[历史参照清单](../direction_a_phase1_20261208/reference_manifest.json)

## 独立复算

从 D1–D5 各三个种子的完成回执定位原始轨迹，重新核对 Validation CSV 的 SHA-256、逐轮行序哈希与配对历史参照。15 条轨迹各含 50 轮和两种读出，完成 98,000 次更新。按读出分别取未舍入 Macro AUC 最大值，并列取最早轮，再取固定 E50。复算的 90 行端点、60 行同种子配对及 660 行配对汇总与交付表一致。三个筛查种子共用同一份冻结 Validation。训练种子反映训练波动，不能作为独立的数据集重复。[原始轨迹](../direction_a_phase1_20261208/runs) · [历史来源](../direction_a_phase1_20261208/reference_manifest.json) · [端点](../direction_a_phase1_20261208/tables/stage1a/endpoints.csv) · [配对](../direction_a_phase1_20261208/tables/stage1a/paired.csv) · [汇总](../direction_a_phase1_20261208/tables/stage1a/paired_summary.csv)

## 预注册判定

下表的 AUC 差均为实验臂减同种子主参照。d2 三列按 2022、2023、2024 排列。Fast 选点由各轨迹自己的 Macro AUC 决定，E50 列比较双方的第 50 轮。[原始预注册](../../research_plans/26-12-08_direction_a_phase1/DESIGN_SPECIFICATION.md) · [执行规格第 11 节](../direction_a_phase1_20261208/DESIGN_SPECIFICATION.md#11-判定与证伪)

| 臂 | Fast 选点 Δd2，逐种子 | 平均 Δd2 | 平均 Δd1 | E50 平均 Δd2 | 未通过的条件 |
| --- | --- | ---: | ---: | ---: | --- |
| D1 去嵌入 WD | +.002992 / −.000721 / +.006600 | +.002957 | −.006442 | −.002297 | d2 仅 2 胜，d1 代价超过 .0010，E50 绝对 Macro AUC .685747 低于 .690 |
| D2 秩 16 STAR 组合 | −.000052 / +.013322 / +.002114 | +.005128 | −.001179 | +.002642 | d2 仅 2 胜，d1 均差比下限再低 .000179 |
| D3 共享塔组合 | −.002207 / +.008380 / −.006223 | −.000017 | −.005340 | −.001032 | d2 均差低于 +.0025，仅 1 胜，d1 代价超过 .0010 |
| D4 去两项辅助监督 | +.001137 / −.004070 / −.010631 | −.004521 | −.003801 | −.003922 | d2 仅 2 负，预测为 3 负 |
| D5 联合旁路两个门 | −.000696 / +.005185 / +.003409 | +.002633 | +.001407 | +.005553 | d2 均差方向与预测相反，仅 1 负 |

**STRONG（流程判定）**。四个臂的选点 d2 均差绝对值超过 .0015，故全臂近零的模式 4 也未触发。Stage 1B 名单为空，新增种子配对为零，三项后续触发器均为假，Phase 2 门槛未达到。15 份完成回执和两个阶段裁决均记录 Test 访问为零。[Stage 1A 裁决](../direction_a_phase1_20261208/tables/stage1a/ruling.json) · [Stage 1B 裁决](../direction_a_phase1_20261208/tables/stage1b/ruling.json) · [补种配对](../direction_a_phase1_20261208/tables/stage1b/additional_seed_pairs.csv)

## 科学解释

- **MEDIUM，D2 的组合级线索。** 在 M3oE 三项干预中，D2 的选点 d2 均值提升最大，两任务分别为 +.005364、+.004892。去掉 2023 后，另两个种子的平均 d2 提升为 +.001031。固定 E50 时仍是 2 胜 1 负，但此时负向种子为 2024。选点平均 d1、d0、Macro AUC 同时下降。D2 同时改变调制秩、初始有效矩阵及 STAR dropout，单独归因于秩或小域过拟合的证据为 **WEAK**。[同种子配对](../direction_a_phase1_20261208/tables/stage1a/paired.csv) · [D2 定义](../direction_a_phase1_20261208/DESIGN_SPECIFICATION.md#5-算法定义)
- **MEDIUM，HyperGate 的两个干预有不同后果。** D4 的选点 d2 均值符合辅助监督有益的方向。D5 的均值与“两门对 d2 必需”的预测相反。两者在两个 d2 任务上的均差也各自同向。D4、D5 的选点 Macro LogLoss 却分别上升 .003394、.005602，均为 3/3。LogLoss 同时反映概率预测的多个方面，现有指标无法把变化单独归于校准。D5 同时旁路两门，历史 A2 没有保存可逐轮配对的门统计，因此干预臂的门分布不足以识别历史优势的来源。[配对汇总](../direction_a_phase1_20261208/tables/stage1a/paired_summary.csv) · [D4 原始门统计](../direction_a_phase1_20261208/runs/D4_HG_NO_AUX/s2022/attempt3/epoch_050.json) · [历史 A2 Fast/Online 记录](../kuairand_diagnosis_20261205/runs/A2_HG_SHADOW_EMA/s2022/attempt1/epoch_050.json)
- **WEAK，域规模的独立作用。** d1、d2 的训练样本分别为 1,743,898、89,452。Validation 正例数和基础 AUC 也随域及任务变化。历史五种子在 Fast 选点上均表现为 M3oE 在 d1 领先、HyperGate 在 d2 领先。当前干预中 D1、D2 的选点均值符合此消彼长，D4 的两个域均下降，D5 的两个域均上升。d0 在训练集大小上居中，五臂的选点 d0 平均 AUC 却都下降。规模解释与标签分布、模型基线、选点共同变化，无法普遍推出小域更难或固定的大小域权衡。D1–D3 的 900 份逐轮、逐读出嵌入统计中，当前特征上的 d2 独有 ID 数始终为零，低频组与专属组须分别解释。[数据与模型定义](../direction_a_phase1_20261208/DESIGN_SPECIFICATION.md) · [各域和任务的选点](../direction_a_phase1_20261208/tables/stage1a/endpoints.csv) · [原始嵌入统计样例](../direction_a_phase1_20261208/runs/D1_M3_NO_EMB_WD/s2022/attempt2/epoch_050.json)

- **STRONG，D2 在观测轮次上的数值现象。** 直接读取各自 Fast 峰值的 d2 调制 Frobenius 范数，2022、2023、2024 分别为 0、0、5.78×10⁻³⁵。因而选点时的 d2 有效乘法矩阵几乎完全共享。该标量只描述当轮状态。已观察的 E1 非零调制与共享初值、dropout 共同参与了此前的训练，原位固定为零的配对对照能区分残差是否对训练路径有实质贡献。该比较属于后续独立立项。[2022 峰值](../direction_a_phase1_20261208/runs/D2_M3_LOWRANK_STAR/s2022/attempt2/epoch_050.json) · [2023 峰值](../direction_a_phase1_20261208/runs/D2_M3_LOWRANK_STAR/s2023/attempt2/epoch_031.json) · [2024 峰值](../direction_a_phase1_20261208/runs/D2_M3_LOWRANK_STAR/s2024/attempt2/epoch_020.json)
