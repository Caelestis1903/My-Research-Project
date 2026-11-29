# RV-GNSA｜随机视图梯度噪声精确回放报告

2026-11-29 · 分支 `26-11-29` · **回放、S1 和 S2 完成，无充分噪声匹配层级**

在 EXP075 的 M3oE fixed1 AXIS-IID2 训练状态上，逐坐标方差匹配后，独立高斯噪声仍系统性低估单步 logit 与概率变化。参数更新和 Adam 矩的点估计均落入容差。20 个锚点的三种高斯控制均被拒绝。全部 20 个锚点通过对 IID2 与 EVEN 的条件均值检查。 [逐锚点结果](REPLAY_ANCHORS.csv)

## 回放执行与身份

使用 EXP075 正式源码包的 79 个文件（SHA-256 `6b16d5e6bd5fcb96d8824a4161ec102af25e5a23ed86ff21f70d21e05eee5ff1`）。冻结设计 SHA-256 为 `530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d`。实现复审 R1 给出 `PASS WITH FIXES`，阻塞问题均已关闭，放行的回放实现 SHA-256 为 `13fd098d60412852c56587711fd2897f211299f02a92284239bd16b3c5535d90`，复核的 11 项 CPU 测试全部通过。最初 S0 审计记录了当时可直接读取的张量状态缺失。经授权的回放从原初始化、自然 Train 批次和源训练函数重建状态。 [S0 审计](FINAL_REPORT.md) · [源状态清单](S0_SOURCE_STATE_MANIFEST.json) · [冻结设计](REPLAY_DESIGN_SPECIFICATION.md) · [实现复审 R1](REPLAY_IMPLEMENTATION_REVIEW_R1.md)

MovieLens-1M 和 KuaiRand-Pure 各通过 1 次 Train-only CUDA smoke，各完成 seeds 2022–2026 的 5 条 50-epoch 正式轨迹。500/500 个 epoch 指纹逐位匹配（其中 20/20 个 E10/E50 诊断锚点），10 个 online 和 10 个 fixed-EMA 历史选点指纹分别匹配；非逐位回放为 0。共执行 17,250 次正式 Adam 更新和 17,250 次 EMA 更新。KuaiRand seed 2025 首次启动时出现 CUDA OOM，已完成更新为 0；原配置在另一块 GPU 重启后精确完成。启动故障计入运行开销，科学比较采用成功轨迹。 [运行记录](REPLAY_RUNNER_REPORT.md) · [归档清单](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json)

E10/E50 锚点位于该轮自然尾批更新之后。每个 seed 用原始 E1 的第一个完整 Train 批次计算梯度，用第二个完整批次读取六个域×任务单元的单步函数响应。S1 在固定状态和批次上比较 IID2 与 EVEN。S2 使用该状态的真实 Adam 矩、计数与参数组执行隔离的虚拟更新，诊断前后的在线模型、Adam、EMA、数据加载器和 RNG 哈希一致。Validation 与 Test 数组访问均为 0。 [冻结设计](REPLAY_DESIGN_SPECIFICATION.md) · [逐锚点结果](REPLAY_ANCHORS.csv)

从首条正式轨迹启动到最后一份完成回执写出，墙钟用时约 4 小时 16 分钟（北京时间 18:39:12 至 22:55:22）。十条成功轨迹的进程用时合计 54,572.87 秒，CUDA event 合计正式训练 21,262.89 秒、锚点诊断 32,476.45 秒。后者两项为进程内计时累加。正式训练前向/反向为 103,500/51,750 次，锚点审计前向/反向为 42,656/6,628 次。两次 smoke 单独耗时 24.01 和 39.50 进程秒，OOM 尝试另计 11.20 进程秒。归档共 684 个已校验文件，包括 13 份进程日志（2 次 smoke、11 次正式尝试）和 2 份资源与准入 JSONL。337 条定期遥测的最后一条写于北京时间 22:29:09，余下 3 条轨迹的完成状态和用时由各 worker 的终态回执记录。 [运行记录](REPLAY_RUNNER_REPORT.md) · [归档清单](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json)

## 阶段变化与单步控制

每个数据集以 5 个 seed 为配对单位。E10/E50 使用同一 seed 的相同两批 Train 行，表中区间为 E50−E10 的描述性 95% 配对 t 区间。更新比为 IID2 相对 EVEN 的单步参数差 RMS 除以 EVEN 更新 RMS。 [逐锚点结果](REPLAY_ANCHORS.csv)

| 数据集 | 指标 | E10 → E50 均值 | 配对差均值（SD） | 95% 区间 | 同方向 seed |
|---|---|---:|---:|---:|---:|
| MovieLens | Train BCE | 0.473125 → 0.416411 | −0.056714（0.002581） | [−0.059918, −0.053509] | 5/5 降 |
| KuaiRand | Train BCE | 0.519516 → 0.489371 | −0.030145（0.000825） | [−0.031169, −0.029120] | 5/5 降 |
| MovieLens | 梯度残差 RMS | 1.0747e−7 → 4.6950e−7 | +3.6203e−7（3.4040e−8） | [3.1976e−7, 4.0429e−7] | 5/5 升 |
| KuaiRand | 梯度残差 RMS | 5.3922e−8 → 1.8157e−7 | +1.2765e−7（1.6318e−8） | [1.0739e−7, 1.4791e−7] | 5/5 升 |
| MovieLens | 更新比 | 0.1763% → 0.4413% | +0.2650（0.0339）百分点 | [0.2229, 0.3071] 百分点 | 5/5 升 |
| KuaiRand | 更新比 | 0.2209% → 0.3924% | +0.1715（0.0397）百分点 | [0.1222, 0.2208] 百分点 | 5/5 升 |

**STRONG｜固定状态重复性。** 两个数据集的所有配对 seed 都出现 Train BCE 下降、残差及相对更新幅度上升。20 个锚点的梯度残差能量首位均为 embedding 组。该排序只描述采样能量，函数响应归因需要对预测敏感方向的额外检验。 [逐锚点结果](REPLAY_ANCHORS.csv)

**STRONG｜S1 条件均值及 S2 完整指标裁定。** S1 的梯度和损失均值区间与零相容并满足冻结容差；相对梯度向量均值的 99.9% 最大上界为 0.1868%，阈值为 1%。20 个锚点在 K=64/128/256 首次通过的数量为 18/1/1，延长后的最终拟合 K=128/256 为 17/3。S2 分别使用独立拟合、IID2 参考与控制抽样（2,944／2,944／10,112 次），各层最终输入门与参考半样本分辨率检查均通过。逐坐标解析方差相对 IID2 留出的归一化 L1 误差为 0.089–0.147，低于 0.20 容差。经整块重采样校正后，全局、参数组和逐坐标三层各在 20/20 锚点被拒绝。全局与参数组控制在每个锚点都出现已判定的参数更新差异。MC 抽样用于估计单锚点不确定性，跨阶段表采用配对 seed。 [逐锚点结果](REPLAY_ANCHORS.csv) · [冻结设计](REPLAY_DESIGN_SPECIFICATION.md)

**MEDIUM｜逐坐标匹配缩小参数和矩差异。** 逐坐标控制的所有参数更新和 Adam 矩指标点估计在 20/20 锚点落入容差，0/20 有已判定超差。全部校正上界同时落入容差的锚点仅为 MovieLens 2/10、KuaiRand 4/10，其余 14 个锚点在该指标块的充分性仍未判定。 [归档清单](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json)

**STRONG｜函数变化幅度不足。** 逐坐标控制相对 EVEN 的 RMS 与 IID2 同口径 RMS 的点估计比在全部 120 个 logit 和全部 120 个概率的单元×锚点读出中均小于 1。两种比值的描述性中位数分别为 MovieLens 0.4796、0.4984，KuaiRand 0.3386、0.3455。两个数据集的 logit 中位比在 E50 较接近 1，MovieLens 从 0.343 升至 0.656，KuaiRand 从 0.312 升至 0.410。所有 logit 单元（120/120）均有已判定超差，概率为 MovieLens 60/60、KuaiRand 55/60；KuaiRand 其余 5 格次均在 E10，分布于 d0t0（1）和 d0t1（4）。seed 2022 的 d0t1 概率差校正上界落入绝对容差，其余 4 格次未判定。局部排序配对翻转率的全部 120 个校正上界均落入容差。六格是共享状态的相关读出。 [逐锚点结果](REPLAY_ANCHORS.csv) · [归档清单](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json)

## 域、任务与机制解释

历史表现来自 EXP075 Validation 的独立选点。以 selected fixed-EMA 的 AXIS-EVEN−CLEAN 为例，MovieLens Macro AUC / LogLoss 差为 −0.000238 / +0.001265，KuaiRand 为 −0.003541 / −0.000386；KuaiRand IID2−CLEAN Macro AUC 均值为 +0.001270，2/5 正向，95% 区间 [−0.005029, +0.007568]（**WEAK**）。MovieLens 的 EVEN−CLEAN EMA Macro AUC 均值从 E10 的 +0.000230 转为 E50 的 −0.000263。训练阶段和 online／EMA 读出影响旧终点。上述回放六格幅度和排序翻转率衡量一次 Train 虚拟更新的局部响应，历史 Validation AUC 和 LogLoss 衡量已训练模型的排序和预测损失。 [EXP075 历史报告](../task_axis_even_views_20261116/REPORT.md)

**MEDIUM｜历史局部表现；WEAK｜域规模和难度归因。** MovieLens 最小域 d0 有 155,949 行，CLEAN 域 AUC 最高（0.767958），EVEN 后域 AUC 下降最多（−0.000411）。MovieLens 的下降主要集中在 t0，该任务 Macro AUC 在 5/5 seed 下降，LogLoss 在 5/5 seed 上升。KuaiRand 两个较小域 d0、d2 的历史 AUC 差方向相反（−0.014842、+0.004472），最大域 d1 接近零（−0.000251），两个 task 的 Macro AUC 方向一致为负，d2 的 LogLoss 在 5/5 seed 改善。历史结果中的域间权衡出现在 KuaiRand 两个较小域之间。规模、域身份、任务和基线表现共同变化，两数据集缺少统一的小域改善、大域下降模式。EXP083 的 KuaiRand P0−B0 固定 EMA 在较小的 d0 两任务改善、最大域 d1 两任务下降，最小域 d2 两任务方向相反。CLEAN AUC 与 LogLoss 描述特定模型和协议下的基线难度。 [EXP075 域与任务结果](../task_axis_even_views_20261116/REPORT.md#域任务规模与基线表现) · [EXP083 适用范围](../three_directions_20261128/FINAL_REPORT.md#适用范围与可判别的机制)

**WEAK｜高阶结构归因。** 三种独立高斯控制均不足以重现所测单步响应。坐标间相关、非高斯边际和预测敏感方向上的方差估计误差仍是竞争解释。当前拒绝来自函数读出，冻结设计需要给受影响的域×任务单元建立注册参数组映射，20/20 锚点均记为 `TARGET_REQUIRES_REGISTERED_GROUP_MAPPING`。时间依赖 H4 需要经验证的连续训练窗口。下一项区分实验可先注册失败单元的预测敏感参数投影，用独立估计检查各投影的对角方差贡献，再在精确回放状态和新留出批次上对照坐标方差匹配的联合高斯方向控制与逐坐标经验边际独立重采样，检验哪一项能恢复缺失的函数幅度。 [冻结设计](REPLAY_DESIGN_SPECIFICATION.md)

## 裁定

独立研究复审给出 `PASS`，核对了回放身份、20 个锚点的 S1/S2 判定和结论的固定状态 Train 范围。所有锚点的 IID2 相对 EVEN 更新比均达到 0.1% 门槛，且至少一格函数 RMS 高于登记下限。冻结门控同时要求同一最低充分层级在每个合格数据集至少 4/5 配对 seed 的两个锚点成立，才进入 EVEN 历史迁移和 S3。本轮充分层级为 0，EVEN 迁移与 S3 未触发。独立且可操作的 Affinity–Diversity 证据缺失，S4 未触发。S5 按计划省略，Test 保持封存。 [结构化裁定](REPLAY_DECISION.json) · [独立研究复审](REPLAY_RESEARCH_REVIEW.md) · [原始数值与日志归档清单](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json)
