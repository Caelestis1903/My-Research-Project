# 02｜文献与证据

本文件区分：A=原论文的研究发现；B=对本项目的研究启发。用户提供的《MDMT_机制与因素分析论文导读_上下文文件.docx》是本轮文献上下文来源；补充检索仅用于扩展，不将其他任务的结论直接写成 MDMTRec 事实。

| 论文 | 发表类型 | 核心问题/机制 | 原论文主要发现（A） | 对本研究的具体启发（B） |
|---|---|---|---|---|
| *The Importance of Temperature in Multi-Task Optimization*（2022） | NeurIPS Workshop，不是主会 | 优化温度与多任务负迁移 | 部分负迁移与优化噪声水平有关；控制温度的普通 SGD 在部分设置可与专门多任务优化器相当 | 说明噪声尺度是候选因素，但不能把 temperature 简化成全局梯度 RMS |
| *Can Optimization Trajectories Explain Multi-Task Transfer?*（2025） | TMLR | 训练轨迹、梯度冲突与迁移泛化 | 梯度冲突与任务优化受损相关，但不足以预测最终泛化 | 需要把梯度统计与真实 Adam 更新及最终 AUC/LL 对齐 |
| *In Defense of the Unitary Scalarization for Deep Multi-Task Learning*（2022） | NeurIPS 主会 | 专用多任务优化器是否优于损失求和 | 专用优化器未在所测基准稳定胜出；部分效果可理解为正则化/稳定化 | 不默认设计新的 task-aware optimizer；先识别随机噪声实际改变了什么 |
| *Tradeoffs in Data Augmentation: An Empirical Study*（2021） | ICLR 主会 | Affinity、Diversity 与增强收益 | 两因素联合比单因素更能描述增强效果；增强时机和动态视图数量影响结果 | 只作为后续增强因素分析，不将视觉定义直接套到 CTR |
| *Is Contrastive Learning Necessary?*（2024） | WWW | 序列推荐中直接增强与对比学习 | 部分直接增强达到/超过部分对比学习方法，但依任务而变 | 支持分离增强视图本身与额外辅助目标；不是本轮噪声估计方法 |
| *Noisy Feature Mixup*（2022） | ICLR 主会 | 插值+噪声的隐式正则化 | 在其特定 mixup/noise 构造下，理论联系到 Jacobian/Hessian 与鲁棒性 | 仅提供局部平滑解释入口；不能当作普通 Gaussian embedding noise 的直接证明 |
| *The Marginal Value of Adaptive Gradient Methods in Machine Learning*（2017） | NeurIPS 主会 | 历史梯度统计与泛化 | 自适应更新可能训练更好但泛化更差，结论依问题而变 | 区分 Adam 的梯度矩统计、SGD momentum 与参数 EMA |
| *Dissecting Adam: The Sign, Magnitude and Variance of Stochastic Gradients*（2018） | ICML/PMLR | Adam 更新方向与相对方差 | 将 Adam 解释为由梯度符号/一阶估计决定方向、相对方差影响尺度 | 支持同时记录一阶矩、二阶原始矩和实际更新，而非只记录 raw gradient norm |
| *On the Overlooked Structure of Stochastic Gradients*（2023） | NeurIPS 主会 | 随机梯度跨坐标/跨迭代的分布与协方差谱 | 发现参数维度和迭代维度的尾部行为不同；梯度协方差谱具有结构 | 不假定单一高斯噪声或统一重尾；先做统计检验并控制参数维度伪重复 |
| *Dissecting the Effects of SGD Noise in Distinct Regimes of Deep Learning*（2023） | ICML 主会 | 不同训练 regime 下噪声的泛化作用 | 噪声可有利也可有害，依训练 regime 变化 | 噪声效应必须与模型状态、训练阶段和数据集联合分析 |
| *Correlated Noise in Epoch-Based Stochastic Gradient Descent*（2023） | arXiv 预印本 | epoch-based sampling 的跨步噪声相关 | 在其二次损失模型下，epoch sampling 可产生时间反相关 | 时间相关是候选变量，但该结论不能直接迁移到本项目的 batch/view RNG |
| *On Convergence of Adam for Stochastic Optimization under Relaxed Assumptions*（2024） | NeurIPS 主会 | Adam 在一般方差噪声下的收敛 | 在特定假设和超参条件下给出收敛保证 | 理论收敛保证不等于相同有限训练预算下更新轨迹相同 |
| *The Convergence Behavior of Adam under Heavy-Tailed Noise*（2026） | UAI/PMLR | Adam 在重尾噪声下的收敛 | 给出有限 p 阶中心矩下的分析，收敛复杂度依赖 p | 支持检查尾部，但不能预设 IID2 残差重尾；必须区分坐标方向与迭代样本分布 |
| *DP-Adam: Correcting DP Bias in Adam's Second Moment Estimation*（2023） | ICLR Workshop | 注入噪声对 Adam 二阶矩估计的偏差 | 外加独立噪声会改变二阶矩并影响更新尺度 | 提醒对照噪声必须把其贡献与 Adam 的 v_t 分开估计；Workshop 级别需明确标注 |

## 关键文献结论

1. Adam 对随机梯度不是线性映射。即使 `E[epsilon]=0`，`E[g^2]` 也会变化，因而 v_t 和归一化更新可能变化。
2. 梯度噪声的尺度不是充分描述。跨坐标异方差、协方差谱、分布尾部及跨迭代依赖可能不同。
3. 不应先验断言重尾。NeurIPS 2023 对参数维度和迭代维度的统计检验得到不同结论；本项目必须报告清楚采样维度。
4. 研究噪声的价值不在于再提出一个随机优化器，而在于识别“随机视图→梯度残差→Adam moments→更新→性能”的哪一环具有可重复、可干预的作用。

## 来源链接

- Tradeoffs in Data Augmentation: https://openreview.net/forum?id=ByxG6kHKwr
- Is Contrastive Learning Necessary?: https://doi.org/10.1145/3589334.3645552
- Noisy Feature Mixup: https://openreview.net/forum?id=2f2kjXST8g
- The Importance of Temperature in Multi-Task Optimization: https://aclanthology.org/2022.opt-1.10/
- Can Optimization Trajectories Explain Multi-Task Transfer?: https://openreview.net/
- In Defense of the Unitary Scalarization: https://papers.nips.cc/paper_files/paper/2022
- The Marginal Value of Adaptive Gradient Methods: https://papers.nips.cc/paper/2017
- Dissecting Adam: https://proceedings.mlr.press/v80/balles18a.html
- On the Overlooked Structure of Stochastic Gradients: https://papers.neurips.cc/paper_files/paper/2023/hash/d0b2eda0386f477ab14d7e181e16c899-Abstract-Conference.html
- Dissecting the Effects of SGD Noise: https://proceedings.mlr.press/v202/sclocchi23a.html
- Correlated Noise in Epoch-Based SGD: https://arxiv.org/abs/2306.05300
- On Convergence of Adam under Relaxed Assumptions: https://proceedings.neurips.cc/paper_files/paper/2024
- The Convergence Behavior of Adam under Heavy-Tailed Noise: https://proceedings.mlr.press/v337/pang26a.html
- DP-Adam: https://openreview.net/forum?id=9n7s7A5X9vd

文献链接中部分会议主页采用稳定入口而非具体 PDF URL；Codex/后续精读如需引用具体定理或数字，必须回到论文原文核对。