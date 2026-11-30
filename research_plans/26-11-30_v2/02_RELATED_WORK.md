# 02｜相关工作与创新边界

本文件区分已核实的相关方法与本项目拟议差异。文献相似性要求精确定位贡献边界，不自动否定研究方向；以下也不宣称已完成穷尽式 novelty search。

| 方法 | 正式身份 | 相关机制 | 与 DTH-PU 的区别/必须面对的问题 |
|---|---|---|---|
| AdaTask | Yang et al., AAAI 2023, *AdaTask: A Task-Aware Adaptive Learning Rate Approach to Multi-Task Learning*，DOI 10.1609/AAAI.v37i9.26275 | 按任务分离累积梯度并形成参数级任务自适应学习率 | 是任务维度最接近参照；DTH-PU 必须证明域×任务层级更新组合提供超出任务级分解的增量 |
| MoCoGrad | Chai et al., ICDE 2024, *Towards Task-Conflicts Momentum-Calibrated Approach for Multi-task Learning*, DOI 10.1109/ICDE60146.2024.00077 | 利用任务动量校准冲突梯度 | DTH-PU 不做冲突投影/校正，而是改变多来源梯度经过预条件器的顺序；需用同目标同预算比较 |
| PUB | Yuan et al., ICDM 2024, *A Parameter Update Balancing Algorithm for Multi-task Ranking Models in Recommendation Systems*, DOI 10.1109/ICDM59182.2024.00117 | 观察 Adam 参数更新与原始梯度不同，直接在参数更新层平衡任务 | 是推荐排序最接近参照。DTH-PU 不能仅凭“在更新层操作”宣称新颖；需证明域任务两因素结构和层级状态组织是实质差异 |
| FairGrad | Ban & Ji, ICML 2024, *Fair Resource Allocation in Multi-Task Learning*, PMLR 235 | 将 MTL 表述为任务效用/资源分配 | 对任务权重与公平性是强替代；DTH-PU 不改变训练目标权重，保留原 Sample objective |
| MARS | Yuan et al., ICML 2025, *MARS: Unleashing the Power of Variance Reduction for Training Large Models*, PMLR 267 | 预条件与递归梯度校正 | EXP083 已测试相邻状态 freshness correction 的 MDMT 适配且未晋级；不再声称差分校正本身是贡献 |
| LoRA-Pre | Wang et al., ICLR 2026, *Taming Momentum: Rethinking Optimizer States Through Low-Rank Approximation* | 将动量状态视为在线线性学习并低秩压缩 | 主要解决优化器状态内存，不是域任务更新分配；可作为状态压缩/成本讨论，不直接作为算法基线 |
| Adam | Kingma & Ba, ICLR 2015 | 聚合梯度的一阶/二阶矩及偏差修正 | DTH-PU 的零结构端点必须严格退化到同一 canonical Adam 更新 |

## Novelty Matrix

| 维度 | 已有工作覆盖 | DTH-PU 必须建立的实质差异 |
|---|---|---|
| 任务级历史/自适应步长 | AdaTask、MoCoGrad | 域与任务双轴的状态来源、跨轴共享和交互更新均需被单独消融 |
| 参数更新层平衡 | PUB | 不只做任务 update balancing；需验证域级、任务级、域任务交互层级的必要性 |
| 梯度冲突处理 | PCGrad/CAGrad/MoCoGrad/FairGrad | 不做梯度投影或目标重加权；改变 Adam 非线性预条件更新 |
| 低秩状态 | LoRA-Pre 等优化器压缩研究 | 本方法主要追求来源信息利用，压缩只作为成本控制的后续选项 |
| MDMT 结构 | 多域推荐骨干中的域/任务专家结构 | 算法真正使用 3×2 来源矩阵，而非简单将六个任务改名为六个域任务 |

## 文献结论

DTH-PU 当前可以作为一个**值得完整验证的算法候选**，不能预先写成“首个”“首次”或 SOTA。若实测显示其最优配置退化为仅 task-level 或 cell-level update aggregation，应保留有效简化版本并按实际机制收窄贡献。若 PUB 已包含等价的任务更新聚合，论文差异必须落在域×任务的层级共享运算及其 MDMT 结果，而不是术语。
