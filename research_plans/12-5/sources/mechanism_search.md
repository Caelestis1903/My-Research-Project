# 类别行空间梯度变换的补充文献检索

**最接近的先行工作是 SEvo。** Xu 等已经在推荐系统优化器内用图算子耦合 embedding 表的实体行，并在 MovieLens-1M 上验证了电影类型图。由此，推荐 embedding 的跨行图梯度变换已有直接先例。在核对的原始文献中，尚未找到同时满足当前批次的域×任务内有序联合反馈分组、用配对 margin 导数加权类别端点、组内先求和再求外积，以及在 coupled Adam 的一、二阶矩之前变换单张表完整数据梯度的算法。差异集中在这套系数构造和注入位置。 [SEvo，NeurIPS 2024，式 (7)、算法 1–3、附录 C.2](https://papers.neurips.cc/paper_files/paper/2024/file/938ac7bb9a997b60b6be0348c486aaef-Paper-Conference.pdf)

## 逐项比对

- **SEvo 最接近更新位置和作用空间。** 它用训练序列中的物品共现次数估计非负相似度，附录 C.2 也用同类型电影的二值相似度。式 (7) 以归一化邻接的 Neumann 多项式左乘 embedding 行轴，令邻居的更新趋于一致。算法 1 的 AdamW 和附录算法 2 的 coupled Adam 都先计算一、二阶矩，再平滑自适应更新方向。§2.3 分析的无动量梯度下降直接左乘原始梯度，附录 A.4 进一步推导了它与 BPR 矩阵分解的关系。候选在同一行轴上放大当前批次反馈对比张成的方向，并让改写后的数据梯度进入 Adam 的两组矩。式 (7) 的特征增益绝对值至多为 1，候选在 Gram 矩阵的正特征方向上增益大于 1。 [SEvo 原文，§2.1–2.4、附录 A.4、B.1、C.2](https://papers.neurips.cc/paper_files/paper/2024/file/938ac7bb9a997b60b6be0348c486aaef-Paper-Conference.pdf)
- **有符号超图和监督判别覆盖算子形式。** 把类别行设为顶点，令第 $k$ 个实值超边关联列为 $B_{:k}=\sqrt{\rho_k}q_k$，候选的修正矩阵恰为未做顶点度归一化的关联 Gram $BB^\top$。有向超图文献给出 $BB^\top$，实值超图文献把关联扩展到实数。监督图嵌入 MFA 以类别标签连接类内近邻和类间边界样本，优化降维判别目标。对本候选的直接推导也表明，$q_k$ 是组内正负端点加权类别频率之差再归一化，属于均值对比的低秩结构。组内先合成关联列会产生跨配对项，逐对求外积的普通配对图没有这些项。 [Reff 与 Rusnak，§4](https://arxiv.org/pdf/1506.05051) · [Jost 与 Mulas，§2](https://arxiv.org/pdf/2010.10100) · [Yan 等，§3](https://home.cse.ust.hk/~qyang/Docs/2007/yanpami.pdf)
- **梯度预条件和低秩投影已有通用先例。** Shampoo 从历步全梯度积累 $G_tG_t^\top$ 与 $G_t^\top G_t$，用逆四次根分别处理行、列。GaLore 周期性从当前矩阵梯度的 SVD 取左右投影方向，在低维空间维护 Adam 状态，再映射回原空间。候选的系数来自采样对的类别及预测误差，保留全尺寸 Adam 状态，算子只左乘行轴。相近的推荐专用投影 OCP 在前向使用 $H=EP$，其矩阵 $P$ 作用于 embedding 列空间，并以 QR 约束更新。 [Shampoo，算法 1](https://proceedings.mlr.press/v80/gupta18a/gupta18a.pdf) · [GaLore，§4、算法 2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/zhao24s/zhao24s.pdf) · [OCP，§2](https://arxiv.org/html/2603.18697v1)
- **配对曲率和经验 Fisher 的比较。** 对 RankNet 型二元配对损失直接求导，每对的广义 Gauss–Newton 项由 margin 参数 Jacobian 的外积乘以 $h_r(1-h_r)$ 得到，经验 Fisher 使用每对损失梯度的外积。候选以一阶系数 $h_r$ 在类别行上先按组聚合，省略完整参数 Jacobian。 [RankNet，§2](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf) · [Kunstner 等，§2–3](https://proceedings.nips.cc/paper/2019/file/46a558d97954d0692411c861cf78ef79-Paper.pdf)
- **多反馈配对覆盖监督来源。** MF-BPR 用反馈等级改变不同渠道负样本的抽样。BiGEL 用行为图级联生成表示、借助对比损失对齐表示，并合并逐行为 BPR 损失。候选沿用既有配对和损失，通过同一批配对两端的完整联合反馈分型构造类别行梯度变换。 [MF-BPR，RecSys 2016，作者机构摘要](https://research.tudelft.nl/en/publications/bayesian-personalized-ranking-with-multi-channel-user-feedback/) · [BiGEL，§4.3–4.8](https://arxiv.org/html/2601.07294v1)

## 检索式

- `graph-enhanced optimizer recommendation embedding row gradient Laplacian SEvo Adam signed pairwise error`
- `supervised graph embedding marginal Fisher class means signed incidence real hypergraph Laplacian`
- `Shampoo gradient Gram row preconditioner GaLore low-rank projection OCP item-ID embedding`
- `pairwise learning to rank RankNet generalized Gauss Newton logistic margin Hessian empirical Fisher gradients`
- `Bayesian personalized ranking multi-channel user feedback MF-BPR multi-behavior multi-task graph BiGEL`
