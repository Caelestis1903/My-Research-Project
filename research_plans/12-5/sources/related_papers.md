# MDMT 推荐相关论文检索笔记

2026-12-05 检索。参考 `write.md` 中的排序目标、稀疏类别特征增强与共享参数优化问题，选取八篇可以从作者原文核对训练操作的论文。各条的适用边界是结合本项目设定作出的判断。项目既有 D0、A21、固定参数 EMA 和 SCALE 证据见[实验索引](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/mdmt_research_context/01_AI_EXPERIMENT_INDEX.md)。

## 多行为排序目标

### PWiseR：Pairwise Ranking Loss for Multi-Task Learning in Recommender Systems

Durmus 等，2024 年预印本。依据每条曝光的点击和转化标签给样本分组，分别比较“转化”与“仅点击”、“转化”与“未点击”的样本预测分数。两类配对各有 margin，以平方惩罚叠加到 BCE。论文在 AliExpress 和 Alibaba-CCP 上以 CTR、CTCVR AUC 评估 MMoE、PLE 等模型，各数据与任务组合的结果有正有负。与项目 PAIR 的关键比对是配对由什么标签定义、使用哪个任务头的分数。论文依赖“有转化必有点击”的曝光漏斗，迁移时需要对应的联合标签和行为语义。 [作者原文 §3.1–3.2、表 4](https://arxiv.org/html/2406.02163v1#S3)

### DAPM：Decision-Aware Preference Modeling for Multi-Behavior Recommendation

Li 等，IJCAI 2025。为用户、物品和行为学习接受阈值，将拒绝阈值设为零。训练用平方 hinge 把观察到的行为分数推过接受阈值，将未交互项的正分数推回零，并以负对数项约束接受阈值。推断时用目标行为分数除以对应的接受阈值。论文在 Beibei、Taobao、Tmall 的多行为图上评估目标行为的 HR 和 NDCG，并报告以 BPR 替代 hinge 的消融。适合作为行为条件化排序边界的先例，其监督来自观察到和未观察到的用户—物品交互，评估对应目标行为 Top-K。 [会议原文 §4.4、表 2、§5.3](https://ijcai.org/proceedings/2025/0341.pdf)

## 类别嵌入几何与增强

### APR：Adversarial Personalized Ranking for Recommendation

He 等，SIGIR 2018。在矩阵分解的用户与物品 ID 嵌入上，以当前 BPR 梯度作一阶近似，形成范数受限、会增大 BPR 损失的扰动。外层联合最小化原参数和扰动参数上的 BPR，生成扰动需要额外的梯度计算。论文从预训练的 MF-BPR 开始，用隐式反馈和采样负例，在 Pinterest、Gowalla、Yelp 上评估 HR 和 NDCG。它给出了排序损失直接决定 ID 嵌入扰动方向的经典先例，原始结果对应单行为矩阵分解。 [作者原文 §3–4](https://hexiangnan.github.io/papers/sigir18-adversarial-ranking.pdf)

### MixFM / SMFM：Boosting Factorization Machines via Saliency-Guided Mixup

Wu 等，IEEE TPAMI 2024。MixFM 对两个样本的稀疏特征向量和标签作同系数凸组合，保留原样本一同训练，使原本未共同出现的类别特征可在 FM 的二阶项中相互作用。SMFM 为每个选中的样本生成多个混合邻居，按输入损失梯度与当前特征的内积选择显著性最高的邻居。原文在 FM 及 NFM、AFM、DCN 上验证，低成本的随机 MixFM 本身有收益，SMFM 在标准 FM 上的 AUC 更高，LogLoss 通常逊于 MixFM。此处增强作用在稀疏输入及软标签上，适用前提是模型能处理多个非零类别分量和软标签，其中“新增直接交互”的解释依赖 FM 类交叉结构。 [作者原文 §4、表 2](https://arxiv.org/pdf/2206.08661)

## 共享嵌入与参数优化

### CowClip: Reducing CTR Prediction Model Training Time from 12 Hours to 10 Minutes on 1 GPU

Zheng 等，AAAI 2023。按特征槽位和 ID 统计当前批内出现次数 $c_i$，将该 ID 向量的梯度范数裁剪到 $c_i\max(r\lVert e_i\rVert_2,\zeta)$，再交给 Adam。大批量配方还保持嵌入学习率并随批量调整嵌入 L2 系数。Criteo 和 Avazu 的实验主要考察单任务 CTR 在增大 batch 后的 AUC、LogLoss 和训练时间。这是 ID 频次和嵌入范数直接进入更新规则的先例，证据对应批内 ID 重复及批量扩展场景，频次统计的单位是 ID。 [作者原文算法 1、§4–5](https://arxiv.org/pdf/2204.06240)

### PUB：A Parameter Update Balancing Algorithm for Multi-task Ranking Models in Recommendation Systems

Yuan 等，ICDM 2024。逐任务取得共享参数梯度，分别代入同一套当前 Adam 矩状态得到候选更新。用候选更新的 Gram 矩阵求正权重并组合实际参数步，再用加权原始梯度推进那一套共享矩状态。论文以间隔复用权重降低求解成本，在 AliExpress 四国的 CTR/CTCVR 任务上评估 MMoE 与 PLE。它直接覆盖“先经 Adam 预条件、再组合任务更新”的机制。项目 EXP061–062 已记录 PUB 在匹配缩放对照上有相对改善，表现低于普通训练和固定 EMA，外部原文结果与本项目结果对应不同协议。 [作者原文算法 1、§V-C、表 III](https://arxiv.org/html/2410.05806v1#S5) · [本项目 EXP061–062](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/mdmt_research_context/01_AI_EXPERIMENT_INDEX.md)

### DuoFormer: Parallel Shared and Task-Specific Modeling for Industrial Multi-Task Recommendation

Li 等，2026-11-26 预印本。其 CDGR 对每个任务和特征拼接共享注意力键、值投影的梯度，归一化后维护 EMA。当前步用上一步的 EMA 比较本任务与其他任务合成方向的余弦，连续减小冲突特征的共享分支梯度，并增大任务低秩分支的梯度。淘宝搜索广告数据上的去 CDGR 消融保持前向结构，论文报告两项消融指标的 AUC 均下降。与 A21 或参数 EMA 的覆盖比对在于历史对象和用途，CDGR 用特征级梯度历史调节双分支反传，原文依赖独立的共享投影与任务低秩路径。 [作者原文 §3.3、§4.4](https://arxiv.org/html/2611.35395v1)

## 简单强替代

### Scalarization for Multi-Task and Multi-Domain Learning at Scale

Royer、Blankevoort 与 Ehteshami Bejnordi，NeurIPS 2023。用固定系数聚合各任务或各域损失，单次反向传播即可更新共享参数。作者还用种群训练搜索固定权重，再以找到的权重在完整训练集重训。在 DomainNet 上，均匀标量化已超过多种被比较的逐任务梯度方法，调权进一步改善平均准确率，部分域准确率同时下降。论文分别研究视觉多任务和多域设定，提供了低训练开销的目标加权参照。它支持检查简单权重能解释多少收益，具体权重及收益需按项目的排序口径判断。本项目 SCALE 的常数缩放与论文的各来源相对重加权在公式上对应不同操作。 [会议原文 §3.1–3.2、表 1–2](https://proceedings.neurips.cc/paper_files/paper/2023/file/368559ed8ede03b21f624feaeb3a5867-Paper-Conference.pdf) · [本项目 EXP081](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/mdmt_research_context/01_AI_EXPERIMENT_INDEX.md)

## 6–24 个月窗口补检

逐条筛查补检窗口的 24 篇摘要，核对其中五篇作者原文。**SynerGen** 在同一上下文内将点击项与曝光未点击项配对，将两者 logit 差的 logistic 损失加权叠加到点击 BCE，并联合训练检索 InfoNCE。它覆盖同上下文曝光配对，原文排序标签是点击，本项目 PAIR 另用域、任务和联合标签定义配对条件。**BiGEL** 在级联行为图上用目标行为嵌入前向修正辅助行为嵌入，等权求和逐行为 BPR，并对齐目标行为与全局图表示，依赖有序行为图和逐行为 Top-K 设定。**DDC** 冻结预训练协同过滤嵌入，只在 BPR 微调中为每位用户拟合两个标量，让正项沿个体偏好轴、负项沿物品频次头尾质心差定义的流行度轴调整。**PRISM** 将物品 ID 的对数频次写入初始嵌入范数，以替代全表权重衰减，结果随模型和损失变化。两者的原始证据来自协同过滤，分别作用于用户表示的微调和物品嵌入的初始尺度。**DPAA** 用相邻轮次的嵌入变化量混合固定预训练与当前模型各自给出的边权（1 减余弦相似度），直接重加权图消息传播；历史量用来决定图边权，和本项目 EMA 的参数均值、A21 的辅助梯度状态对应不同训练操作。其余 19 篇仅筛摘要，较邻近的 PPD 属于预训练嵌入后处理，CRAB 属于生成推荐的语义码本重平衡。本次补检未发现直接覆盖 MDMT 共享嵌入扰动与历史梯度联合更新的原文证据。 [补检摘要与版本记录](arxiv_6_24_months.json) · [SynerGen §3.5](https://arxiv.org/html/2509.21777v1#S3.SS5) · [BiGEL §4.4–4.7](https://arxiv.org/html/2601.07294v1#S4.SS4) · [DDC §4](https://arxiv.org/html/2512.10688v6#S4) · [PRISM §4.2、表 1](https://arxiv.org/html/2505.11318v2#S4.SS2) · [DPAA §4.1–4.2](https://arxiv.org/html/2605.11145v2#S4)
