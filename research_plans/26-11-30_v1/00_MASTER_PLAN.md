# 00｜Master Plan：预测敏感随机梯度结构与 Adam 条件优化

**版本：26-11-30_v1**  
**状态：PLAN_READY_FOR_IMPLEMENTATION_REVIEW**  
**研究主线：数据增强 + 梯度优化 + 动量与参数平滑**

---

## 1. 问题锚点

### 1.1 已有证据

本计划继承 main 上的实验索引与详细上下文，并以 26-11-29 分支的 RV-GNSA 回放报告、独立复审和原始设计为最新机制证据。执行前仍须以仓库实际文件和 commit 为准复核。

已经成立的事实：

1. EXP075 的 AXIS-EVEN 相对 CLEAN selected fixed-EMA Macro AUC，在 MovieLens 和 KuaiRand 分别为 -0.000237520、-0.003540710；AXIS-IID2 在 KuaiRand 相对 CLEAN 的均值为 +0.001269552，但只有 2/5 seeds 正向、配对区间跨零。随机视图结构本身尚未形成稳定排序增益。
2. RV-GNSA 的 S1 在 20/20 锚点支持 IID2 与 EVEN 条件梯度均值兼容。
3. E10→E50，两个数据集五个 seed 的梯度残差 RMS 和相对参数更新差异均一致增加。
4. 全局方差、参数组方差和逐坐标方差 Gaussian controls 均未通过联合充分性判定。
5. 逐坐标 Gaussian 的参数更新和 Adam 矩点估计在 20/20 锚点落入点估计容差，但其 logit RMS 在 120/120 单元读出中出现明确差异，probability RMS 在 115/120 单元读出中出现明确差异；pair-flip rate 在 120/120 单元读出中满足匹配容差。
6. 因此，当前已观察到的是：匹配逐坐标方差并匹配部分 Adam 状态统计，仍不足以复现随机输入视图的一步预测函数响应。函数响应幅度差异不等于排序收益。
7. L4 联合方向结构和 L5 非高斯边际没有被有效检验；20 个锚点因预测读出与参数组缺少注册映射而未完成有效判定。H4 时间依赖尚未测试，S3 完整训练没有触发，Test 仍封存。
8. EXP074 的普通梯度残差历史、shuffle、instant 和动量系数没有形成稳定 selected AUC 增量。EXP070/071 的自适应 EMA 设计没有稳定超过固定 EMA。固定参数 EMA 仍是强内部参照。

### 1.2 核心研究问题

在随机输入视图与确定性 EVEN 视图条件梯度均值兼容时，随机视图产生的梯度残差，究竟通过什么预测敏感结构和 Adam 状态依赖响应改变模型函数？这些变化中，哪些可以通过输入端的跨任务视图耦合或优化端的状态条件调节转化为稳定推荐排序收益？是否存在额外的预测敏感时间持续性，值得在 Adam 与参数 EMA 之外保留？

本计划不把“噪声越大越好”“函数变化越大越好”或“更平滑必然更好”作为先验。

### 1.3 研究链条

`随机输入视图`
→ `梯度残差分布`
→ `预测敏感子空间`
→ `Adam 状态条件更新`
→ `预测函数/排序响应`
→ `时间持续性与历史保留`
→ `Validation selected AUC / LogLoss`

四个方向的分工：

- **A：Prediction-sensitive Gradient Residual Geometry**  
  识别梯度残差在预测敏感子空间中的方差、联合方向和边际分布，解释 RV-GNSA 的函数响应缺口。
- **B：Cross-task Coupled Random-view Augmentation**  
  在保持每个任务随机符号边际分布与条件期望梯度不变的前提下，改变跨任务视图的联合采样关系，控制共享参数梯度的交叉协方差。
- **C：Adam-conditioned Prediction-sensitive Update Modulation**  
  利用真实 Adam 预步状态和预测敏感度，重新分配随机梯度残差的坐标预算；与仅匹配全局更新幅度的简单控制比较。
- **D：Prediction-aligned Temporal Residual Filtering**  
  检验预测敏感梯度残差是否存在超出独立符号采样零假设的时间持续性；只有该现象成立，才训练历史过滤算法。

---

## 2. 冻结的研究主张

### 2.1 Primary claim（机制主张）

随机视图诱导的梯度残差，不能仅由全局、参数组或逐坐标方差充分描述；预测敏感子空间中的联合统计结构及其经过真实 Adam 状态后的函数响应，是解释该差异的关键候选对象。

本主张的最小成立证据是：在独立留出的 Train residual draws 和固定 Train readout 上，预测敏感结构控制相较逐坐标 Gaussian 显著缩小函数响应差异，并且结果在配对 seed 与训练阶段上可复现。

### 2.2 Supporting claims

- **B supporting claim：** 在每个任务的边际随机视图分布和条件期望梯度不变时，跨任务联合采样可以改变共享参数梯度协方差；若这种变化沿预测敏感方向产生有效响应，并最终改善 selected AUC，则形成 MDMT 特异的增强机制。
- **C supporting claim：** 对同一类零均值梯度残差，基于真实 Adam 状态和预测敏感度进行坐标预算调节，能够在匹配预期 Adam 更新扰动能量后改变预测响应，并取得优于未调节及简单尺度控制的排序结果。
- **D supporting claim：** 预测敏感残差存在可重复的时间持续性，且其历史过滤相对 Instant、Shuffle、匹配更新幅度控制和固定 EMA 参照具有独立收益。

### 2.3 竞争性替代解释

必须区分并实测：

1. 差异只是梯度/更新总幅度变化，而非方向或分布结构。
2. 差异来自参数坐标的异方差估计误差，而非联合协方差。
3. 差异来自非高斯边际，而非坐标间相关。
4. 函数 RMS 变化不对应 margin 或 pairwise ranking 变化。
5. Adam 状态感知方法只是改变有效学习率、weight decay 或更新尺度。
6. 跨任务耦合的结果只是共享梯度范数变化，未提供独立交叉结构价值。
7. 所谓时间相关来自模型状态、batch 顺序、训练阶段或残差幅度变化，而非可过滤的历史方向信息。
8. 新方法总收益来自固定 EMA，而非新机制在固定 EMA 之上的独立增量。

---

## 3. 四方向的最终算法定义

### 3.1 A：预测敏感梯度残差结构

对域任务单元 (c=(d,t))，构造 Train-only 正负样本对的 logit margin：

[
M_c(x^+,x^-;	heta)=z_c(x^+;	heta)-z_c(x^-;	heta)
]

其参数梯度为：

[
j_{c,n}=
abla_	heta M_c(x_n^+,x_n^-;	heta)
]

将固定面板的 margin Jacobian 行空间压缩为低秩基 (U_cinmathbb R^{P	imes r})，(U_c^	op U_c=I)。不显式构建完整 Jacobian 或 (P	imes P) 协方差。使用 VJP、Gram 矩阵和随机化低秩分解；具体内存实现由 Codex 在源码审计后冻结。

梯度残差：

[
epsilon_k=g_{mathrm{IID2},k}-g_{mathrm{EVEN}}
]

预测敏感投影：

[
a_{c,k}=U_c^	opepsilon_k
]

函数一阶响应：

[
Delta M_{c,k}^{lin}=J_cDelta	heta_k
]

并与 shadow Adam 后的真实前向函数变化核对。研究对象包括：

- 预测敏感子空间的残差能量和方差；
- 子空间内的低秩联合协方差；
- Gaussian 与经验边际的差异；
- 联合残差重采样与独立边际重采样的差异；
- 预测敏感响应与 pairwise margin、pair-flip 的对应关系；
- E10/E50 及独立 Train batch 间的稳定性。

### 3.2 B：跨任务耦合随机视图

当前模型有两个任务。对每个样本 (i)、视图副本 (r)，生成联合 Rademacher 符号：

[
P(s_{i,0,r}=a,s_{i,1,r}=b)
=rac{1+kappa ab}{4},quad a,bin{-1,+1}
]

其中 (kappain[-1,1])，每个任务的边际仍为均匀 Rademacher，两个 replica 的联合符号对独立采样。预注册 (kappain{-1,-0.5,0,0.5,1})。(kappa=0) 是 IID2 对照；极端值用于覆盖可行相关区间的边界，不作为默认最优值。

在任务损失可加且每任务边际保持不变时：

[
E[g_tmid	heta,B]=g_{t,mathrm{EVEN}}
]

但共享参数梯度协方差：

[
operatorname{Cov}(g_{mathrm{shared}})
=sum_toperatorname{Cov}(g_t)
+sum_{t
e j}operatorname{Cov}(g_t,g_j)
]

可能随 (kappa) 改变。必须在源码和 Monte Carlo 中验证实际交叉项，不能仅根据符号相关系数推定参数梯度协方差一定改变。

### 3.3 C：Adam 状态条件预测敏感更新调节

在同一状态、同一 Train batch 上定义：

[
epsilon_t=g_{mathrm{IID2},t}-g_{mathrm{EVEN},t}
]

令 (D_{t,i}=|partial u_{t,i}/partial g_{t,i}|) 表示当前真实 Adam 预步状态下，一步更新坐标对梯度坐标的局部敏感度；必须按源码的 bias correction、epsilon、coupled weight decay、None-gradient 和 step counter 语义计算。

令预测敏感度：

[
S_i=sqrt{rac{1}{6}sum_{c=1}^{6}
rac{1}{N_c}sum_{n=1}^{N_c}J_{c,n,i}^2}
]

形成状态—函数联合敏感度：

[
R_{t,i}=(D_{t,i}+epsilon_D)(S_i+epsilon_S)
]

预注册两种方向相反的预算分配假设：

[
A_{t,i}^{(+)}
=operatorname{clip}left[
left(rac{R_{t,i}}{operatorname{median}(R_t)}ight)^{1/2},
0.5,2
ight]
]

[
A_{t,i}^{(-)}
=operatorname{clip}left[
left(rac{R_{t,i}}{operatorname{median}(R_t)}ight)^{-1/2},
0.5,2
ight]
]

再使用**独立校准 residual draws**估计全局标量 (lambda_t)，使线性化 Adam 响应能量与原始 IID2 对照匹配：

[
lambda_t=
sqrt{
rac{mathbb E|D_todotepsilon|_2^2}
{mathbb E|D_todot A_todotepsilon|_2^2}
}
]

最终：

[
g_{mathrm{eff},t}=g_{mathrm{EVEN},t}
+lambda_t A_todotepsilon_t
]

(lambda_t,A_t) 必须在当前训练随机符号抽样之前由预步状态及独立 Train 校准样本确定，不得依赖当前 (epsilon_t)，以保持条件零均值残差。实际 shadow Adam 更新能量与线性预测的偏差必须报告。C 的方法有效性必须超过 scalar-only、随机打乱敏感度和未调节 IID2 对照。

若源码语义或计算成本使上述方法不可实现，Codex 必须先提交明确的数学等价替代和审查结果，不得自行更换算法。

### 3.4 D：预测敏感残差时间过滤

定义固定锚点子空间中的投影残差：

[
a_t=U^	opepsilon_t
]

连续步骤的滞后统计：

[
C(k)=mathbb E[a_t^	op a_{t-k}]
]

必须与独立符号采样零假设、时间 shuffle、幅度匹配随机方向及不同训练窗口对照。不能把 E10/E30/E50 当作连续时间序列。

只有在实际连续窗口中发现可重复的预测敏感方向持续性，才训练：

[
h_t=gamma h_{t-1}+(1-gamma)Pepsilon_t
]

并将 (h_t) 作为残差历史项。该算法必须与 Instant、Shuffle、同更新能量随机投影、普通残差历史（EXP074）及固定 EMA 进行对照。若独立符号零假设成立且无持续性，D 的训练阶段不触发。

---

## 4. 非目标与边界

- 不研究选择性知识共享、门控架构、域专有模块或新的特征交互。
- 不以域规模代理困难度，也不重新检验“小域不是困难域”。
- 不重复普通 EMA 系数扫描、普通梯度残差动量扫描、普通 Gaussian 强度扫描、PAIR 损失/历史配对记忆实验。
- 不把函数 RMS 增大等同于 AUC 增益。
- 不把 LogLoss 改善代替 AUC 晋级。
- 不把固定 EMA 与 Adam 一阶矩混为同一历史对象。
- 不访问 Test，除非用户另行授权并完成 Validation 冻结。
- 不在 A 的机制诊断完成前，将 B/C/D 组合成一个多模块方法。

---

## 5. 固定实验协议

| 项目 | 冻结值 |
|---|---|
| 数据集 | MovieLens-1M、KuaiRand-Pure |
| 模型 | M3oE fixed1 |
| 划分 | 当前仓库登记的自然 Train/Validation/Test split；禁止重新切分 |
| 训练目标 | Sample BCE |
| seeds | 2022、2023、2024、2025、2026 |
| 正式训练 | 50 epochs |
| batch | 复用当前 canonical batch 40960 与自然尾批 |
| 数值 | FP32，复用当前 canonical backend flags |
| Adam | 复用当前源实现；通常 lr=.01、betas=(.9,.999)、eps=1e-8，coupled WD 按数据集源配置 |
| fixed EMA | 每次有效 Adam 更新后更新；MovieLens rho=.9828205985452511，KuaiRand rho=.995；以当前源配置核验为准 |
| Validation | 六格 Macro AUC 独立选点，严格并列取最早 |
| LogLoss | 对应同一 AUC 选点的同一轮 |
| Test | 保持封存 |

固定 EMA 是所有正式候选方法的共同强内部参照。所有训练臂同时记录 online 与 fixed-EMA，但主终点是 selected fixed-EMA；online 用于机制诊断，不替代主终点。

正式发表基线优先复用当前有效的统一协议记录：MovieLens 最强发表基线 M3oE fixed1，KuaiRand 最强发表基线 HyperGate；AutoIFS 保留比较。只有来源、协议或数据身份无法核实时才重建，不无理由重复训练。

---

## 6. 总体阶段与依赖

1. **P0：仓库、源码、数据和历史状态审计。** 不训练，不访问 Test。
2. **P1：A 预测敏感结构诊断。** 复用 RV-GNSA E10/E50 合法状态，新增 Train-only 预测敏感投影、联合方向/边际统计和多批次读出。
3. **P2：B 固定状态耦合诊断。** 在相同状态与批次上比较完整 (kappa) 水平，先确认边际/期望不变及实际共享梯度交叉项。
4. **P3：C Adam 状态条件诊断。** 计算真实 Adam 更新映射对残差的响应、预测敏感预算权重及简单尺度控制。
5. **P4：D 连续时间诊断。** 在真实 IID2 路径上捕获连续 Train steps 的 residual，检验时间持续性。
6. **P5：B 正式训练矩阵。** 完整五级 (kappa) dose-response；额外运行训练前冻结的 update-RMS matched control。
7. **P6：C 正式训练矩阵。** 对比 aligned、inverse-aligned、shuffled-sensitivity、scalar-only 和原始 IID2。
8. **P7：D 条件训练。** 仅当 P4 的时间持续性门通过才触发；不通过则以完整诊断结论关闭 D。
9. **P8：B×C 组合交互。** 仅当 B、C 各自独立达到候选晋级门后触发 2×2 组合，判断互补、冗余或负交互。
10. **P9：最终方法晋级与报告。** 完成所有已触发阶段的 Validation 分析；Test 仍须等待授权。

B、C 的固定状态诊断在 P1 完成后可并行设计，但正式训练须按各自独立矩阵执行；D 的机制诊断可与 P1 同批历史状态审计，不得将其训练条件提前触发。

---

## 7. 执行治理

- Codex 先读取本目录全部计划，再审计实际代码和当前分支。
- 先生成源码定位、数据身份、参数量、显存与磁盘成本报告。
- 完成设计复核和实现复核后才允许 smoke。
- 每个训练臂必须保存初始化、数据、配置、随机键、优化器、EMA、epoch loader、选点及代码 SHA-256。
- 训练过程中不得覆盖历史实验产物。
- 只提交代码、数值、日志、配置、报告和必要的小型诊断数组；模型/优化器大张量按仓库现行归档规范处理。
- 不创建后台 Agent、无限循环或自动 Astra handoff；本计划执行到所有阶段和报告完成后停止。
- 不访问 Test；Validation 选点和冻结记录完成后报告状态为 `VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION`。

