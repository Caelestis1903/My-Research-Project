# 02 · CCT 数学规范与机制解释

## 1. 研究对象、来源和实现约定

本文件冻结原始 Contrast-Covariance Transport（CCT）的计算语义。主方法保持固定随机输入坐标、域任务内正负配对、四个历史原始矩、有效事件偏差修正、岭回归、当前配对中心化、有符号间隔传输、普通 Adam 和固定参数 EMA。训练目标中的原始传输方向为 **`+ lambda * mean(a * margin)`**。

依据如下：

- **[PDF]** 用户上传的 *Contrast-Covariance Transport for Multi-Domain Multi-Task Ranking*，共 3 页，Method 步骤 1–9、公式 (1)–(6)。本文件第 2–8 节落实原文，第 9–11 节给出其代数推论，第 12–15 节冻结对照和应用边界。
- **[任务]** 用户上传的 `prompt(6).md`，特别是第 3–8 节。用户要求完整训练原始 CCT，并将必要修订登记为独立版本。
- **[上下文]** [实验索引](../../mdmt_research_context/01_AI_EXPERIMENT_INDEX.md)与[实验详述](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md)，尤其是常用协议、EXP063/069/071/073/078/079/080/083。既有工作支持保留固定 EMA、精确监督质量和独立选点比较。
- **[代码]** [当前训练目标](../../experiments/conditional_information_momentum_20261102_v3/objectives.py)和[审计数据管线](../../experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py)。代码和上下文读取锚点为 `main@c438e2153d057f233d04a5ebe236ef861f7a0219`。

文中 **“原始定义”** 来自 PDF；**“代数结论”** 在给定定义下严格成立；**“工程补全”** 规定原文未写定的实现细节；**“机制假设”** 由完整训练和匹配对照判断。超参数数值及选择预算以 [05_HYPERPARAMETER_PROTOCOL.md](05_HYPERPARAMETER_PROTOCOL.md) 为准；本文件的开发起点为 `K=64`、每个有效域任务对 `M=256`。

## 2. 统一符号与自然人口目标

| 符号 | 含义与约束 |
|---|---|
| `t` | 全局训练更新序号；同一自然 batch 对应至多一次 Adam 更新 |
| `d`、`u`、`c=(d,u)` | 域、任务、域任务对；正式主协议为 3 域 × 2 任务 |
| `B_t`、`b_t` | 当前自然 batch 及其行数，保留自然尾批 |
| `theta_t` | 当前步骤更新前的 Online 参数 |
| `theta_ema,t` | 固定参数 EMA；与历史统计 EMA 分开保存 |
| `z_theta(x,c)` | 模型针对该行实际域和任务输出的 sigmoid 前原始 logit |
| `v(x) ∈ R^D_in` | 训练集拟合、冻结、无标签的原始输入编码 |
| `R ∈ R^(K×D_in)` | 固定随机投影矩阵，元素为独立的 `±1/sqrt(K)` |
| `psi_j ∈ R^K` | 正例减负例的固定输入投影差 |
| `m_j`、`p_j`、`q_j` | 当前 logit 间隔、排序概率、配对损失对间隔的导数 |
| `C_t` | 当前同时有正例和负例的域任务对集合 |
| `M_c` | 每个有效域任务对抽取的配对数；主方法固定为 `M` |
| `k_c(t)` | 本步骤开始时，域任务对 `c` 已写入的历史有效事件数 |
| `beta_h ∈ [0,1)` | 四个历史原始矩的 EMA 衰减系数 |
| `r_ema ∈ [0,1)` | 参数 EMA 衰减系数；沿用各数据集现行固定值 |
| `rho_ridge > 0` | 历史岭回归正则化系数 |
| `beta_c ∈ R^K` | 历史关联斜率；它不是 `beta_h`，也不是 Adam 的动量系数 |
| `alpha ≥ 0`、`lambda ≥ 0` | 普通配对损失、原始 CCT 传输项的权重 |
| `sg(·)` | stop-gradient / detach |

为避免同一个字母表示三种历史，代码字段统一使用 `beta_h`、`r_ema`、`rho_ridge` 和 `slope`；公式对应 `beta_h`、`r_ema`、`rho_ridge` 和 `beta_c`。代码中的两个损失系数为 `alpha_pair`、`lambda_cct`，公式简写为 `alpha`、`lambda`。

当前主协议两个任务均有标签。自然 BCE 为全部 `b_t × 2` 个标签项的平均：

\[
L_{\mathrm{BCE},t}
=\frac{1}{b_t T}\sum_{i\in B_t}\sum_{u=0}^{T-1}
\ell_{\mathrm{BCE}}\bigl(z_{\theta_t}(x_i,d_i,u),y_{i,u}\bigr),\qquad T=2.
\tag{2.1}
\]

理论式中的 BCE 可以写成 `softplus(z) - y*z`。**实现主分支保留当前 GA31 CLEAN/G0 的 `F.binary_cross_entropy(probability, y, reduction='none').mean(1).mean()` 计算路径**，使 `alpha=lambda=0` 与现行 CLEAN 的计算图、Adam 和 EMA 可核对一致；原样旧 PAIR/A21 保持其源实现 `reduction='mean'` 的运算顺序。二者数学目标均为全部B×2项自然均值，但不因数学相同就承诺浮点位级身份。原始 logits 另行暴露给 pair/CCT，不能通过裁剪后概率的反 logit 重建。是否统一改用 logits BCE 属于独立工程变更，需先在全部匹配臂验证数值身份。

令 `n_c(t)` 为该域任务对在当前 batch 的有效标签行数，则自然 BCE 的格质量为 `n_c/(b_t T)`。CCT 的辅助项按有效格等权。两种质量在式 (8.1) 中明确共存；不能把“自然采样”写成“辅助项也按自然格质量”。

## 3. 固定输入空间

### 3.1 训练集编码及其复用

**原始定义：** 类别特征用独立指示变量，数值特征采用训练集拟合的统一尺度，排除标签。整个训练过程使用同一输入坐标。

**工程补全：** 直接复用当前 `FeatureSchema`、训练词表、训练 scaler 和字段顺序，不额外训练特征模型。

| 数据集 | CCT 输入编码 |
|---|---|
| MovieLens-1M | `user_id, movie_id, gender, occupation, zip, cate_id, domain_indicator` 分字段 one-hot；`age` 使用训练集 min-max 缩放 |
| KuaiRand-Pure | `KUAIRAND_FEATURE_COLUMNS` 的全部字段按现行 schema 作为类别特征，分字段 one-hot；当前没有 dense 数值列 |

MovieLens 的 `cate_id` 沿用 `genres` 的首项；`age` 变换为

\[
v_{\mathrm{age}}(x)
=\begin{cases}
\frac{\mathrm{age}(x)-\min_{\mathrm{Train}}\mathrm{age}}
{\max_{\mathrm{Train}}\mathrm{age}-\min_{\mathrm{Train}}\mathrm{age}},&\text{训练范围非零},\\
0,&\text{训练范围为零}.
\end{cases}
\tag{3.1}
\]

KuaiRand 的 `server_width`、`server_height`、`counts` 等字段在现行协议中也被类别化；本次沿用该语义。字段名像数字不构成重新标准化的依据。普通类别词表由全局 Train 唯一值排序拟合，OOV 使用索引 0；缺失值沿用 `_safe_value` 的 `"<NA>"` 映射。`domain_indicator` 使用固定的三个域编码。Validation 和以后获准的 Test 复用同一词表及 scaler。

按 `FeatureSchema.columns` 的原字段顺序依次拼接；类别字段 `f` 有 `V_f` 个编码（含现行 OOV），数值字段占一个标量坐标：

\[
v(x)=\operatorname{concat}_{f\ \mathrm{in\ schema\ order}}v_f(x),\quad
v_f(x)=\begin{cases}e_{\mathrm{id}_f(x)},&f\text{ 为类别字段},\\
v_{\mathrm{num},f}(x),&f\text{ 为数值字段},\end{cases}
\quad D_{\mathrm{in}}=\sum_{f\in\mathrm{sparse}}V_f+L.
\tag{3.2}
\]

每个字段占用互不重叠的坐标区间。相同整数编码出现在不同字段时对应不同坐标。CCT 输入排除任务标签、标签派生结果、原始行号、历史预测和可训练 embedding。训练行号仅用于复现配对及 replay 索引，不进入 `v(x)`。

`domain_indicator` 保留在 schema 中，但同域正负配对满足

\[
e_{d(x^+)}-e_{d(x^-)}=0.
\]

因此显式域常量在差分中抵消。这一事实只涉及该常量坐标；年龄、用户、物品和其他原始特征的分布仍可能携带域信息。域任务条件化历史的作用也包括不同格内分布、标签语义和关联斜率的差异。

### 3.2 固定 Rademacher 投影与稀疏计算

\[
R_{kj}=\frac{\varepsilon_{kj}}{\sqrt K},\qquad
\Pr(\varepsilon_{kj}=+1)=\Pr(\varepsilon_{kj}=-1)=\tfrac12.
\tag{3.3}
\]

矩阵在训练开始前由独立 projection RNG 生成，生成后冻结。各格共用同一个 `R`。同数据集、同训练 seed、同 `K` 的匹配实验共用投影种子、字段顺序、词表及投影实现。projection RNG 不消耗模型初始化、DataLoader、Gaussian 或配对 RNG。Checkpoint 保存投影种子、生成算法及版本、schema hash 和投影校验摘要。恢复时重新生成的列必须与保存摘要一致。具体生成器冻结为 03 中的 `sha256-sign-v1`；各 `K` 使用同一底层符号前缀，再各自除以 `sqrt(K)`，不另增第二种投影实现。

定义

\[
s(x)=Rv(x),\qquad
\psi_j=s(x_j^+)-s(x_j^-)=R\bigl(v(x_j^+)-v(x_j^-)\bigr).
\tag{3.4}
\]

实现通过按字段查投影列并求和计算 `s(x)`：

\[
s(x)=\sum_{f\in\mathrm{sparse}}R_{:,o_f+\mathrm{id}_f(x)}
+\sum_{\ell\in\mathrm{dense}}v_{\mathrm{num},\ell}(x)R_{:,o_\ell}.
\tag{3.5}
\]

其中 `o_f` 为冻结字段偏移。可以存储 `K×D_in` 的投影列，也可以用可复现的按列生成和缓存；两种实现必须生成相同的矩阵。无需构造 `batch×D_in` 的稠密 one-hot。投影和 `psi` 均无梯度。主方法不增加逐行 L2 归一化、按格 whitening、可训练投影或随训练变化的词表。

### 3.3 投影保留什么

对于固定原始差分 `delta`，对随机投影取期望，有

\[
\mathbb E_R\|R\delta\|^2=\|\delta\|^2,
\quad
\mathbb E_R\langle R\delta,R\delta'\rangle=\langle\delta,\delta'\rangle.
\tag{3.6}
\]

对于已冻结的 `R`，令原始历史协方差为 `C_raw`、交叉协方差为 `b_raw`，则精确地有

\[
C=R C_{\mathrm{raw}}R^\top,\quad b=R b_{\mathrm{raw}},\quad
\beta_c=(R C_{\mathrm{raw}}R^\top+\rho_{\mathrm{ridge}}I)^{-1}R b_{\mathrm{raw}}.
\tag{3.7}
\]

最终原始空间方向是 `R^T beta_c`，落在 `R` 的行空间。`K` 增大提升可表达的关联维度，同时增加每格 `O(K^2)` 状态和有限支持下的拟合难度。`K=64` 是可实施起点；训练侧投影保真度、严格使用未来 Train batch 的关联预测和资源开销共同指导 `K` 候选选择。式 (3.6) 是投影分布的期望性质，不表示每个固定低维投影都保留全部任务信号。

## 4. 域任务内部配对

对当前 batch、每个格 `c=(d,u)` 定义

\[
P_{c,t}=\{i\in B_t:d_i=d,y_{i,u}=1\},\quad
N_{c,t}=\{i\in B_t:d_i=d,y_{i,u}=0\}.
\]

有效集合为

\[
\mathcal C_t=\{c:|P_{c,t}|>0,\ |N_{c,t}|>0\}.
\tag{4.1}
\]

对每个有效格独立抽取 `M_c=M` 个正负对。每个抽样位置 `j` 满足

\[
I_j^+\overset{\mathrm{iid}}\sim\mathrm{Unif}(P_{c,t}),\quad
I_j^-\overset{\mathrm{iid}}\sim\mathrm{Unif}(N_{c,t}),\quad
I_j^+\perp I_j^-.
\tag{4.2}
\]

两侧均有放回，不按当前难度采样，不按另一个任务的标签分层，不要求抽到互异行，也不把 `M` 截断为较小类别的样本数。重复样本对的损失和梯度按抽中次数累计。

配对身份由训练 seed、数据集、epoch、全局 batch 序号、域、任务和独立 pair RNG 确定。匹配方法共享实际正负行号及其顺序，或使用经过 hash 验证的同一确定性生成规则；arm 名称不进入共享 pair RNG 的命名空间。shuffle、replay 和诊断使用额外独立命名空间。

当前每对定义为

\[
m_{c,t,j}=z_{\theta_t}(x_j^+,c)-z_{\theta_t}(x_j^-,c),
\quad p_{c,t,j}=\sigma(m_{c,t,j}),
\]

\[
\ell_{\mathrm{pair}}(m)=\log(1+e^{-m})=\mathrm{softplus}(-m),
\quad q_{c,t,j}=\frac{\partial\ell_{\mathrm{pair}}}{\partial m_{c,t,j}}=p_{c,t,j}-1.
\tag{4.3}
\]

`p` 是当前模型在所抽正负对上的排序置信度，不是 pointwise click/like 概率。正例始终在前，所以 `m>0` 表示当前排序正确；`q∈(-1,0)`，其数值越负表示该 pair 的普通 logistic 梯度越强。

当前仓库的旧 PAIR 包含联合标签条件抽取及重要性权重；EXP083 的 PAIR 还包含全 Train 条件采样。它们与式 (4.1)–(4.2) 的逐格、当批、独立均匀配对不同。主归因必须使用专门的 `PAIR_CCT`：同自然 batch、同 `M`、同抽样身份、同 `alpha`、同格聚合，设置 `lambda=0`。旧 PAIR/A21 保留为既有方法参照。

## 5. 历史四矩、事件时钟和偏差修正

### 5.1 每个有效事件的观测

在 Online 参数更新前，对当前有效格计算并 detach：

\[
\bar\psi_e=\frac1{M_c}\sum_j\psi_j,\qquad
\bar q_e=\frac1{M_c}\sum_j q_j,
\]

\[
\overline{\psi\psi^\top}_e=\frac1{M_c}\sum_j\psi_j\psi_j^\top,\qquad
\overline{\psi q}_e=\frac1{M_c}\sum_j\psi_j q_j.
\tag{5.1}
\]

`e` 是该格的有效事件编号，不是 epoch、全局更新编号或单个样本对编号。使用原始二阶矩和交叉矩，分母均为 `M_c`。本方法不使用 `M_c-1` 的无偏样本协方差校正。

### 5.2 原始 EMA 状态

每格保存

\[
H_{\psi,c}\in\mathbb R^K,\ H_{q,c}\in\mathbb R,
\ H_{\psi\psi,c}\in\mathbb R^{K\times K},\ H_{\psi q,c}\in\mathbb R^K,
\ k_c\in\mathbb N.
\]

初始化全部为零。对四种事件矩 `S_e` 分别执行

\[
H_{S,c}^{(k+1)}
=\beta_h H_{S,c}^{(k)}+(1-\beta_h)\bar S_{c,k+1},
\quad k_c\leftarrow k_c+1.
\tag{5.2}
\]

写入发生在本步骤 Adam 和参数 EMA 完成之后，写入值仍是式 (5.1) 的更新前观测。无有效 pair 的格保持所有 `H` 和 `k_c` 不变；不因为其他格发生更新而衰减该格历史。

当读取时 `k=k_c(t)>0`，定义

\[
d_k=1-\beta_h^k,\qquad
\widehat H_{S,c}=H_{S,c}/d_k.
\tag{5.3}
\]

保存的是未修正的 `H`；只在读取时除以 `d_k`。不能把已经修正的值写回 EMA 再次递推。`k=0` 直接采用空历史分支，避免计算 `0/0`。`beta_h=0` 且 `k>0` 时分母为 1，历史只保留最近一个有效事件。

### 5.3 历史分布的确切含义

读到 `k` 个事件时，事件 `e∈{1,…,k}` 的归一化权重为

\[
w_{k,e}=\frac{(1-\beta_h)\beta_h^{k-e}}{1-\beta_h^k},\qquad
\sum_{e=1}^k w_{k,e}=1.
\tag{5.4}
\]

因此 `E_h[f] = sum_e w_(k,e) * mean_(j in event e) f_(e,j)`。每个有效事件在写入时具有相同质量，此后按本格事件时钟衰减；事件内每个抽样位置质量为 `1/M_c`。自然行数、正例比例和可能配对总数 `|P|·|N|` 均不额外进入历史权重。

事件权重的有效样本量为

\[
\mathrm{ESS}_{\mathrm{event}}
=\frac{1}{\sum_e w_{k,e}^2}
=\frac{1+\beta_h}{1-\beta_h}\frac{1-\beta_h^k}{1+\beta_h^k},
\quad 0<\beta_h<1.
\tag{5.5}
\]

稳定阶段的事件 ESS 约为 `(1+beta_h)/(1-beta_h)`，事件半衰期为 `log(0.5)/log(beta_h)`。这些是衰减权重描述量；反复抽到同一训练行并不增加独立数据支持。诊断同时记录有效事件数、独立行和 pair 支持、实际全局更新年龄。两个格采用相同 `beta_h`，其全局时间跨度仍可因有效率不同而不同。

## 6. 历史关联斜率

从更新前的旧历史读取

\[
\mu_{\psi,c}=\widehat H_{\psi,c},\quad
\mu_{q,c}=\widehat H_{q,c},\quad
S_{\psi\psi,c}=\widehat H_{\psi\psi,c},\quad
S_{\psi q,c}=\widehat H_{\psi q,c}.
\]

构造

\[
C_c=S_{\psi\psi,c}-\mu_{\psi,c}\mu_{\psi,c}^{\top},\qquad
b_{q,c}=S_{\psi q,c}-\mu_{\psi,c}\mu_{q,c}.
\tag{6.1}
\]

历史岭回归为

\[
\beta_c=\arg\min_b\left\{
\mathbb E_h\left[(q-\mu_{q,c}-(\psi-\mu_{\psi,c})^\top b)^2\right]
+\rho_{\mathrm{ridge}}\|b\|^2\right\},
\]

\[
(C_c+\rho_{\mathrm{ridge}}I)\beta_c=b_{q,c}.
\tag{6.2}
\]

精确算术下 `C_c` 半正定，正岭系数给出唯一解。使用对称线性求解或 Cholesky，不显式构造逆矩阵。主实现采用 FP64 历史矩与求解，构造协方差后做 `(C+C^T)/2` 消除浮点不对称；训练模型仍为现行 FP32。`rho_ridge` 是冻结坐标上的正系数，不能通过未登记的按步斜率归一化或系数裁剪替换其作用。

若实现需要额外数值 jitter，必须记录实际求解矩阵和有效岭值，并依工程规范区分舍入修正与算法参数改变。非有限值、显著负特征值或超出数值容忍度的失败进入技术故障处理；不能将失败格静默设为零斜率并继续形成“原始 CCT”结果。空历史则按原文设置 `beta_c=0`。

### 6.1 q 与 p 的斜率严格等价

因为 `q=p−1`，有

\[
\mu_q=\mu_p-1,
\quad
\mathbb E_h[\psi q]=\mathbb E_h[\psi p]-\mu_\psi,
\]

\[
b_q=\mathbb E_h[\psi q]-\mu_\psi\mu_q
=\mathbb E_h[\psi p]-\mu_\psi\mu_p=b_p.
\tag{6.3}
\]

采用同一历史样本、权重、投影和 `rho_ridge` 时，`beta_q=beta_p`。原始未修正状态满足

\[
H_p^{(k)}=H_q^{(k)}+(1-\beta_h^k),\qquad
H_{\psi p}^{(k)}=H_{\psi q}^{(k)}+H_{\psi}^{(k)}.
\tag{6.4}
\]

因此不能直接对零初始化的 raw `H_q` 加 1 来得到 raw `H_p`；加 1 的关系成立在偏差修正后的均值上。概率协方差实现是等价性测试，不作为独立科研新方法。

### 6.2 历史关联包含事件内与事件间两部分

\[
C_c=\sum_e w_e\operatorname{Cov}_e(\psi,\psi)
+\operatorname{Cov}_{e\sim w}(\bar\psi_e,\bar\psi_e),
\]

\[
b_{q,c}=\sum_e w_e\operatorname{Cov}_e(\psi,q)
+\operatorname{Cov}_{e\sim w}(\bar\psi_e,\bar q_e).
\tag{6.5}
\]

这是对四个原始矩进行 EMA 的精确结果。它保留事件内关联和随时间变化的事件均值关联。用“每批先中心化，再 EMA 协方差”会删除第二项，构成新的算法版本。历史置信度还来自不同训练状态的 Online 模型；CCT 压缩的是这些实际训练观测的关联。

## 7. 当前中心化系数

对当前格的配对特征求当前均值

\[
\bar\psi_{c,t}=\frac1{M_c}\sum_j\psi_{c,t,j}.
\]

使用旧历史斜率定义

\[
a_{c,t,j}=(\psi_{c,t,j}-\bar\psi_{c,t})^\top\beta_c,
\qquad \tilde a_{c,t,j}=\operatorname{sg}(a_{c,t,j}).
\tag{7.1}
\]

训练使用当前均值 `bar(psi_current)`，不是历史均值 `mu_psi`。历史均值用于拟合和绝对软目标重建；当前均值用于原始 CCT 的格内零和传输。

从历史拟合重建未裁剪概率预测

\[
\widehat p_j^h=\mu_{p,c}+(\psi_j-\mu_{\psi,c})^\top\beta_c,
\quad\mu_{p,c}=\mu_{q,c}+1,
\]

则

\[
a_j=\widehat p_j^h-\frac1{M_c}\sum_l\widehat p_l^h.
\tag{7.2}
\]

因此 `a_j` 是历史线性模型对**当前这组 pair**预测的相对置信度偏差。`a>0` 表示高于当前组的预测均值，不等价于 `p>0.5`、预测绝对概率大于 1、或该 pair 在历史上每次都排序正确。原始 CCT 不对 `a`、`beta_c` 或式 (7.2) 的中间预测裁剪；裁剪只属于原文的 soft KD 控制。

## 8. 联合目标、参数 EMA 和历史提交顺序

令 `G_t=|C_t|`。当 `G_t>0`，

\[
L_{\mathrm{PAIR},t}=\frac1{G_t}\sum_{c\in\mathcal C_t}
\frac1{M_c}\sum_j\operatorname{softplus}(-m_{c,t,j}),
\]

\[
L_{\mathrm{CCT},t}=\frac1{G_t}\sum_{c\in\mathcal C_t}
\frac1{M_c}\sum_j\operatorname{sg}(a_{c,t,j})m_{c,t,j},
\]

\[
\boxed{L_t=L_{\mathrm{BCE},t}+\alpha L_{\mathrm{PAIR},t}
+\lambda L_{\mathrm{CCT},t}.}
\tag{8.1}
\]

`G_t=0` 时两个辅助项定义为零。`alpha=0,lambda>0` 是用户要求的无普通配对损失 CCT；pair 仍然必须采样，以计算 `m,p,q,psi` 和历史。`lambda=0` 得到 `PAIR_CCT`；`alpha=lambda=0` 得到自然 CLEAN。

一次训练步骤按以下顺序执行：

1. **Read old：** 确定当前有效格和配对身份，读取 `H^(k_c(t))`，偏差修正并求旧历史斜率。
2. **Pre-update snapshot：** 在 `theta_t` 的当前 clean forward 上得到自然 BCE、`m,p,q,psi,a`；将式 (5.1) 的四个事件矩 detach 并保留为待提交快照。
3. **Backward / Adam：** 对式 (8.1) 做一次 backward，沿用原 Adam、其一二阶状态、学习率、epsilon 和 coupled weight decay，得到 `theta_(t+1)`。
4. **Parameter EMA：** 从初始化 `theta_ema,0=theta_0` 起，每次成功 Adam 更新后执行

   \[
   \theta_{\mathrm{ema},t+1}
   =r_{\mathrm{ema}}\theta_{\mathrm{ema},t}+(1-r_{\mathrm{ema}})\theta_{t+1}.
   \tag{8.2}
   \]

5. **Write history：** 用步骤 2 的更新前快照递推四个 raw `H`，只推进本批有效格的 `k_c`。

概括为 **read-old → pre-update snapshot → Adam → parameter EMA → write-history**。不能先写当前统计再求当前系数，也不能用 Adam 更新后的预测重算 `q` 后冒充本批更新前历史。若原子训练更新未成功提交，历史和事件计数保持在提交前；错误与恢复按工程规范处理。

`R`、`v`、`psi`、历史 raw 状态、修正均值、`C`、`b`、`beta_c`、`a` 和待提交统计均不接收模型梯度。CCT 训练梯度只通过当前 `m` 流入现有模型图；保留模型既有 routing detach 语义。

## 9. 有符号传输的确定数学性质

### 9.1 零和系数与非零梯度

由当前中心化有

\[
\sum_j a_j=\left(\sum_j\psi_j-M_c\bar\psi\right)^\top\beta_c=0.
\tag{9.1}
\]

因此 CCT 对格内所有 margin 加同一常数保持损失不变。但令 `J_j=∇_theta^train m_j` 为原模型训练计算图的反向导数，参数梯度为

\[
g_{\mathrm{CCT},c}=\frac1{M_c}\sum_j a_jJ_j
=\frac1{M_c}\sum_j a_j(J_j-\bar J).
\tag{9.2}
\]

不同 pair 的 Jacobian 不同时，梯度一般非零。一个可验收的例子是 `a=(1,−1)`、`m_1=theta`、`m_2=2theta`：`L_CCT=−theta/2`，梯度为 `−1/2`，尽管系数和为零。

若全部 `J_j` 相同，CCT 梯度严格为零；若全部 `psi_j` 相同、`beta_c=0` 或 `M_c=1`，同样为零。零和系数也不保证经过共享参数与 Adam 后当前平均 margin 不变；它只约束式 (9.1) 和式 (9.2) 的线性结构。

### 9.2 系数符号与间隔方向

将 margin 看作独立变量时，单对 CCT 项的导数为

\[
\frac{\partial[\lambda\operatorname{sg}(a_j)m_j]}{\partial m_j}
=\lambda a_j.
\tag{9.3}
\]

因此在下降方向上：

- `a_j>0`：CCT 自身倾向缩小该 pair 的正负间隔。
- `a_j<0`：CCT 自身倾向扩大该 pair 的间隔。
- `a_j=0`：该 pair 的直接 CCT 贡献为零。

这个方向来自原始正号 `+lambda*a*m`。把它解释为“高历史置信度的排序知识直接保持”不符合该梯度符号。

完整参数更新还包含 pair 之间的交叉 Jacobian、BCE 和 Adam 状态。令 `J_j^fwd` 为参数扰动后重新前向的真实方向导数；以只有 CCT 的一阶 SGD 示意，

\[
\Delta m_j\approx-\frac{\eta\lambda}{G_tM_c}
\sum_l a_l\langle J_j^{\mathrm{fwd}},J_l^{\mathrm{train}}\rangle
\tag{9.4}
\]

（跨格参数共享还会增加其他格的项）。在普通完整可微图中二者相同，单对自身项为 `−eta*lambda*a_j*||J_j||²/(G_t M_c)`，交叉项仍可改变实际 margin 变化。当前 fixed1 的 gate 输入保留 `embedding.detach()`；重新前向时 gate 的数值输入仍会随参数改变，因此 `J_fwd` 与 `J_train` 可以不同。此性质用于解释训练图局部方向与重前向margin响应的差异；本方案不执行同状态Adam shadow-forward。除M02在 [06](06_MECHANISM_ANALYSIS.md) 规定的最多五个锚点外，不测量完整轨迹梯度剂量。`J_train·Delta theta` 与真实 margin 变化的差可包含 stop-gradient 路径响应，不能全部归为二阶非线性余项。

### 9.3 普通 pair 与 CCT 的辅助反转阈值

对同一 pair 的两个辅助项，忽略共同正归一化因子，有

\[
d_j^{\mathrm{aux}}=\alpha(p_j-1)+\lambda a_j
=-\alpha(1-p_j)+\lambda a_j.
\tag{9.5}
\]

普通 pair 的导数为负。加入 CCT 后发生辅助导数反转的充要条件是

\[
\boxed{\lambda a_j>\alpha(1-p_j).}
\tag{9.6}
\]

当 `alpha>0` 时，这要求 `a_j>0`；等号处辅助导数为零。高当前置信度使 `1-p_j` 变小，因此较小的正系数也能达到反转。`alpha=0` 时，辅助项完全按 `a` 的正负分配缩小和扩大方向。

反转率定义为 `mean_j 1[d_aux>0]`，另记录严格正系数比例、阈值裕量 `lambda*a-alpha*(1-p)`，并按当前置信度区间分解。它不包含 BCE，也不等价于“最终参数更新造成排序翻转”。反转可对应有益的过度置信抑制，也可导致正确关系丢失，价值由选点 AUC/LogLoss 与关系保持诊断共同判断。

### 9.4 当前协方差内积

定义当前总体型样本协方差

\[
\operatorname{Cov}_{\mathrm{cur}}(\psi,m)
=\frac1{M_c}\sum_j(\psi_j-\bar\psi)(m_j-\bar m).
\]

则

\[
\boxed{L_{\mathrm{CCT},c}=\beta_c^\top
\operatorname{Cov}_{\mathrm{cur}}(\psi,m).}
\tag{9.7}
\]

CCT 因而对“沿旧历史置信度关联方向的当前特征—间隔协方差”施加有符号线性调节。它的数值可以为负，不是非负的方差惩罚。

在便于理解的线性特例 `m_j=w^T psi_j+b` 中，

\[
L_{\mathrm{CCT},c}=\beta_c^\top C_{\mathrm{cur}}w,\qquad
\nabla_w L_{\mathrm{CCT},c}=C_{\mathrm{cur}}\beta_c.
\tag{9.8}
\]

固定历史方向通过当前特征协方差决定作用强度。主骨干不要求 margin 在 `psi` 中线性，真实训练使用式 (9.2)。

### 9.5 通过当前 Jacobian 利用历史

将当前 pair 的训练图 Jacobian 堆叠为 `J_c∈R^(M_c×P)`、当前中心化特征为 `Psi_c∈R^(M_c×K)`，则

\[
g_{\mathrm{CCT},c}=\frac1{M_c}J_c^\top\Psi_c\beta_c.
\tag{9.9}
\]

历史保存的是固定输入坐标与旧置信度的交叉关联；当前 Jacobian 把关联变为本步骤参数梯度。A21 保存并作用于历史参数梯度，CCT 每一步重新通过当前模型图实现响应；两者的历史载体和作用方式不同。这个结构足以支持二者的独立比较，也不要求先证明 CCT 一定改善“新鲜度”。

对任一真实参数组 `G`，只需取 `J_(c,G)` 的对应列即可定义该组的 CCT 原始梯度。共享层、embedding、域专有和任务专有参数组应按实际参数支持划分。参数组名称和张量共享方式需由现有代码验证；主方法不添加选择性共享模块或限制梯度作用域。

## 10. 有符号项的有界性与训练处理

**确定结论：固定非零 `a` 时，单独的 CCT 项对自由 margin 没有下界。** 令 `m=−s a`，`s→+∞`，则

\[
L_{\mathrm{CCT},c}=-\frac{s}{M_c}\|a\|^2\to-\infty.
\tag{10.1}
\]

对单个可独立变化的 pair，辅助函数

\[
f(m)=\alpha\operatorname{softplus}(-m)+\lambda a m
\]

还有以下性质：

| 系数条件 | 辅助目标行为 |
|---|---|
| `a<0, lambda>0` | 当 `m→+∞` 时线性项趋向负无穷，pair logistic 趋向 0 |
| `a>0, 0<lambda*a<alpha` | 存在有限最优 margin，满足 `p*=1-lambda*a/alpha` |
| `a>0, lambda*a>alpha` | 当 `m→−∞` 时辅助函数趋向负无穷 |
| `a=0` | 恢复普通 pair logistic |

中心化后非零 `a` 同时存在正值和负值。自然 BCE 会对错误排序相关的错误分类施加代价，但正确分类方向上的 BCE 可趋向零；因此加入 BCE 并不提供普遍的“数据损失必然有下界”保证。真实网络的 margin 相互耦合、`a` 随历史更新、Adam 采用 coupled weight decay，这些因素决定实际轨迹。式 (10.1) 是条件目标性质，不是已经观测到训练发散的结论。

研究决策：保留原始公式，按完整预算训练并记录 logit/margin 极值、分位数、`a` RMS、辅助梯度占比及 non-finite 状态。数值故障时保存状态并进入技术暂停；不能把早期 AUC 不佳当成此类故障。若完整训练确实显示幅度失控且改变算法选择，再把系数裁剪、margin 有界化或非负重加权登记为独立修订臂。**主方法不静默加入 clipping、温度、梯度投影或每步强制范数匹配。**

## 11. 机制假设及当前可作出的研究判断

| 层次 | 当前结论 | 能改变算法决策的证据 |
|---|---|---|
| 代数 | `q` 与 `p` 的中心化历史斜率相同；`sum(a)=0`；零和通常仍有梯度 | 阶段一等价性核验；通过后不重复包装为性能实验 |
| 代数 | 原始正方向压低相对高历史预测置信度的直接 margin，强化相对低置信度方向 | 原方向/反向、current-confidence 与非负重加权对照 |
| 机制假设 H1 | 历史条件关联能识别有训练价值的相对困难 pair | 历史预测在后续 Train batch 的增量；CCT 对 CURRENT_FIT / CURRENT_CONF 的选点增量 |
| 机制假设 H2 | 沿历史置信方向的间隔压缩有助于抑制过度置信或不利的分数分布扩张 | 同剂量 SCORE_VAR、反转与 margin 分布，以及 selected AUC/LogLoss 的对应关系 |
| 机制假设 H3 | 当前 Jacobian 重新响应历史比直接保存旧梯度更合适 | 对 A21 和匹配 PAIR 的组件增量；真实 Adam 更新变化 |
| 机制假设 H4 | 域任务条件化历史优于共享更粗的历史模型 | 全局/域/任务/域任务组织方式的匹配性能与支持统计 |
| 经验有效性 | 当前尚无本轮 CCT 完整训练结果 | 两数据、五 seed、各方法各读出独立 Validation 最优点 |

“低历史置信度”可能包含可学习困难结构，也可能包含噪声、有限支持或模型当时尚未学习的模式；式 (7.2) 还表示相对而非绝对置信度。实验以最终排序收益决定哪些解释成立，不预设“困难强化必然有益”。

已有固定 EMA 收益足以将其设为强内部参照；已有 PAIR、梯度新鲜度与正确关系记忆的局部负结果限定了相应载体和干预条件，支持设置强对照，也支持按新的输入关联载体完整评价 CCT。机制指标改善只解释训练行为，晋级依据仍是独立选点的主性能与保护规则。

## 12. 原文及补充对照的无歧义数学定义

除特别说明外，所有对照共用自然 BCE、`PAIR_CCT` 抽样、`alpha`、有效格聚合、训练预算和固定参数 EMA。历史替代项在 `k_c=0` 时为零。为匹配原始 CCT 的首事件时机，CURRENT_FIT、CURRENT_CONF 和 SCORE_VAR 的主要机制比较也使用 `1[k_c>0]` 激活；这是明确登记的匹配设置，计数由同一有效格规则维护。

### 12.1 CLEAN、PAIR_CCT 与无普通 pair 的 CCT

\[
L_{\mathrm{CLEAN}}=L_{\mathrm{BCE}},\qquad
L_{\mathrm{PAIR\_CCT}}=L_{\mathrm{BCE}}+\alpha L_{\mathrm{PAIR}},
\]

\[
L_{\mathrm{CCT\_NO\_PAIR}}=L_{\mathrm{BCE}}+\lambda L_{\mathrm{CCT}}.
\tag{12.1}
\]

最后一臂保留 pair 抽样与所有历史统计，只删除普通 logistic pair 损失。

### 12.2 标量历史残差 SCALAR_HIST

用旧历史的配对导数均值作为整个格的单一系数：

\[
L_{\mathrm{SCALAR},c}=\operatorname{sg}(\mu_{q,c})\bar m_{c,t},
\quad
g_{\mathrm{SCALAR},c}=\mu_{q,c}\frac1{M_c}\sum_j J_j.
\tag{12.2}
\]

完整目标为 `L_BCE + alpha L_PAIR + lambda mean_c L_SCALAR,c`。该对照将历史标量施加于当前平均 margin 响应，是 PDF 第 8 步的工程具体化。`mu_q≤0`，它倾向整体强化配对间隔；没有特征与置信度的配对指派信息。

标量控制不对标量作当前中心化，否则 `mu_q−mean(mu_q)=0`，形成恒零干预。也不能把标量目标从 `mu_q` 换成 `mu_p` 并称等价：`p/q` 的常数消除依赖中心化协方差，未中心化的标量传输不满足该等价。

### 12.3 当前关联拟合 CURRENT_FIT

只用当前 batch 的四个事件矩求

\[
C^{\mathrm{cur}}=\overline{\psi\psi^\top}-\bar\psi\bar\psi^\top,
\quad b^{\mathrm{cur}}=\overline{\psi q}-\bar\psi\bar q,
\]

\[
\beta^{\mathrm{cur}}=(C^{\mathrm{cur}}+\rho_{\mathrm{ridge}}I)^{-1}b^{\mathrm{cur}},
\quad a_j^{\mathrm{cur}}=\operatorname{sg}\bigl((\psi_j-\bar\psi)^\top\beta^{\mathrm{cur}}\bigr).
\tag{12.3}
\]

将式 (8.1) 中的 `a` 替换为 `a_cur`。即使 `q` 由当前模型产生，整个拟合与系数都必须 detach；否则会额外引入 `∂beta_cur/∂theta`，改变所比较的机制。此臂回答历史跨事件积累是否优于当前关联压缩。

### 12.4 当前置信度 CURRENT_CONF

\[
a_j^{\mathrm{conf}}=\operatorname{sg}(p_j-\bar p)
=\operatorname{sg}(q_j-\bar q),
\quad
L_{\mathrm{CONF},c}=\frac1{M_c}\sum_j a_j^{\mathrm{conf}}m_j.
\tag{12.4}
\]

完整目标为 `L_BCE + alpha L_PAIR + lambda mean_c L_CONF,c`。不使用 `R`、岭回归或历史斜率。该控制将原始有符号作用形式保留，检验历史输入关联是否超过直接使用当前置信度的调节。它和 CURRENT_FIT 分别代表“直接当前置信度”与“当前特征回归”，两者不能合并。

### 12.5 格内系数打乱 SHUFFLE

对每个有效格独立均匀抽取 permutation `pi`，

\[
\tilde a_j^{\mathrm{shuffle}}=\operatorname{sg}(a_{\pi(j)}).
\tag{12.5}
\]

保持系数多重集合、均值和 RMS，打破系数与具体 pair 的对应。固定当前 `J,a` 时，`E_pi[g_shuffle]=0`；但某次 shuffle 的梯度范数可与原始梯度不同，Adam 的期望更新也不能由该零均值直接推出。因此M02不能仅以系数RMS解释实际作用。按 [06](06_MECHANISM_ANALYSIS.md) 在最多五个固定锚点，对同状态且含相同 $\lambda$ 的C05原系数项与M02置换项梯度作有限比较；$\lambda=0$ 不探针。本方案不记录逐步梯度剂量，也不构造Adam shadow反事实。

### 12.6 等年龄历史 pair 重放 REPLAY

为每个格记录每次有效事件的 Train 正负行号列表及原始全局步号。对当前有效且已有历史的格，每个 replay 抽样独立执行：

\[
e\sim\operatorname{Categorical}(w_{k,1},\dots,w_{k,k}),\quad
j\sim\mathrm{Unif}\{1,\dots,M_{c,e}\},
\]

\[
m_r^{\mathrm{replay}}=z_{\theta_t}(x_{c,e,j}^+,c)-z_{\theta_t}(x_{c,e,j}^-,c),
\quad
L_{\mathrm{REPLAY},c}=\frac1{M_c}\sum_{r=1}^{M_c}\operatorname{softplus}(-m_r^{\mathrm{replay}}).
\tag{12.6}
\]

完整目标为 `L_BCE + alpha L_PAIR + lambda mean_c L_REPLAY,c`。旧 pair 重新在当前权重上前向，目标仍是训练标签定义的正负关系。历史事件年龄分布与式 (5.4) 精确匹配，有限次抽样的实际年龄频率另行记录；不能用固定最近窗口、均匀全历史或正确 pair 筛选代替此对照。

CCT 压缩所有历史事件的四矩，REPLAY 每步按同一分布抽样旧 pair；这是分布和剂量匹配，不是“压缩状态与显式样本拥有相同字节数”。两臂共用当前 `M`、历史每格每步 `M` 的允许剂量、lambda 候选和选点机会。REPLAY 的额外前向、索引存储、实际重复行及训练用时独立报告；所有当前与历史损失合并后只有一次 backward 和一次 Adam。

### 12.7 同历史模型的软目标蒸馏 SOFT_KD

\[
t_j=\operatorname{clip}_{[0,1]}
\left(\mu_{q,c}+1+(\psi_j-\mu_{\psi,c})^\top\beta_c\right),
\]

\[
L_{\mathrm{KD},c}=\frac1{M_c}\sum_j
\ell_{\mathrm{BCE}}\bigl(m_j,\operatorname{sg}(t_j)\bigr),
\qquad
\frac{\partial\ell_{\mathrm{BCE}}(m_j,\operatorname{sg}(t_j))}{\partial m_j}=p_j-t_j.
\tag{12.7}
\]

完整目标为 `L_BCE + alpha L_PAIR + lambda mean_c L_KD,c`。它使用原始 CCT 同一四矩、衰减、投影、岭系数和历史均值；target 使用历史中心 `mu_psi`，重建绝对概率后按 PDF 公式 (6) 裁剪到 `[0,1]`。不再把 `a` 当作概率、不改用 `sigmoid(a)`、不额外加入温度。裁剪率是诊断指标。

主控制在当前 pair 上使用软目标，不额外抽旧行；历史支持来自同一历史四矩。REPLAY 使用旧 pair，KD 使用相同压缩历史，二者分别回答数据年龄与历史信息使用形式。其候选预算、当前支持和允许历史剂量按实验矩阵匹配，并报告真实资源差。

### 12.8 非负历史重加权 NONNEG

保留旧历史 `a_j`，定义 `s_c=sqrt(mean(a_j^2))`。若 `s_c=0`，令 `w_j=1`；否则使用

\[
u_j=\frac{\operatorname{sg}(a_j)}{s_c+\epsilon_w},\qquad
w_j=M_c\frac{\exp(-\gamma u_j)}{\sum_l\exp(-\gamma u_l)},\quad\gamma\ge0.
\tag{12.8}
\]

`w` 整体 detach，以稳定 softmax 实现。`epsilon_w` 是浮点保护常量；其值在配置中固定。`w_j>0`、`mean(w)=1`，负号使相对低历史预测置信度的 pair 获得更高普通 pair 权重。

主非负对照完整目标为

\[
L_{\mathrm{NONNEG}}=L_{\mathrm{BCE}}+
\alpha\frac1{G_t}\sum_c\frac1{M_c}\sum_j w_j\operatorname{softplus}(-m_j).
\tag{12.9}
\]

此臂 `lambda=0`，由 `gamma` 调节历史使用强度。总名义 pair 质量保持 `alpha`，`gamma=0` 精确回到 `PAIR_CCT`；任何 pair 的辅助导数都为 `alpha*w_j*(p_j−1)≤0`。这样直接比较历史关联的非负使用与原始 signed 使用，避免额外增加一份统一 pair 质量。`w` 的 RMS 归一化只属于本控制，不反馈到原始 CCT。`M06` 的 matched 配置固定 `gamma=1`；competitive family按05在六个gamma候选中开发选参，不做逐步梯度剂量匹配。

### 12.9 反向传输 REVERSE

\[
L_{\mathrm{REVERSE}}=L_{\mathrm{BCE}}+\alpha L_{\mathrm{PAIR}}-\lambda L_{\mathrm{CCT}}.
\tag{12.10}
\]

同状态、同历史、同 pair、同 `lambda` 时，历史辅助梯度恰为原梯度的相反数，范数严格相同。完整训练后两臂历史和 Adam 状态会因轨迹不同而分化；这些分化是长期处理效应的一部分。该恒等式是解析结论；本方案不为M07增加独立梯度探针，也不从参数更新范数推断局部梯度范数。

### 12.10 自然格质量聚合 NATURAL_MASS

当有效格非空时定义

\[
\omega_{c,t}=\frac{n_c(t)}{\sum_{c'\in\mathcal C_t}n_{c'}(t)}.
\tag{12.11}
\]

把式 (8.1) 的两个辅助项的 `1/G_t` 同时替换为 `omega_c,t`，其余计算不变。该定义保留辅助总质量为 1，并把格间质量改成当前自然有效标签支持。所有格均有效时，`omega_c=n_c/(b_t T)`。只改变一项的版本必须单独登记。

配套 `PAIR_NATURAL_MASS` 使用相同权重且 `lambda=0`。记录 `Z_t=sum_(c in C_t)n_c/(b_t T)`、无效格 mask、被排除的自然质量，以及各格正负行复用率；自然格权重不会消除 pair 抽样本身的正负类平衡作用。主对照使用归一化后的有效支持权重 `omega`，不额外启动未重归一的 `n_c/(b_t T)` 训练臂。

### 12.11 简单分数分布正则 SCORE_VAR

选用同当前 pair 的中心化 margin 方差：

\[
L_{\mathrm{VAR},c}=\frac1{2M_c}\sum_j(m_j-\bar m_c)^2,
\quad
\frac{\partial L_{\mathrm{VAR},c}}{\partial m_j}=\frac{m_j-\bar m_c}{M_c}.
\tag{12.12}
\]

完整目标为 `L_BCE + alpha L_PAIR + eta_var mean_c L_VAR,c`。M08 的 matched 配置使用 `eta_var=lambda*`，不单独开展competitive超参数搜索。方差项按普通 autograd 求导；均值导数自动抵消，不需要把中心化 margin detach。该控制压缩当前 margin 分布，而 CCT 沿旧历史输入关联方向调节当前协方差。按 matched 结果与M08已注册目标解释，不新增逐步梯度剂量对照。

## 13. 历史组织方式与 MDMT 条件化

主方法的历史键为 `g(c)=(d,u)`。其余三种组织方式为

\[
g_{\mathrm{global}}(d,u)=0,\quad
g_{\mathrm{domain}}(d,u)=d,\quad
g_{\mathrm{task}}(d,u)=u.
\tag{13.1}
\]

对组织键 `g`，每个全局步骤将本步骤属于该键的有效格事件矩等权汇总为一次 pooled 事件：

\[
\bar S_{g,t}=\frac1{|\mathcal C_{g,t}|}\sum_{c\in\mathcal C_{g,t}}\bar S_{c,t},
\quad \mathcal C_{g,t}=\{c\in\mathcal C_t:g(c)=g\}.
\tag{13.2}
\]

只推进一次 `k_g`，之后按同样的 raw EMA、偏差修正和岭回归读取 `beta_g`。当前仍在每个原域任务对内中心化并聚合：`a_(c,j)=(psi_(c,j)−bar(psi_c))^T beta_(g(c))`。这使历史组织变化与当前 pair 定义、当前格质量变化分开。

原生 pooling 的统计支持和容量随粒度变化：全局/域/任务/域任务分别有 1/3/2/6 份四矩状态，单份事件中的 pair 支持也不同。将全部格按某个固定循环顺序逐个写入同一全局 EMA 会使后写格更年轻，形成顺序偏置，因此必须按式 (13.2) 在当前步先混合事件矩再单次写入。本精简方案直接以原生四粒度（`GLOBAL/DOMAIN/TASK/CELL`）的五 seed Validation selected AUC/LogLoss 与成本作为算法粒度选择依据，不运行冗余的 252 位置分块路由对照。

跨格斜率比较共用同一个 `R`，同时记录各格 `C`、`b`、ridge 强度和支持量；斜率差异兼有真实关联差异与有限样本拟合差异。若较粗历史在选点收益、保护和成本上更好，最终方法采用较粗历史；域任务粒度不享有预设优先资格。

## 14. Gaussian、固定 EMA 和离线评价边界

原始独立 CCT 使用 clean 输入和 Online 更新前 logits。Gaussian 组合的主版本也令 pair、`psi`、`m`、`q` 和历史四矩全部来自 **clean view**；Gaussian 按既有协议作用于其自身增强目标。这样 CCT 的历史坐标与观察对象在两个条件下保持一致。

embedding Gaussian 并没有对应的原始 one-hot 新输入，不能直接把扰动后的 embedding 当作固定 `v(x)`。若后续注册增强视图置信度控制，应明确用 clean 固定输入预测 augmented-view confidence，并同时为其配套 pair 监督和视图 RNG；该控制单独编号，不改写原始 clean CCT。

历史观测始终取 Online，参数 EMA 只作既有固定平均与独立读出；不在主方法中以 EMA 预测替代历史 `q`，也不将 EMA 模型作为 CCT teacher。训练机制和参数平均的交互通过完整因子实验评价。

模型选择和推理使用选中的 Online 或参数 EMA 权重。CCT 的 `R`、四矩、`beta_c` 和 pair 采样器都不参与常规单条推理。Validation、未来获准的 Test、离线诊断不更新历史，不推进计数，也不重新拟合词表或 scaler。后续 Train batch 预测诊断按“读取该批之前的历史”形成预测，再在常规训练顺序中写入该批，避免把拟合内相关当成未来预测能力。

## 15. 边界情形与验收答案

| 情形 | 原始 CCT 的规定行为 |
|---|---|
| 当前格缺正例或缺负例 | 无该格辅助项；不写历史、不推进计数、不按全局步衰减 |
| 全 batch 无有效格 | 只训练原自然 BCE；Adam 成功后参数 EMA 正常更新 |
| 当前格有效但 `k_c=0` | `beta_c=0,a=0`，普通 pair 仍训练；步后写入首个有效事件 |
| `M_c=1` | 当前 `a=0`，CCT 本步为零；pair 和四矩写入照常，跨事件历史本身仍可有协方差 |
| 仅有一个正例和一个负例，却抽 `M>1` 次 | 有放回重复同一 pair；当前 `psi` 相同，CCT 为零；保留普通 pair 与历史事件 |
| 历史 `q` 完全常数 | `b_q=0,beta_c=0`；常数相移等价性仍成立 |
| 当前 `psi` 全相同 | `a=0`，无 CCT 梯度 |
| 当前 pair 的 margin Jacobian 全相同 | 零和系数使 CCT 参数梯度为零，即使 `a` 不全零 |
| `beta_h=0` | 历史取上一次有效事件，当前事件仍在使用之后写入 |
| `alpha=0` | 保留全部配对与历史，仅删除普通 pair logistic 项 |
| `lambda=0` | 模型路径应与同配对 `PAIR_CCT` 相同；被动历史统计不消耗训练 RNG |
| `alpha=lambda=0` | 模型/Adam/EMA 应与现行 CLEAN 匹配 |
| `rho_ridge>0`、历史特征秩不足 | 岭系统仍有唯一数学解，无需删维或跳过该事件 |
| NaN/Inf、非法标签、投影 checksum 不一致 | 技术错误；保留收据并修复恢复，不记为已完成性能负例 |

## 16. 数学验收清单

阶段一至少核验以下性质，具体容忍度与测试入口见 [03_IMPLEMENTATION_SPECIFICATION.md](03_IMPLEMENTATION_SPECIFICATION.md)：

1. 稠密 one-hot 小例与按字段查列投影精确对应；同域 domain 常量消差。
2. pair 正负侧独立、有放回、固定 `M`；无效格和尾批遵循式 (4.1)。
3. raw EMA 加偏差修正等于式 (5.4) 的显式历史加权；空历史、`beta_h=0`、跨无效批次计数均正确。
4. raw `p/q` 状态满足式 (6.4)，中心化斜率满足式 (6.3)。
5. 当前中心化的 `sum(a)` 为数值零；同一历史下用历史中心替代当前中心应被测试识别。
6. `mean(a*m)` 与式 (9.7) 相等；autograd 与 `J^T a/M` 对应。
7. 两 pair 非零梯度例、`M=1`、相同 Jacobian 等退化情形符合第 15 节。
8. `lambda*a > alpha*(1-p)` 与辅助导数反转判定逐项一致；REVERSE 同状态梯度与原始项互为相反数。
9. 将本批历史写入提前，应使“旧历史不受当前 q 改写”的测试失败；正确实现只在 Adam/EMA 之后提交更新前快照。
10. `q/p` 等价短轨迹对照覆盖斜率、系数、历史梯度、Adam 状态与更新、参数 EMA、Online/EMA 预测；该核验不扩展为额外正式算法臂。

上述检查证明实现遵循原始算法。正式训练回答算法是否有稳定收益，机制对照决定历史组织和传输方式的选择；通过数学验收后直接进入完整主性能阶段。

