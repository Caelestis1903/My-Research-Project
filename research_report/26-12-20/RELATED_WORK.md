# VA-HAT 相关工作与数学目标对照

VA-HAT 的 A5 用同一份历史预测完成两件事。内层寻找使学生预测偏离历史预测的扰动，外层训练学生在扰动下接近历史预测。RSLAD 已将固定鲁棒教师的软标签用于这两个环节。EAAT 则提供了另一种分工，学生确定方向，EMA 教师提供外层目标。区分这两种分工，关键在于追踪内层散度两端的预测分别来自哪个模型。

## 1. 对齐内外层目标

记 $S,T$ 为学生与训练教师的概率预测函数，$E_S(x)=[e,c]$ 为学生表示。$e$ 是非域嵌入，$c$ 包含域嵌入和 MovieLens 的连续年龄特征。下文的 $E+r$ 表示 $[e+r,c]$。设 $E=E_S(x)$，$p=S(E)$，$q=T(E_T(x))$，$q_b=T(E)$。所有参照预测均停止梯度。对照文献时，$S(x)$ 和 $T(x)$ 分别表示从原始输入到预测的完整模型。

对一个二分类任务，记 $K(a,b)=D_{\mathrm{KL}}(\mathrm{Ber}(a)\Vert\mathrm{Ber}(b))$，交叉熵 $C(a,b)=H(a)+K(a,b)$。固定目标 $a$ 后，两种损失对学生 logit 的导数均为 $b-a$。下表省略两个任务、全批样本的均值操作。每个样本用两项任务损失的联合梯度确定一个共享扰动。

| 配置 | 内层探测量，按 $\delta$ 求梯度 | 外层一致性目标 |
|---|---|---|
| A2 / A3 | $K(p,S(E+\delta))$ | 分别为 $p$ / $q$ |
| A4 | $K(q_b,T(E+\delta))$ | $q$ |
| A5 / A6 | $K(q,S(E+\delta))$ | 分别为 $q$ / $p$ |
| A7 | A5 与 A3 的原始梯度之差 | $q$ |

外层损失为 $C(y,S_{\mathrm{train}}(E))+\lambda C(a,S_{\mathrm{train}}(E+r))$，其中 $a$ 取表中目标，$r$ 停止梯度。探测和目标计算使用评估模式。外层保留学生嵌入的梯度，扰动分支独立抽取 Dropout 掩码。A0 只用真实标签，A1 沿随机方向扰动并使用 $q$，A8 将 A5 的训练教师换成推理用的 Fast EMA。[设计 §§3–6](DESIGN.md) 与[训练实现](../../experiments/va_hat_20261220/models.py#L117-L230)给出各分支的计算路径。

## 2. 局部敏感性、教师监督与跨模型方向

**VAT 与 Mean Teacher 分别给出方向和监督的参照。** [Miyato 等，VAT，式 (5)–(8)、(13)–(14)、(17)](https://arxiv.org/pdf/1704.03976#page=4) 以当前模型的干净分布为参照，求

$$
r^*=\arg\max_{\lVert r\rVert_2\le\epsilon}
D_{\mathrm{KL}}\!\left(S(x)\Vert S(x+r)\right).
$$

原文用随机小扰动处的梯度近似幂迭代，再将相同的局部散度加到监督损失上。A2 将该机制用于非域嵌入和两个 Bernoulli 输出。[Tarvainen 与 Valpola，Mean Teacher，§2、图 2](https://arxiv.org/pdf/1703.01780#page=3) 在学生更新后令 $\theta'_t=\alpha\theta'_{t-1}+(1-\alpha)\theta_t$，用 $\mathbb E\lVert f_{\theta'_t}(x,\eta')-f_{\theta_t}(x,\eta)\rVert_2^2$ 约束两个带噪预测。A1、A3 继承参数平均与教师监督，教师在干净样本上给出软目标。

**EAAT 与 A3 共享学生探测、教师监督的分工。** [Linville 等，EAAT，Seismological Research Letters 92(1)](https://doi.org/10.1785/0220200195) 在地震事件分类中结合 VAT 与 EMA。Sandia 的 [eaat.py](https://github.com/sandialabs/shadow/blob/master/src/shadow/eaat.py#L39-L65) 将学生传入 [vat.py](https://github.com/sandialabs/shadow/blob/master/src/shadow/vat.py#L132-L171)。按 [losses.py](https://github.com/sandialabs/shadow/blob/master/src/shadow/losses.py#L41-L54) 的默认 KL 参数顺序，探测量为 $D_{\mathrm{KL}}(S(x+\delta)\Vert S(x))$，与 A3 的顺序相反。外层 [mt.py](https://github.com/sandialabs/shadow/blob/master/src/shadow/mt.py#L127-L144) 使用 $D_{\mathrm{KL}}(T(x+\eta')\Vert S(x+r))$。该实现默认给教师输入加噪，并比较正反扰动以修正方向。

**A4 是 PS-MT 中 T-VAT 的单教师匹配版。** [Liu 等，CVPR 2022，式 (3)–(6)](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_Perturbed_and_Strict_Mean_Teachers_for_Semi-Supervised_Semantic_Segmentation_CVPR_2022_paper.pdf#page=4) 令 $z^s$ 为学生编码器特征，$P(z)=\mathrm{softmax}((g_{t_1}(z)+g_{t_2}(z))/2)$ 为两个教师解码头的集成预测。内层最大化 $P(z^s)$ 与 $P(z^s+r)$ 的逐像素 KL 之和。[补充材料 §1.1，式 (1)–(2)](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Liu_Perturbed_and_Strict_CVPR_2022_supplemental.pdf#page=1) 在高斯探测点求梯度并归一化到 $\epsilon=2$。原文每轮只对其中一个教师做 EMA 更新，外层对集成硬伪标签使用置信度加权交叉熵。匹配版 A4 在同一学生表示上用单教师计算干净与扰动预测，外层才改用教师自身嵌入上的 $q$。A5−A4 比较的是两种内层目标在统一推荐协议下的差异。

**RSLAD 与 A5 共享教师到扰动学生的 KL 方向。** [Zi 等，RSLAD](https://arxiv.org/pdf/2108.07969#page=3) 的式 (3) 内层把学生输入印作 $x$，表 1 写作 $x'$。[官方内层代码](https://github.com/zibojia/RSLAD/blob/main/rslad_loss.py#L34-L48) 对学生对数概率和教师概率调用 KL 损失，实际在图像的 $\ell_\infty$ 邻域内多步投影上升，最大化

$$
D_{\mathrm{KL}}\!\left(T(x)\Vert S(x')\right).
$$

[官方训练代码](https://github.com/zibojia/RSLAD/blob/main/resnet18_rslad_cifar10.py#L35-L58) 用固定的预训练鲁棒教师同时蒸馏干净和扰动学生。A5 用在线更新的 EMA 提供历史目标，在非域嵌入上做一次梯度探测，干净分支仍由真实标签监督。教师软标签同时参与内外层已有直接先例，A5 的差异集中在教师如何随训练演化，以及历史偏差如何影响联合扰动。

## 3. 推荐场景中的扰动预算与信息共享

**APR 和 PamaCF 用推荐损失选择参数扰动。** [He 等，APR，式 (4)–(7)、(12)](https://arxiv.org/pdf/1808.03908#page=3) 最大化 $L_{\mathrm{BPR}}(\Theta+\Delta)$，外层最小化 $L_{\mathrm{BPR}}(\Theta)+\lambda L_{\mathrm{BPR}}(\Theta+\Delta^*)$。其矩阵分解实现扰动用户和物品向量。[Kaike Zhang 等，PamaCF，推论 1、式 (5)–(6)](https://arxiv.org/pdf/2410.22844#page=6) 延续推荐损失的内外层结构，按用户嵌入范数 $n_u$ 和全体用户平均范数 $\bar n$ 设置 $\lVert\Delta_u\rVert\le\rho\,\sigma((n_u-\bar n)/\bar n)$。两者都无需历史教师。按嵌入尺度分配预算已有先例，VA-HAT 按每行非域表示的范数设相对半径，用预测散度选择方向。

**M3oE 与 AutoIFS 描述域和任务之间的信息如何共享。** [Zijian Zhang 等，M3oE，式 (7)–(9)、(11)](https://arxiv.org/pdf/2404.18465#page=5) 融合共享、域、任务专家表示，再由 $\hat y_{d,t}=\sigma(f^{d,t}_{\mathrm{tower}}(h_d))$ 输出各域任务预测，原文另给出融合权重的双层优化。[Yang 等，AutoIFS，式 (14)–(19)](https://arxiv.org/pdf/2512.13396#page=5) 以 $g_i^m=\sigma(\tau w_i^m)$ 选择每个样本、任务要剪除的关系信息，用 $L+\lambda\sum_{i,m}\lVert g_i^m\rVert_1$ 训练，再将门离散化。各组沿用 M3oE fixed1 的网络结构和路由规则。MDMT 适配体现在保护域特征、按所属域取两个任务输出，并由两任务共同决定扰动。每个任务单独计算的方向用于诊断。

## 4. 如何识别历史偏差的独立作用

令 $B$ 为批大小，$p_0=S(E+\delta_0)$。$J$ 是同一探测点处学生输出 logit 对非域扰动的雅可比矩阵，保留原生门控输入的梯度截断。由 BCE 的导数直接得到

$$
g_{\mathrm{HA}}
=\frac{J^\top(p_0-q)}{2B}
=\underbrace{\frac{J^\top(p_0-p)}{2B}}_{g_{\mathrm{local}}}
+\underbrace{\frac{J^\top(p-q)}{2B}}_{g_{\mathrm{hist}}}.
$$

该恒等式适用于归一化前的原始梯度。A7 单独保留第二项，A5−A7 检查加入局部项的增量。A5−A3 与 A6−A2 分别在教师、学生监督下改变方向。两项差值之差给出方向与监督的交互。A5−A8 则固定 Fast 推理，检查独立教师时间尺度的作用。

对第 $i$ 行，$s_i=\max(\lVert e_i\rVert_2,10^{-6})$，随机探测为 $\delta_{0i}=0.01s_i u_i$，$u_i$ 为归一化高斯方向。[原生归一化](../../experiments/va_hat_20261220/models.py#L148-L174) 给出

$$
\lVert r_i\rVert_2=\epsilon_{\mathrm{rel}}s_i
\min\!\left(1,\frac{\lVert g_i\rVert_2}{10^{-8}}\right).
$$

相同名义预算下，梯度落在归一化下限以下的样本实际扰动更短，零梯度对应零扰动。批均值中的 $2B$ 也影响触发下限的比例。训练差值要结合实际半径分布解读。严格等半径诊断只比较所有方向均非零的共同样本，回答固定模型状态下方向如何改变预测。独立训练收益由匹配实验的五种子配对差值衡量。
