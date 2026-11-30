# 06 · 同步机制分析与 MDMT 条件化研究

## 1. 分析目标与执行顺序

**机制分析服务于 selected 排序收益和算法构成选择。** 原始 CCT 完整训练与诊断同时开展；正确性测试通过后，按 04 完成两数据五 seed 核心矩阵，不以单个 seed、早期 AUC、预测相关性或梯度统计阻断原始算法。

最终分析先看各 arm、seed、Online/EMA 独立 selected 的 AUC、同点 LL、六格保护与成本，再看形成这些 selected 模型的训练过程，最后看共同 E1/E5/E10/E20/E35/E50 的阶段差。这个顺序继承 EXP063/071 的 EMA 稳定收益、EXP080 的同状态 Adam 验证，以及 EXP083 的早期/selected/末期分离。来源与精确数值见 [01_RESEARCH_CONTEXT.md](01_RESEARCH_CONTEXT.md)。

代码根为 experiments/cct_20261130_v3，原始诊断根为 artifacts/cct_20261130_v3，分析报告根为 research_reports/cct_20261130_v3。实验 ID 以 [04_EXPERIMENT_MATRIX.md](04_EXPERIMENT_MATRIX.md) 为准；本文件中机制名称解释该矩阵的研究问题。

## 2. 四层结论与证据单位

| 层次 | 直接检验的量 | 结论使用方式 |
|---|---|---|
| 数学性质 | p/q 协方差等价、格内系数和为零、训练图梯度、局部 margin 导数符号 | 数值测试通过后作为确定性质，不反复训练“证明” |
| 经验机制 | 后续批次预测、系数分布、阶段稳定性、各格关联差异 | 描述历史保存了什么、干预实际改变了什么 |
| 局部干预 | 同一 θ/m/v/step 下的 Adam ON/OFF、来源/参数组移除、真实前向差 | 定位指定状态下的作用路径和剂量 |
| 完整算法 | 五 seed、独立选点、强内部控制、发表模型与必要跨骨干比较 | 决定保留、简化、修订或停止当前具体版本 |

统计单位为配对训练 seed。Pair、step、epoch、六格、Online/EMA 和多个锚点是 seed 内重复测量，不扩充独立 n。机制相关性与局部效应并列解释，完整训练消融提供算法层干预证据。

## 3. 记号与方向的精确定义

格 c=(d,t)，当前配对 j=1…M，M=256，首个投影维度 K=64。m 为正例减负例的 raw-logit margin，p=σ(m)，q=p−1。历史岭回归向量记为 β_c（代码字段 slope），交叉协方差专用 b_c；岭参数为 rho_ridge，历史衰减为 beta_h，参数 EMA 衰减为 r_ema。

$$
a_{cj}=(\psi_{cj}-\bar\psi_c)^\top\beta_c,\qquad
d_{cj}=\alpha(p_{cj}-1)+\lambda a_{cj}.
$$

当前辅助格权重统一记为 ω_c，原始版本为 ω_c=1/|C_t|，自然质量版本见第 13 节。对原训练计算图：

$$
g_H=\lambda\sum_{c\in C_t}\frac{\omega_c}{M}
J_{c,\mathrm{train}}^\top a_c.
$$

正 a 对该 margin 的直接损失导数为正，负 a 的直接导数为负。α>0 时 d>0 表示相对于普通 logistic PAIR 的局部 margin 导数方向反转。真实参数更新中各 pair 通过共同参数耦合，a/d 的符号与实际 margin 变化分别记录。

**Jacobian 按现有训练图定义。** Fixed1 的 gate 输入含 embedding.detach，J_train 保留此停止梯度路径；真实参数改变后 gate 的前向输入仍可能改变。因此 J_train·δθ 与真实前向 margin 差的残差包含非线性效应和停止梯度路径响应，不能全部称为二阶 Taylor 误差。训练图 VJP/JVP、真实 Adam 位移和真实前向变化分别输出；诊断不恢复训练中被 detach 的 gate 输入导数。

## 4. 边训练边记录的具体预算

### 4.1 三级记录

| 级别 | 频率与范围 | 工作 |
|---|---|---|
| L0 流式统计 | 每个正式 arm 的每个有效训练 step | 利用已算 ψ/m/p/a/历史状态累计预测、支持、年龄、反转、损失和求解统计，不加模型 forward |
| L1 组件梯度 | 每 epoch 最后一次真实更新；所有含 PAIR/历史项的正式 arm | 同一图分别取 BCE、PAIR、历史梯度，记录全局/参数组 norm/cosine 和实际 optimizer 位移 |
| L2 同状态分析 | 原始 CCT、匹配 PAIR、无 PAIR CCT、shuffle、当前置信度、反向、非负权重、native 四粒度、最终 Gaussian 组合 | E1/E5/E10/E20/E35/E50 末 step，加 Online/EMA 各自 selected 对应末 step，分析源格/参数组和 Adam counterfactual |

不存在的组件记零并标明 component_absent，零范数 cosine 记 NA。L0 以逐 epoch 聚合为主，异常事件单列；L1/L2 保留 step 和状态身份。Pair 级明细每格每锚点按固定诊断 RNG 抽 64 个位置；均值、RMS、反转率、分位数使用全部当前 M 个 pair。匹配比较复用位置键。

历史/机制增量按真实 loss factory 定义：令 L_base 为对应的匹配底座，统一记 g_H=∇(L_method−L_base)。M06 NONNEG_PAIR 的增量是 α∇mean[(sg(w)−1)softplus(−m)]，OFF 分支取 w=1；λ=0 不代表该臂历史作用为零，也不再重复加一份普通 PAIR。KD、replay、scalar、current、reverse 分别从自己的真实 loss factory 取增量。P01–P05 对此增量使用与实际训练相同的参数组 mask。原样 A21 的差异位于 optimizer history 而非 loss，另记 OPTIMIZER_HISTORY 通道与原适配器状态，不用零 loss 差断言其历史作用为零。无对应组件的普通 Clean 只记录公共训练量，不为填充诊断列额外构造训练目标。

### 4.2 Selected 锚点重建

每 epoch 最后一步暂存 pre-step 包：online、完整 Adam、EMA、CCT 原始矩/计数、batch 行 ID、pair ID、预更新统计、RNG、源码/数据/config 身份。若该 epoch 刷新 Online 或 EMA 最佳 Validation AUC，将此包与相应 selected post-step 模型绑定，否则释放。两个读出最多各保留一份 selected 包，同 epoch 去重。

结束后重放该真实最后一步，ON 分支必须再现原 post-step online/Adam/EMA 和预测，再从相同 prestate 求其他分支。报告标为 SELECTED_PRESTEP，解释“产生所选模型的最后一次实际更新”。存储恢复遵循 03/07，重放只计诊断成本。L2 预定锚点同步执行，selected 锚点训练后补齐；局部结果不修改该条正式轨迹的配置。

Selected L2 应在 Journal.complete 和释放训练续跑状态前完成；若交给单独诊断作业，先把该 pre-step 包发布为独立 diagnostic packet 并实际读回校验，登记独立生命周期，收到 L2_COMPLETE 收据后才释放。最终 Test 只需要 compact selected 模型包，不依赖 Adam/pre-step 包。RAM 使用 03 中的 named SharedMemory track=False 机制，状态可达性以实际 get/hash 为准，不根据 writer 是否退出推断状态丢失。

## 5. 历史模型对后续批次的 prequential 预测

### 5.1 先预测、后入库

每个有效格在读旧矩后、更新当前历史前计算：

$$
\widehat p_{h,cj}=\mu_{p,h,c}
+(\psi_{cj}-\mu_{\psi,h,c})^\top\beta_c.
$$

目标是当前模型对新批次 pair 的 p_t；拟合只用此前有效事件。空历史跳过评分并记录 warmup_count。保存未经截断的 raw_prediction，以及用于概率评分/软目标的 clipped_prediction=clip[0,1]；原始 CCT 的 a 不因此截断或归一化。

| 指标 | 定义与参照 | 决策用途 |
|---|---|---|
| preq_MSE_raw/clip | 当前 p 与历史预测的平方误差 | 关联在后续路径上是否可读 |
| preq_R2_vs_history_mean | 1−Σ(p−p_hat)²/Σ(p−μ_p,h)²，先累计再求比，零分母记 NA | 关联是否超过只有历史均值 |
| centered_corr/Spearman | 当前格内中心化预测与 p 的相关 | 区分斜率信息与总体置信度漂移 |
| mean_shift/slope_signal | 当前均值−历史均值、中心化预测 RMS | 分离截距滞后与关联强度 |
| clipping_rate | raw 预测越界比例与溢出分位数 | 明确软目标和 signed 的差别 |
| lagged_prediction | 每个预定 epoch 锚点冻结旧拟合，在随后一 epoch 新 pair 上只读评分 | 历史信息的有效时间长度 |

每格、每阶段和每 seed 单独聚合。不同 arm 的当前 p 会随路径变化，跨 arm 的 MSE 不是完全相同的预测任务；L2 在同一当前 θ/p/pair 上比较不同历史读法，提供同目标局部解释。

这些量测的是模型置信度的时序可预测性。若历史预测较准、原 signed 不增益而非负权重增益，保留关联并修订用法；若简单当前规则复制 selected 收益，优先简化。预测指标不用于替代 05 的 Validation AUC 参数选择。

## 6. 历史支持、年龄、容量与数值健康

### 6.1 两种时钟与有效支持

格 c 已有 n 个有效事件，事件 k 的归一化权重：

$$
w_{n,k}=\frac{(1-\beta_h)\beta_h^{n-k}}{1-\beta_h^n}.
$$

原始历史按各格自己的有效事件前进。每事件登记 global_step 和 epoch_fraction，累计年龄的一、二阶矩，报告有效事件年龄、Adam-step 年龄、epoch 年龄。当前 t 读取事件 s_k 的真实年龄是 t−s_k；相同 beta_h 不保证不同格具有相同真实时间尺度。

$$
N_{\mathrm{eff,event}}
=\frac{1}{\sum_k w_{n,k}^2}
=\frac{1+\beta_h}{1-\beta_h}
\frac{1-\beta_h^n}{1+\beta_h^n}.
$$

同时记录事件数、pair draws、正负支持、unique pair/endpoint 比例、重复率、空格比例。M·N_eff,event 只命名为 nominal_pair_ESS；有放回和跨事件复用使它不同于独立信息量。新增支持和重复曝光分别展示。

### 6.2 稳定性量

每次 solve 输出廉价量：偏差修正分母、协方差对称误差、trace、rho_ridge、实际数值 jitter、求解状态/相对残差、交叉协方差 b norm、斜率 β norm、βᵀCβ。完整 eigh、最小特征值、condition estimate、有效自由度 tr[C(C+rho_ridge I)⁻¹] 只在 L1/L2 采样诊断步计算，避免把每步求解膨胀成完整谱分解。实现与 03 的 Cholesky 规则一致。

投影记录 seed、K、预处理身份、ψ RMS/分位数。K/rho_ridge/beta_h 的候选按 05 执行；更小条件数、更高拟合精度或有效秩不是扩大搜索的独立理由。非有限、时序错误或未预定回退属于工程问题，按 03 处理。

### 6.3 跨阶段和格间关联

E1/E5/E10、selected 与后续锚点输出 β norm、相邻锚点余弦/相对距离、同输入 probe 的预测变化。在固定 Train-only 六格等质量 ψ probe 上计算：

$$
D(c,c')^2
=\operatorname{mean}\{[(\psi-\bar\psi)^\top(\beta_c-\beta_{c'})]^2\}.
$$

只在同数据、同投影坐标比较 β；零范数余弦为 NA。MDMT native 四臂同步维护只读 pair-position 奇/偶两份诊断矩：先把每格 M=256 位置分成各 128，再按对应 native 组织方式混合；两份均使用原本相同年龄核。格内半样本斜率差提供 resampling scale，与格间差对照。两个半样本可共享 endpoint，这衡量估计不稳定性，不能新增独立 n。

## 7. 系数、梯度反转与实际排序影响

### 7.1 系数和导数

每格输出 a 的 mean/sum、std/RMS、绝对值分位数、正/负/零比例、最大绝对值。中心化容差由 03 的精度测试固定。PAIR/CCT loss 分列；signed loss 可负，loss 更低不单独表示排序更好。

α>0 时：

$$
R_{\mathrm{reverse}}=\frac1M\sum_j
\mathbb 1\{\alpha(p_j-1)+\lambda a_j>0\}.
$$

另报零导数比例、λa 与 α(1−p) 的比值、按实际格权重聚合的反转质量。α=0 时反转率为 NOT_APPLICABLE，改报 a 符号。

固定当前 p 分箱为 [0,.5)、[.5,.75)、[.75,.9)、[.9,.99)、[.99,1]；再按历史预测和 a 符号分层。每箱报告数量、支持、a RMS、d 均值、实际 Δmargin；稀疏箱不单独增加统计检验。

### 7.2 Jacobian 传输与影响

不显式存巨大 Jacobian。VJP 求 J_trainᵀa，JVP 求参数位移的训练图一阶响应；输出：

- a RMS 与 history gradient norm，识别近似相同 Jacobian 的抵消。
- g_H 与 BCE、αPAIR 的 norm ratio/cosine，全模型与参数组分列。
- J_train·δθ、真实前向 margin 差及其残差，保留原 detach。
- 相对 CCT-OFF 的正例 logit、负例 logit、margin 差，区分共同升降和相对排序移动。

某坐标的各 pair Jacobian 相同时，Σa=0 导致该坐标 CCT 梯度为零；一般 J_trainᵀa 不为零。非零 a 与实际非零更新是两个实测环节。

### 7.3 分布与机制解释

每 epoch/selected 报告六格自然 Validation 正负 logit 均值/方差、固定 pair margin 分位数、AUC、LL；如 08 规定 Brier/ECE 则作为概率补充，选点规则保持原样。

| 候选解释 | 观测与直接对照 | 决策 |
|---|---|---|
| 历史困难方向强化 | 较低历史预测的 pair 实际扩大 margin，原 signed 对当前/随机/反向有 selected 优势 | 保留原方向，并说明成立条件 |
| 历史高置信方向正则化 | 较高预测方向的 margin/方差受抑制；原 signed 优于反向及匹配简单正则化 | 保留历史条件化分数调节解释 |
| 普通分数正则化充分 | 当前置信度或 centered-margin 方差复制主要 selected 收益 | 采用更简单有效形式，收窄历史独立性主张 |

低置信度同时可能包含可纠正困难样本、噪声或旧模型误判；梯度反转的价值由真实更新与完整对照决定。

## 8. 原生 Adam shadow：从梯度到更新

### 8.1 同状态 ON/OFF

每个 L2 锚点冻结真实 θ、Adam m/v/step、param groups、EMA、buffers、模式、RNG、history、batch/pair/增强身份。各分支深拷贝同一 prestate，使用相同原生 coupled Adam 参数。一般定义为 g_ON=∇L_method、g_OFF=∇L_base，机制增量 g_H=g_ON−g_OFF；对原始 signed CCT 专门写成：

$$
g_{\rm ON}=g_{\rm BCE}+\alpha g_{\rm PAIR}+\lambda g_{\rm CCT},
\qquad
g_{\rm OFF}=g_{\rm BCE}+\alpha g_{\rm PAIR}.
$$

u_ON=θ_ON−θ，u_OFF=θ_OFF−θ，CCT 边际位移 δu=u_ON−u_OFF。用原生 optimizer 真实计算两步；−lr·g_CCT、固定分母近似或两条独立训练路径状态之差不能替代此值。

M06 的 OFF 为 w=1 的匹配 PAIR，ON 为 detached 非负权重；自然质量版本的 OFF 用相同自然聚合 PAIR；Gaussian 版本的 OFF 保留相同 Gaussian BCE 背景和当前 PAIR。这样只移除被研究的机制增量。对于 A21 的 optimizer-history 定位，使用 03 的专用历史适配器，不强行用 signed CCT 的 λ=0 公式代替。

每参数 None/零语义沿真实分支：None 跳过原生更新；本来有梯度而减至零仍保留零 tensor 的 WD/step 行为。WD 由 optimizer 加一次。保存各分支 None mask 和参数私有 step。ON 与真实后态通过既定容差验证，同设备能精确一致的张量作 exact 检查。诊断不污染 live 模型、optimizer、EMA、history、RNG、loader 或 pair key。

### 8.2 更新和输出

每分支报告全模型/组的 norm、cosine、相对 θ norm、Adam 分子/分母变化，以及固定 Train/Validation probe 的 AUC、LL、pair correctness、margin。两个 EMA 分支从同一 F_pre 出发：

$$
F_{\rm ON}-F_{\rm OFF}
=(1-r_{\rm ema})(\theta_{\rm ON}-\theta_{\rm OFF}).
$$

核验该一步恒等式，并分别评价 Online/EMA 背景的前向效应；整段 EMA 收益由全部历史路径共同产生。

Probe 在所有训练前冻结：Train 和 Validation 各自按域均匀无放回取 min(4,096,N_domain) 个原行，每域保持自然标签分布；键为 (dataset,panel_version,91031,split,domain)，跨 arm/seed 共享。每格在其 probe 正负池内独立均匀有放回取 2,048 个评价 pair；缺类别时记录 NA 和支持。保存 row/pair ID hash，所有分支使用同一面板。Panel AUC/LL 标为 PANEL 指标，完整 Validation 每 epoch 的六格 AUC 仍唯一决定 selected；probe 只读，不用于选源、改梯度、调参或更新历史。该前向面板与第 9 节全 Train 关系 probe 分开登记。

### 8.3 参数组和源格

固定1互斥坐标按已核验 registry 建 manifest：

| 组 | 定义 |
|---|---|
| EMBED | 共享 embedding，排除 domain_indicator embedding |
| STAR_SKIP | shared_weight、shared_bias、skip_conn.*、star_mlp.* |
| EXPERT | expert.*，内部含 domain_specific 名字仍按实际共享模块归此组 |
| D0/D1/D2 | 域专有参数和 domain_indicator embedding 对应单行 |
| T0/T1 | task_expert.* 等实际 task-specific 模块 |
| DTdt | cell gate/tower，索引 i=t·3+d |

domain_indicator 通过 features.columns 定位，三行分别归 D_d。GATEdt/TOWERdt 若单列则从 DTdt 拆分，不重复计数；固定融合常量不建可训练 FUSION 组。

按实际 ω_c 分解 g_H=Σ_c g_H,c。在组 G 上：

$$
g_{-c,G}=g_{\rm ON}-\mathcal P_Gg_{H,c}.
$$

其他数据梯度、组外梯度、optimizer prestate 不变；另做整组 CCT-OFF。得到来源格×参数组×接收格的实际更新影响。核心大组为 EMBED、S_DENSE=STAR_SKIP+EXPERT、PRIVATE=D+T+DT，细组在预定锚点展开。Adam 非线性使 leave-one-out 效应不可相加当成总贡献分账。

各接收格报告 self/cross-cell 效应；04 中 P01–P05 的作用范围训练臂按冻结矩阵执行。本诊断本身不增加选择性共享网络、expert 或自动选源规则。

### 8.4 剂量控制

反向 a 在同状态下有相同独立历史梯度 norm，合并 BCE/PAIR 后的总梯度和 Adam 位移仍可不同。Shuffle 保留 a 分布，却改变 Jᵀa；非负权重、重放、蒸馏也有不同量纲。

每项比较报告 a RMS、历史梯度 norm、相对 OFF 的 Adam 位移 norm。匹配训练版本遵循 04/05。局部幅度对照可将各历史数据梯度缩到最小非零共同 norm 再运行 Adam；检查应用位移解释时，在同一 OFF 后态加共同 norm 的 δu 作只读前向，标为 APPLIED_DISPLACEMENT_CONTROL，不称原生 Adam 分支。

接近零的 norm 记 UNINFORMATIVE_DOSE，不补随机方向或放大噪声。原始 CCT 训练不添加在线 RMS 归一、符号截断或动态剂量修正。

## 9. 历史正确关系、翻转与信息保持

训练开始前用独立诊断 RNG 冻结 Train-only 六格均匀有放回 pair probe，每格 2,048 个位置，记录 unique endpoint/pair 数；probe 只观察，不加入历史或 loss。在 E5、E10、selected、E50 保存 Online/EMA margin。

对历史 s→后续 t 报告正确→错误、错误→正确、保持正确/错误、进入/离开 tie。严格正确 m>0、严格错误 m<0、tie=0；另报 ±.001 阈值的稳健翻转。每行保留分母、窗口长度和历史正确集合。采用两种口径：

- each_arm_origin：各 arm 自己 E5/E10 的 margin 描述自己的保持。
- shared_reference_origin：匹配 PAIR 的同 seed E5/E10 作共同参考，所有候选在同 probe、同历史正确集合上比较。

selected≤历史起点时记 NOT_FORWARD_WINDOW。共同轮次与各自 selected 的保持率分表，避免短窗口自然翻转少被误认为记忆效果。主图并列关系保持、selected AUC/LL 和六格变化。保持旧正确更多但新关系纠正更少时报告稳定性/可塑性取舍；最终仍按排序端点选方法。EXP083 已确认翻转可与更高 selected AUC 共存。

## 10. 原生四粒度：实际算法选择

### 10.1 Native 定义

| 实验 | 历史组 | 斜率数 | 每个事件 |
|---|---|---:|---|
| H01 GLOBAL | 所有格共享 | 1 | 至少一个有效格时，所有有效格事件矩等权平均、更新一次 |
| H02 DOMAIN | 同域任务共享 | 3 | 域内至少一个有效格时，该域有效格事件矩等权平均、更新一次 |
| H03 TASK | 同任务跨域共享 | 2 | 任务内至少一个有效格时，该任务有效格事件矩等权平均、更新一次 |
| 原始 CCT CELL | 域任务格独立 | 6 | 本格有效时，以其 M=256 配对矩更新一次 |

每组有自己的有效事件计数和偏差修正，使用相同候选 beta_h/rho_ridge/K。当前系数始终按目标格的当前 ψ_bar 中心化；旧历史先读，当前预更新统计后写。

四臂的 batch、current pair IDs、α/λ、网络、训练预算、读出和选点匹配；每预测器支持、事件频率、状态数、混合人口不同。Native 比较直接决定哪种实际组织方式更有效，下面的受控比较区分这些差异的来源。

### 10.2 异质性报告

每格分别输出 Train/Validation 支持、正例率、Clean＋EMA 基线 AUC/LL、历史事件与真实年龄、prequential 增量、β 阶段差、更新剂量和 selected AUC/LL。分析共享参数上哪个源格影响了哪个接收格，以及这种方向在 selected 之前如何变化。域规模、基率、有效支持和基线表现分别描述，不把少样本域当作困难域。

## 11. H10–H13：共同支持、时间与状态容量

这四臂回答“每目标预测器的支持和状态数相同时，允许混合哪些来源格会改变 selected 表现”。每个目标格始终有一个预测器，共六个；GLOBAL/DOMAIN/TASK 表示来源池。它们是 source-pool 受控算法，不能冒充 H01–H03 的单一共享斜率。

### 11.1 完全确定的路由

只在 **all-six-valid** 的共同历史事件上推进全部历史状态。普通训练和当前 CCT loss 每步照常；未达到共同事件条件时读取旧历史。四臂相同 K、beta_h、rho_ridge、当前 M=256 配对、当前 loss 和 λ。

每个共同事件：

1. 每来源格从当前 256 个 pair 位置按专用确定性 RNG 无放回取 252 个，形成六个 bank。位置无放回，row pair 仍可因原始采样重复。
2. 每来源 bank 使用同一确定性 permutation 排列；四臂复用 bank 与 permutation，按目标格 domain-major 顺序等分。
3. 按表路由；每目标预测器恰好收到 252 个位置，每来源恰好提供 252 个，总计 1,512。
4. 每目标对收到位置计算四矩事件均值，再执行相同递推、偏差修正与先读后写。来源和目标格仅控制路由，不添加到 label-free 输入投影。

| 实验 | 每来源分给哪些目标 | 分块 | 每目标历史位置 | 状态数 |
|---|---|---:|---:|---:|
| H10 CELL_POOL | 自己 | 1×252 | 252 | 6 |
| H11 GLOBAL_POOL | 六个目标格 | 6×42 | 252 | 6 |
| H12 DOMAIN_POOL | 同域两个任务 | 2×126 | 252 | 6 |
| H13 TASK_POOL | 同任务三个域 | 3×84 | 252 | 6 |

历史总预算、来源总曝光、共同 clock、每目标位置数、K 和状态数严格匹配。来源组成、重复 endpoint 结构、拟合误差与 ridge 有效自由度仍随路由变化，如实记录。“六个状态同 K”表示参数化容量一致，有效统计容量依赖 C。

H10 的 M_history=252、共同 clock 是独立版本；原始 cell CCT 保留 M_history=256 和格自有 clock。H11 的六个 global-pool 斜率来自不同分块，一般不相同，报告时不称“一个共享 global 模型”。

### 11.2 结果解释

- Native cell 优于粗粒度，受控 CELL_POOL 也优于对应来源混合：支持来源混合损害目标格关联的解释，再用 selected 和真实更新判断 MDMT 价值。
- Native 优势在受控版消失，支持/年龄差明显：优先采用有效的支持或时钟配置，收窄条件化独立价值主张。
- Native global/domain/task 更好且六格与成本更优：接受简化历史组织。
- 细粒度只改善拟合/稳定性而 selected 不提高：保留统计观察，按端点与成本选择方法。

## 12. H20：格内关联和格间均值

相同历史核下，原始 pooled 协方差精确分解。此节 ν_c 为历史来源格的混合质量，与当前 loss 格权重 ω_c、未归一自然质量 π_c 分开：

$$
C_{\rm pool}=\sum_c\nu_c C_c+
\operatorname{Cov}_{c,\nu}(\mu_{\psi,c}),
$$

$$
b_{\rm pool}^{\rm cross}=\sum_c\nu_c b_c^{\rm cross}+
\operatorname{Cov}_{c,\nu}(\mu_{\psi,c},\mu_{p,c}).
$$

b_c^cross 是交叉协方差，岭斜率记为 β_c。此处对每个目标预测器分别分解其来源格历史；当前应用时去掉 a 的均值，不会去掉旧 pooled 拟合中的 between-cell 项。

### 12.1 启动规则

当 native 中冻结的最优非格粒度与 cell 的 selected EMA 五 seed 平均差绝对值至少 .001、至少 4/5 同方向，或拟声称“MDMT 条件化有独立价值”时启动。按满足条件的已定数据范围完成五 seed，比较 H11 GLOBAL_POOL 与相同 bank、permutation、来源分块的 H20 GLOBAL_POOL_WITHIN；不自动增加 domain/task 中心化网格。

### 12.2 相同历史核的实现

对 H11 的每个目标预测器 r，保留六个来源格 c 的质量与四矩侧记账。每次共同 all-six-valid 事件，其每个来源子块恰为 42 个 pair 位置；各来源按同 beta_h、共同 clock 更新，以 1/6 质量组合。H11 使用 pooled 原始四矩，H20 使用相同来源子块的 within-source-cell 协方差与交叉协方差。二者都先读取旧矩再写当前观察。若实现通用带缺席的侧记账，所有来源仍按共同事件衰减，缺席只衰减，读时用实际质量归一；本注册 H11/H20 路由没有缺席的来源块。不能把原生 cell 自有 clock 的矩代入。

H20 解：

$$
\beta_{r,\rm within}=
\left(\sum_c\nu_c C_c+\rho_{\rm ridge}I\right)^{-1}
\sum_c\nu_c b_c^{\rm cross}.
$$

上式对六个目标预测器分别计算，C_c/b_c/ν_c 均指该预测器自己的来源历史，本注册路由 ν_c=1/6。当前系数、PAIR、loss 聚合、α/λ 和 Adam 不变。输出 within/between trace、cross norm、预测、实际剂量和 selected 差。H20 的来源侧矩比 H11 六份 pooled 矩多，仍输出六个 K 维斜率；额外状态字节与时间独立报告，不能声称总存储容量完全相同。

若 H20 复制 H10 cell-pool 优势，来源格中心化足以解释所测差异，最终按 H20/H11/H10 的 selected 和成本选择完整版本；若 H10 对 H20 仍有稳定 selected 增量，并出现超出半样本估计波动的目标格关联差，则支持保留格专有斜率。其余情况按 selected 和成本选择，不追加没有决策用途的诊断网格。H20 的六预测器结果不能替代尚未训练的一份原生 global-within 斜率算法。

## 13. 自然质量及其他机制对照

### 13.1 自然质量聚合

本轮主自然质量版本冻结为：

$$
\omega_c=\frac{n_c}{\sum_{c'\in C_t}n_{c'}}.
$$

M09 CCT_NAT 与 M10 PAIR_NAT 对 PAIR/CCT 同时用此权重，辅助总质量保持 1。另记录未归一 π_c=n_c/(T B) 与 Z=Σ_valid π_c 描述有效自然人口，不另训 π 版本。等权和自然质量各自比较其匹配 PAIR，区分基础监督权重变化和历史增量。

每格报告名义辅助质量、正负 unique support、endpoint 曝光、PAIR/CCT 梯度及 Adam 剂量。a 的 signed 和为零不意味着正负 endpoint 或各格的参数影响相同。

### 13.2 重放和软目标

重放按 CCT 有效事件年龄核抽旧事件，再在旧事件 pair 内均匀抽样；保存 event ID、row pair、旧 global_step、实际年龄、pair allowance、重复曝光。旧样本用当前参数计算 logistic PAIR，当前 BCE/PAIR 背景保持匹配。

软目标由同一历史模型 μ_p、μ_ψ、斜率重建 clip[0,1] 概率并 detach。当前 pair、历史资格、年龄/支持、当前背景与 CCT 对齐；额外 margin 导数 p_current−target 与 λa 的分布、norm、Adam 位移单独报告。

两者报告 current/historical pair 各自预算、调参候选数、实际 forward/backward、时间和存储。相同 λ 数字不自动匹配真实剂量；按 05 的同等调参预算与冻结剂量控制执行，同时保留未校正原始结果。

### 13.3 当前、shuffle、方向和简单正则化

当前拟合/当前置信度使用相同 pairs，所构造系数完全 detach。格内 shuffle 保留 a 分布、符号数和均值，实际 Jᵀa norm 必报。p/q 协方差等价版本只核验斜率、a、梯度、Adam、EMA、预测，不作为独立算法对比。

Signed、反向、非负权重、centered-margin 方差正则化按 02/04/05 的定义和剂量执行。结论分别回答“关联信息有价值”“signed 用法有价值”“简单正则化已经足够”，每种判断引用对应 selected 对照。

## 14. Gaussian、CCT 与 EMA 的交互

对冻结组合，每 seed 计算：

$$
I_{G,H}^{(r)}
=[AUC(G+H,r)-AUC(G,r)]
-[AUC(H,r)-AUC(Clean,r)].
$$

r 分 Online/EMA；每项为各自独立 selected，LL 同式独立报告。EMA 是同轨迹不同读出的交互，没有反馈 optimizer；不能称其改变训练梯度。

默认以干净输入定义 ψ/m/p/history，并复用冻结 Gaussian 噪声键。增强 margin 的具名对照仍使用原始 label-free ψ，明确其拟合“增强置信度—原始输入差异”关联；噪声后的 learned embedding 不成为固定历史坐标。

Selected、到 selected 前的共同前缀、固定 epoch 的交互分表。组合超过两单法并满足六格保护时保留；只在末期更好而 selected 无增量时，选择 selected 更好的构成。

## 15. 机制证据与 selected 决策

### 15.1 固定汇总窗口

每 seed/arm/readout 保存 selected epoch/update。机制汇总采用：

- 自己的 E1→selected：形成所选模型的过程。
- 两臂共同前缀 E1→min(e_selected,arm,e_selected,control)：相同观察长度。
- 预定 E1–5/E1–10；selected 不晚于窗口结束时，标记该窗口不是前瞻预测。
- E31–50：独立描述晚期稳定性和减损。

汇总历史 R2、a RMS、反转、g_H/g_BCE、δu norm、各格年龄及翻转/纠正净变化。每 seed 最终一行，与该 seed selected ΔAUC/ΔLL、最差格差、selected epoch 并列。以固定消融和同状态干预作因果依据，相关图作解释；不增加复杂“未来收益选择器”。

### 15.2 结果到算法选择

| 完整结果与诊断 | 当前结论 | 下一步 |
|---|---|---|
| CCT 同时胜匹配 PAIR、Clean＋EMA，历史对当前/随机有增量 | 完整版本和历史关联有效 | 组织方式、组合和发表模型验证 |
| α=0 更好，PAIR 底座负增量 | 普通 PAIR 不适合最优构成 | 最终可去掉 PAIR，原始完整结果保留 |
| 历史预测有效，signed 弱，非负或软目标提高 selected | 信息可用，传输形式决定收益 | 冻结独立传输修订 |
| 当前置信度/简单正则化复制收益 | 简单作用足以解释当前优势 | 简化或收窄历史独立性主张 |
| 细粒度拟合更好、selected 不优，粗粒度更省 | 拟合改善未形成方法收益 | 选粗粒度 |
| Macro 正而某格低于 −.001 | 收益伴随具体格代价 | 报告 tradeoff，按已注册自然质量/方向对照选择修订 |
| 只有早期/末期正而 selected 无增量 | 加速或后段减损成立 | 保留阶段结论，完整方法按 selected 处置 |
| 梯度/预测更稳定但所有强参照 selected 无增量 | 指标改善未形成算法收益 | 完成报告，不扩大无目标网格 |
| 未过 +.002/.001、五 seed 小幅正且成本有优势 | 保留有范围的积极信号 | 按 08 标候选状态，不改门或归零 |

阈值的比较对象、均值/六格保护与 Test 冻结以 08 为唯一裁定口径。机制分析不新增“必须显著”“必须 5/5 正向”或所有指标同时改善的硬门。

## 16. 输出与验收

| 输出 | 内容 |
|---|---|
| diagnostics/step_summary.jsonl | run/seed/epoch/step/cell、先读后写、支持/年龄、预测平方和、a/d、loss、solve |
| diagnostics/gradient_components.parquet | anchor/prestate hash、component/group、norm/cosine、实际 α/λ/ω，另列未归一 π/Z |
| diagnostics/adam_shadow.parquet | branch、source/receiver、参数组、None mask/step、u/δu、EMA、ON parity |
| diagnostics/pair_effects.parquet | probe/pair key、置信度箱、a/d、J_train·δu、实际 logit/margin、翻转/纠正 |
| diagnostics/history_organization.parquet | native/controlled、bank/路由、来源/目标支持、clock/年龄、状态数/有效 df、within/between |
| analysis/mechanism_selected.csv | 每 seed selected 及自己/共同前缀机制、匹配对照差 |
| analysis/mechanism_decisions.json | 问题、证据层次、实验 ID、结论、适用范围、下一步 |
| MECHANISM_REPORT.md | 先 selected、再前期机制、最后共同轮次；给出算法选择和成本 |

主图为 selected 配对差/六格保护、标出 selected 的训练曲线、前期预测/反转/更新剂量、来源×接收格实际影响、四粒度 selected–成本对照。完整分箱和匹配审计放附录。

验收：

- 诊断开/关的工程 smoke 不改变相同身份下的真实模型、Adam、EMA、history、loader、RNG 轨迹。
- Prequential 在写当前历史前完成，数据权限遵循 03/08。
- 原生 ON 重放一致；None/零、WD 一次、私有 step、EMA 次数正确。
- 参数组互斥覆盖、域 embedding 行切片正确、gate detach 保留；P05 同时包含 T0/T1 和所有 DT。
- H10–H13 每事件来源/目标各 252、总 1,512，bank/permutation/clock 一致。
- 机制结论与 selected 性能结论分别引用对应证据；最终取舍有五 seed selected 对照。
- 诊断 GPU 秒、额外 forward/backward、clone、峰值内存、序列化独立计量。无效锚点记录具体原因，不当作科学负结果。


