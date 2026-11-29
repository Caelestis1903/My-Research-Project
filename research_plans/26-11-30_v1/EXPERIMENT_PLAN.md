# EXPERIMENT_PLAN｜四方向完整实验路线

**计划版本：26-11-30_v1**  
**状态：PLAN_READY_FOR_IMPLEMENTATION_REVIEW**  
**执行原则：完整识别竞争机制，不以最短验证替代可信结论。**

本方案包含机制诊断、算法候选、简单替代、消融、跨阶段/跨数据验证和条件组合实验。实验数量较多，但每个实验块均绑定明确研究主张；已完成且身份可核验的历史结果直接复用，不重复训练。

---

## 1. 研究主张与实验映射

| Claim | 研究内容 | 必需证据 | 实验块 |
|---|---|---|---|
| C-A1 | 预测敏感子空间比人工参数组更直接地定位随机残差影响 | margin Jacobian 子空间、投影残差、子空间稳定性 | A1 |
| C-A2 | 逐坐标方差不足的原因可区分为联合方向、非高斯边际或预测敏感坐标估计误差 | 独立边际/联合残差 × Gaussian/empirical 比较 | A2 |
| C-A3 | Adam 状态匹配不保证预测函数响应匹配 | 同一真实 Adam 状态下的 shadow update、精确前向与线性响应 | A3 |
| C-B1 | 跨任务符号耦合在保持边际与条件期望时改变共享梯度交叉协方差 | κ 矩阵、任务梯度交叉项、预测敏感响应 | B0 |
| C-B2 | 跨任务耦合的结构收益不能由全局更新幅度匹配解释 | full training + update-RMS matched control | B1 |
| C-C1 | Adam 预步状态和预测敏感度共同决定残差的有效更新预算 | 精确 Adam 局部导数、状态校准、独立残差校准 | C0 |
| C-C2 | 预测敏感预算分配优于简单尺度或随机权重分配 | aligned / inverse / shuffled / scalar controls | C1 |
| C-D1 | 预测敏感残差存在超出独立符号零假设的时间持续性 | 连续 Train windows、conditional null、shuffle | D0 |
| C-D2 | 时间过滤带来超出 Adam 一阶矩和固定 EMA 的独立排序收益 | 条件触发的 projected history training | D1 |
| C-BC | B 与 C 的增益互补而非冗余 | 2×2 factorial interaction | BC |

A 是必须完成的机制诊断；B、C 分别是算法候选；D 的算法训练由 D0 触发；B×C 由两者独立晋级触发。不得将未触发阶段记为实验失败。

---

## 2. P0：仓库、来源和实验身份审计（MUST-RUN）

### 2.1 任务

1. 核实当前 main 的 `01_AI_EXPERIMENT_INDEX.md`、`02_AI_EXPERIMENT_DETAILS.md` 和必要的 `03_EXPERIMENT_RESULTS.md`。
2. 核实 26-11-29 分支的 RV-GNSA 报告、review、decision、anchor 表、design specification、源代码和归档 manifest。
3. 检查是否存在晚于 26-11-29 的相关分支、提交或已完成实验；不得假设 26-11-29 是最新状态。
4. 核实 EXP075、EXP074、EXP070/071、EXP083 的配置、源码身份、数据 split、Train row IDs、seed、selected epoch、online/EMA 状态和 Test 访问状态。
5. 验证 RV-GNSA 20 个锚点、S1/S2 状态和 `TARGET_REQUIRES_REGISTERED_GROUP_MAPPING` 的原始含义。
6. 检查可合法复用的 E10/E50 模型参数、Adam m/v/step、EMA、batch ID/order、RNG 和源码包。不得把重建状态或重新初始化 optimizer 冒充历史真实状态。
7. 检查 M3oE fixed1 的参数总量、活跃参数 mask、None-gradient 语义、共享/任务参数实际路径、Adam 实现、EMA 更新顺序和视图 loss reduction。

### 2.2 必须交付

- `SOURCE_AND_BRANCH_AUDIT.md`
- `REUSE_LEDGER.csv`
- `DATA_IDENTITY_AUDIT.json`
- `PARAMETER_LAYOUT.json`
- `COMPUTE_AND_STORAGE_ESTIMATE.md`

### 2.3 通过条件

来源、数据、训练状态和代码闭包可以逐项追溯；任何缺失项必须明确降级其可支持的结论。P0 不访问 Validation/Test 数组，不运行训练。

---

## 3. P1：A｜Prediction-sensitive Gradient Residual Geometry（MUST-RUN）

### 3.1 A0：复现现有 RV-GNSA 结论

**问题：** 新实现是否正确复用 RV-GNSA 的固定状态和统计定义？

- 复用合法 E10/E50 历史状态、S1/S2 已完成结果和原始随机键。
- 不重算全局、参数组、逐坐标 Gaussian 的完整矩阵；仅做必要的数值复核和新实现的回归测试。
- 重新验证 S1 条件均值兼容、S2 三层 Gaussian 控制拒绝、坐标控制函数响应缺口和 pair-flip 匹配结果。
- 保留所有 20 锚点的逐锚点身份与不确定性，不把 120 个单元当作独立 seed。

**输出：** `A0_REPLAY_CONSISTENCY.json`、`A0_REPLAY_DIFF.md`。

### 3.2 A1：预测敏感子空间建立与稳定性

**问题：** 预测 margin 的参数梯度能否直接定位 RV-GNSA 读出差异对应的参数方向，而无需人工参数组映射？

**状态与数据：**
- 两数据集、seeds 2022–2026、E10/E50 合法状态。
- 所有构造和读出只使用 Train。
- 每个域任务单元独立建立固定正负样本对面板；每格默认 256 对，正负样本来自同一域任务 Train 人口，按确定性 hash 抽样。
- 梯度计算面板与函数读出面板严格不重合；读出面板每格默认 1,024 对。
- 使用至少两个独立 Train panel 评估 basis 稳定性；panel 不作为额外统计 seed。

**计算：**
1. 对每个 pair 计算 logit margin (M=z(x^+)-z(x^-))。
2. 用 VJP 得到 `j = grad(M, theta)`，保留六格独立结构。
3. 使用 row-Gram `G=J J^T` 和 randomized eigensolver/SVD 构造参数子空间基，不创建完整 (P\times P) 协方差。
4. 预注册秩 `r ∈ {8,16,32,64}`；若参数量/内存不允许，保留可执行的最大秩并记录资源依据，不得静默缩减。
5. 计算六格等权总体 basis 与 cell-specific basis；cell-specific 结果用于诊断，主比较采用六格等权 basis，避免高人口格支配。
6. 用独立 panel 计算 principal angles、投影能量和跨 panel 稳定性。
7. 用随机正交子空间、按参数数目匹配的随机投影作为 null control。

**主要读出：**
- `||U_c^T epsilon||^2` 与总残差能量之比；
- 投影残差协方差谱；
- E10/E50 basis 主角度；
- 两个独立 Train panel 的 basis 稳定性；
- 六格与共享/任务参数的投影分布；
- 参数组仅作描述性对照，不承担预测映射职责。

**输出：** `A1_MARGIN_JACOBIAN_SUMMARY.csv`、`A1_BASIS_STABILITY.csv`、`A1_PROJECTION_ENERGY.csv`、basis metadata 和可复现 hash。

### 3.3 A2：联合方向与非高斯边际的正交区分

**问题：** 在逐坐标方差已匹配的前提下，函数响应缺口来自坐标间联合方向，还是非高斯边际？

**Monte Carlo 设计：**
- 每个合法锚点至少 512 个 IID2 residual draws；分成独立 fit/reference 两半，各 256。若关键估计不确定性仍过大，按冻结顺序增加到 1,024 draws；不得因结果方向不合预期而额外采样。
- fit draws 只拟合控制分布；reference draws 只评价控制，严禁同一 draw 同时拟合和评价。
- 对预测敏感子空间系数、六格 projection readouts、每个参数张量的 hash-selected coordinate sketches 分开存储。
- 不将参数坐标数量当作独立样本。

**对照矩阵：**

| ID | 边际分布 | 坐标/方向依赖 | 作用 |
|---|---|---|---|
| A2-GD | Gaussian | 逐坐标独立、匹配对角方差 | 已有 S2 结果复用，作基准 |
| A2-GLR | Gaussian | 预测敏感低秩相关 + 对角残差 | 单独检验联合方向 |
| A2-ED | 经验边际 | 各投影坐标独立重采样 | 单独检验非高斯边际 |
| A2-EJ | 经验边际/联合系数 | 预测敏感子空间内联合残差重采样 | 检验联合分布信息 |
| A2-RND | 与 A2-GLR 相同秩和谱预算 | 随机子空间 | 排除任意低秩结构均可解释 |
| A2-SHUFFLE | 保留经验系数边际 | 对投影坐标独立 shuffle | 区分边际与依赖 |

A2-GLR 的秩采用 `8/16/32/64`。A2-EJ 必须在 fit/reference 之间严格隔离。若全参数经验残差向量存储超过资源预算，采用 Train-only 的投影系数和分块参数张量 sketch；报告中必须准确命名为“投影/分块联合经验重采样”，不能声称完整全参数联合分布已被恢复。

**输出响应：**
- Adam shadow update 的 RMS、cosine、逐坐标矩变化；
- 六格 logit/probability RMS；
- pairwise margin change 的均值、方差、分位数；
- pair-flip rate；
- 预测敏感投影响应；
- fit 与 reference 的分布拟合误差和 Monte Carlo uncertainty。

**成功解释：**
- A2-GLR 优于 A2-GD，且 A2-RND 无法复现：支持预测敏感联合方向贡献。
- A2-ED 优于 A2-GD，A2-EJ 无明显额外收益：支持非高斯边际贡献。
- A2-EJ 优于 A2-ED：支持预测敏感子空间内的依赖结构。
- 所有结构均不能复现：保留“逐坐标 Gaussian 不充分”的经验事实，但不把原因归为联合方向/边际；转向 A3 状态映射及更精细的敏感坐标误差诊断。

### 3.4 A3：Adam 更新与预测函数响应映射

**问题：** 哪些更新统计匹配后，预测函数响应仍不匹配？差异是否来自 Adam 非线性还是模型函数映射？

对每个锚点，在同一真实 ((\theta,m,v,k)) 状态和同一梯度基准上执行 shadow update：

1. EVEN 梯度基准；
2. IID2 真实 residual；
3. A2 各候选噪声控制；
4. 使用相同预步状态的 shadow Adam；
5. 记录 `Δtheta`、`Δm`、`Δv`；
6. 对更新后 shadow model 运行固定 Train readout；
7. 比较精确 forward 与 `J Δtheta` 的线性预测。

必须区分：
- Adam moment point estimates；
- 实际参数更新向量；
- 预测 logit/probability；
- margin 变化；
- pair-flip。

加入两类控制：
- **Update-RMS control：** 只匹配 Adam 更新 RMS，不匹配方向/联合结构。
- **Function-linearization control：** 比较 (J\Delta\theta) 与真实前向变化，量化线性近似误差。

若更新 RMS 匹配即可复现函数响应，A 的结构性解释降级为幅度/状态作用；若线性预测失败但真实 forward 差异仍在，需定位高阶模型函数映射，不可把该差异错误归因于梯度协方差。

### 3.5 A4：跨状态、批次和读出稳健性

**问题：** A 的发现是否仅存在于一个历史批次/单个 checkpoint？

- E10、E50 为必需状态；E30 仅在完整来源中存在可验证合法状态时加入。
- 每个锚点使用至少 4 个独立 Train batch pair；每个 batch pair 的梯度 batch 与函数读出 batch 分离。
- 保持每个 seed 的模型/Adam 状态不变，batch 变化作为同一 seed 内条件复现，不增加统计样本数。
- 对 basis 采用固定 panel 与独立 panel 两种方式，避免在同一批 pair 上拟合和评价。
- 逐 seed 汇总后跨五 seed 配对比较。

**P1 完成条件：** 六格映射合法；预测敏感基可复现；联合/边际/幅度解释的竞争结果明确；对未解释部分给出边界。A 机制诊断不得以 AUC 为唯一通过标准。

---

## 4. P2：B｜Cross-task Coupled Random-view Augmentation

### 4.1 B0：固定状态完整 κ 诊断（MUST-RUN）

**问题：** 保持每任务边际符号分布不变，跨任务符号耦合是否真正改变共享梯度交叉协方差和预测敏感更新？

- 复用与 A 相同的 E10/E50 合法状态、Train batch、Adam state。
- `κ ∈ {-1,-0.5,0,0.5,1}`。
- 每个任务每个 replica 的符号边际为均匀 Rademacher；跨 replica 独立；跨 row 独立；任务间相关仅由注册 κ 产生。
- 每个锚点每个 κ 使用至少 256 draws，拟合和确认流分开。
- 验证条件均值兼容、任务边际分布相同、loss reduction/样本支持/总权重不变。
- 分别估计 (Cov(g_0,g_1))、共享参数梯度协方差、Adam update response、A 的预测敏感投影响应和六格 margin readout。
- 对 κ 与实测 cross-covariance 的关系作图，不假定线性或单调。

**额外对照：**
- IID2 κ=0；
- AXIS-EVEN 作为确定性条件期望参照；
- random sign pairing null（保留符号边际但随机置换 task pairing）；
- update-RMS matched IID2 shadow control。

**B0 决策：** 若符号相关变化未产生可复现的共享梯度交叉项，检查实现/梯度路径后关闭 B 的算法训练；若交叉项成立但预测敏感响应没有变化，B 保留为梯度统计现象，不晋级排序算法；若两者均成立，进入 B1。

### 4.2 B1：完整五级耦合训练（MUST-RUN if B0 actionable）

**训练矩阵：**

| 臂 | κ | 作用 |
|---|---:|---|
| B-1 | -1.0 | 完全反向耦合边界 |
| B-05 | -0.5 | 中等负相关 |
| B0 | 0.0 | 原 IID2 |
| B+05 | +0.5 | 中等正相关 |
| B+1 | +1.0 | 完全同向耦合边界 |

- 两数据集 × seeds 2022–2026 × 50 epochs。
- B0 如能证明与 EXP075 IID2 的源代码、配置、数据、随机键和训练轨迹完全一致，直接复用；否则重新训练并说明不一致原因。
- 所有臂固定 EMA，online 与 EMA 独立选点。
- 每个 κ 训练时记录任务符号相关实测值、任务梯度交叉项、共享更新、Adam moments、六格验证指标和成本。
- κ 全范围是预先定义的可行相关区间覆盖，不允许依据 Validation 结果再扩展密集扫描。

**B1 幅度匹配补充臂：**
- 在 B0 阶段仅依据 Train-only 机制诊断，预先选择每数据集至多一个最有信息量的非零 κ。
- 对该 κ 增加 `IID2 + scalar residual scale` 控制。scale 由独立 Train calibration draws 确定，使其 Adam update RMS 与对应耦合臂匹配；scale 不得依赖当前训练 batch 的当前随机符号。
- 此对照回答耦合结构是否超出总更新能量变化。若两数据集选中不同 κ，必须明确其不构成统一跨数据集的单一固定算法。

**B1 成功条件：**
- 训练目标、每任务边际、条件均值和自然支持保持；
- 交叉协方差和预测敏感响应与 B0 诊断方向一致；
- selected fixed-EMA Macro AUC 达到新机制准入门，六格保护线通过；
- 相对 update-RMS matched control 仍有独立收益；
- 两数据集方向一致，或明确将贡献限定在成立的数据集条件。

### 4.3 B2：结构消融与稳健性（MUST-RUN if any B1 candidate qualifies）

- 去除任务耦合，回到 κ=0；
- 使用同一 κ 但打乱 task pairing；
- 保留耦合但打乱输入行对应关系（仅在不改变每任务边际/支持的实现下）；
- 比较早、中、晚期固定轮次响应和 selected endpoint；
- 检查不同六格的损益分布，不能只报告 Macro。

---

## 5. P3：C｜Adam-conditioned Prediction-sensitive Update Modulation

### 5.1 C0：真实 Adam 状态映射诊断（MUST-RUN）

**问题：** 当前 Adam 状态与预测敏感度的乘积，是否提供超出梯度范数/更新 RMS 的可用信息？

- 复用 A 的预测敏感 basis/score。
- 使用真实 E10/E50 optimizer state，必要时加入可核验 E30。
- 对每个活跃参数坐标计算或通过自动微分验证一步 Adam update 对数据梯度的导数 (D_{t,i})。
- 验证 analytic derivative 与有限差分/自动微分在随机 hash-selected coordinates 上一致。
- 计算 (S_i)、(D_{t,i})、(R_{t,i}=S_iD_{t,i}) 的分布和跨状态变化。
- 对真实 IID2 residual draws，比较未调节、aligned、inverse-aligned、shuffled weights 的预期 Adam update energy 和预测敏感响应。
- 校准 draws 与评估 draws 完全分离。

**C0 重点替代解释：**
- (D_t) 与 (S) 的作用是否可以被 global scalar scale 解释？
- 敏感度权重是否只是某些参数张量的隐式放大？
- 权重是否集中于极少数坐标导致不稳定？
- Adam 的 coupled weight decay、None gradients、lazy state、bias correction 是否被精确处理？

### 5.2 C1：正式算法矩阵（MUST-RUN if C0 shows actionable state-conditioned structure）

**统一计算规则：**
- 每一步在同一预步参数状态和同一 Train batch 上计算 g_EVEN 与当前 IID2 g_IID2，得到 (epsilon = g_IID2 - g_EVEN)。
- (A_t) 由预步 Adam state 与 Train-only prediction sensitivity 决定。
- (lambda_t) 从独立 calibration residual draws 估计，使线性化 Adam update energy 匹配原始 IID2；禁止使用当前 batch 当前 residual 决定 (lambda_t)。
- 训练实际使用 (g_eff = g_EVEN + lambda_t * A_t * epsilon)，再由 canonical Adam 更新；所有 Adam state 正常递推。
- 在 epoch 1 之前用初始化参数和独立 Train panel 完成首次校准；之后每 5 epochs 更新一次，使用确定性 Train calibration panel；刷新频率在所有 C 臂固定。
- 如果实现证明每步计算双梯度不可行，必须量化其成本并提出保留条件期望/零均值语义的等价实现供复核；不得直接用未经验证的近似替换。

**训练臂：**

| 臂 | 权重 | 解释 |
|---|---|---|
| C0 | (A=I,lambda=1) | 原始 IID2 |
| C+ | (A^{(+)}) | 将残差预算分配到高 (S_iD_i) 坐标 |
| C- | (A^{(-)}) | 降低高 (S_iD_i) 坐标的残差预算 |
| C-shuffle | 每个参数 tensor 内置换 (A^{(+)}) 权重 | 保留权重分布，破坏预测敏感坐标对齐 |
| C-scalar | (A=I)，只用独立 calibration 的 (lambda_t) | 只匹配预期更新能量，不重新分配坐标预算 |

- 两数据集 × seeds 2022–2026 × 50 epochs。
- C0 精确复用 EXP075 IID2 轨迹或重新训练；身份核验规则同 B0。
- 每个臂都使用固定 EMA。
- 训练时每 5 epochs 记录 sensitivity weights、λ、线性化/实际 update RMS、六格响应和校准误差。

**C1 成功条件：**
- C+ 或 C- 在 selected fixed-EMA Macro AUC 上达到新机制门槛；
- 相对 C-scalar 仍有增量，且六格保护通过；
- C-shuffle 不能复现同等收益；
- 实际 Adam update 与校准预期一致，且不是单纯学习率/WD 变化；
- 预测敏感响应方向与训练结果相符。

### 5.3 C2：组件与频率消融（MUST-RUN if C1 qualifies）

- 去掉 Adam state，只保留 prediction sensitivity；
- 去掉 prediction sensitivity，只保留 Adam local derivative；
- 每 epoch 更新一次与每 5 epochs 更新一次对照（仅当主方法通过且更新成本有实质影响时）；
- 不做无边界 α、clip、学习率、beta 或 EMA 系数扫描；
- 固定同一训练预算和校准数据量。

---

## 6. P4：D｜Prediction-aligned Temporal Residual Filtering

### 6.1 D0：连续训练时间依赖诊断（MUST-RUN）

**问题：** 在 IID2 的独立随机符号机制下，预测敏感残差是否存在超出条件独立零假设的可过滤持续性？

**采样窗口：**
- 使用两数据集、五 seed 的 IID2 正式训练路径或同源精确重放。
- 在训练早期、中期、晚期各捕获一个连续 32-step 窗口；建议窗口起点为 epoch 10、30、49 附近，按实际每 epoch step 数和尾批调整，保证真实连续 32 次 optimizer updates。
- MovieLens 每 epoch step 少于 32，窗口自然跨 epoch；禁止人为把 epoch 边界当作断点。
- 每步在更新前读取同一 θ、batch 和 Adam state，计算 source IID2 梯度及对应 EVEN 梯度，得到 residual；随后仅使用 source IID2 梯度执行原训练更新。
- EVEN 诊断使用私有 RNG，诊断前后恢复/校验源 RNG；额外 backward 不得改变 source trajectory。
- 固定窗口起点的预测敏感 basis 用于整个窗口，窗口末再计算新 basis 作为漂移诊断。

**时间统计：**
- 投影残差 (a_t = U.T @ epsilon_t) 的 lag 1–16 autocorrelation/cross-correlation；
- 残差 norm、direction cosine、sign agreement；
- 与 Adam first-moment innovation 的相关；
- 与预测 margin 响应 (J @ delta_theta) 的相关；
- 每个六格分别统计；
- 对照：independent-sign conditional null、时间 shuffle、循环移位、幅度保留的随机方向、原始参数空间 residual。
- 对训练阶段变化、batch 差异和 residual variance 漂移做分层/标准化，避免把异方差当作方向持续性。

**零假设：** IID2 随机符号按源 key 独立采样。若在控制 state/batch/阶段后没有稳定的 signed temporal dependence，则 D 的历史过滤没有经验前提。残差幅度随训练阶段变化不等于 signed residual persistence。

**D0 触发条件：**
- 观察到的预测敏感投影滞后统计超出同一窗口的 conditional independent-sign null 95% 区间；
- 该现象在至少一个数据集的 5 seeds 中具有可复现方向，且不能由残差 norm/阶段漂移解释；
- 与 prediction margin response 或 Adam moment innovation 存在对应关系。
- 若只有 norm autocorrelation 而无 signed direction/prediction response，不能触发 D1。

### 6.2 D1：条件历史过滤训练（仅 D0 通过时）

**训练臂：**

| 臂 | 机制 |
|---|---|
| D0 | 原始 IID2 + Adam + fixed EMA |
| D-proj-instant | 当前预测敏感投影 residual，不保留额外历史 |
| D-proj-EMA | 对预测敏感投影 residual 做 EMA filter |
| D-proj-shuffle | 对历史投影 residual 时间顺序 shuffle |
| D-random-subspace | 相同维数随机子空间过滤 |
| D-update-matched | 对照 D-proj-EMA 的独立 update-RMS matched baseline |

历史过滤：
[
h_t = gamma * P_t * h_(t-1) + (1-gamma) * P_t * epsilon_t
]
[
g_{eff,t}=g_{EVEN,t}+c h_t
]

- P_t 由 Train-only margin panel 构造，epoch 1 前初始化，之后每 5 epochs 刷新；刷新时先将旧 h 投影到新 P_t，避免保留已离开当前敏感子空间的历史分量。
- gamma 由 D0 的预测敏感投影自相关估计 integrated autocorrelation time，再按 gamma=exp(-1/tau_int) 冻结一个值；tau_int 按预注册 lag 1–16 序列、在首个非正自相关处截断计算，不进行 gamma 扫描。
- `c` 由独立 Train calibration 使预期 Adam update energy 匹配，不依赖当前 residual。
- 所有臂仍保留同一 fixed EMA。
- D1 必须对照 EXP074 的普通 residual history 结论，证明新方法的新增信息来自预测敏感投影和 D0 时间持续性，而非重复普通动量。

若 D0 未通过，D1 记为 `NOT_TRIGGERED_BY_NO_TEMPORAL_SIGNAL`，仍提交完整 D0 报告。

---

## 7. P5：B×C 组合与交互（条件 MUST-RUN）

只有 B1 与 C1 各自至少有一个候选通过自身机制和性能准入，才触发组合。

采用 2×2 factorial：

| | C off | C on |
|---|---|---|
| B off | IID2 | C-only |
| B on | B-only | B+C |

- B-on 使用训练前冻结的唯一 κ*。
- C-on 使用训练前冻结的唯一权重策略。
- 不同时重选 κ、α、clip、EMA 或学习率。
- 比较 B、C 主效应及交互项；交互分析以配对 seed 为统计单位。
- 若 B+C 不优于最佳单组件，或出现六格损害，保留单组件，不强行组合。
- 若只有一个方向晋级，不执行 factorial。

---

## 8. P6：正式训练与性能对照

### 8.1 必须保留的内部控制

- CLEAN + fixed EMA；
- Gaussian D0 + fixed EMA；
- AXIS-EVEN + fixed EMA；
- AXIS-IID2 + fixed EMA；
- 直接父方法 + fixed EMA；
- 当前候选算法 + fixed EMA。

已完成历史轨迹只有在数据、源码、参数、优化器、随机键、训练预算和选点身份全部一致时才能复用。

### 8.2 发表基线

- MovieLens：M3oE fixed1 为当前最强发表基线。
- KuaiRand：HyperGate 为当前最强发表基线。
- AutoIFS 保留为次级发表基线。
- 复用已统一协议的有效结果；若来源身份/指标口径不同，标记不可直接配对，不能拼接成同协议比较。

### 8.3 正式指标

- 每 seed selected fixed-EMA 六格 Macro AUC；
- 同一轮 Macro LogLoss；
- 六格 AUC/LL；
- online 独立 selected 作为辅助；
- E10/E30/E50 common epoch 作为训练过程解释；
- Traffic、Pooled、per-domain、per-task 仅辅助，不替代 Macro 主终点。

---

## 9. 统计与结果解释

- 统计单位为配对训练 seed，n=5。
- 任何 batch、MC draw、参数坐标、pair、epoch 都不是独立训练 seed。
- 所有候选方法报告五个 seed 的原始配对差、均值、SD、95% paired t interval、正/负 seed 数。
- 方向数和格数用于描述，不用于扩大样本量。
- 对 B/C 多候选主比较预先冻结 family：B 各 κ 与 IID2 父方法；C 各候选与 IID2 及 scalar-only。报告所有臂，不只报告最优臂；显著性补充使用 Holm family-wise adjustment，不能以未校正 p 值选择方法。
- 对不同数据集分别裁定，不把一数据集收益抵消另一数据集的六格损害。
- 先看 selected AUC/LL，再看到达 selected 前的训练曲线，最后看辅助诊断。

---

## 10. 执行顺序、依赖与交付

| 阶段 | 优先级 | 依赖 | 结果出口 |
|---|---|---|---|
| P0 来源/数据审计 | MUST-RUN | 无 | 身份完整才进入后续 |
| P1 A 预测敏感结构 | MUST-RUN | P0 | 解释联合方向/边际/函数映射 |
| P2 B 固定状态耦合 | MUST-RUN | P0、A1 可并行 | 决定 B1 是否 actionable |
| P3 C Adam 状态诊断 | MUST-RUN | P0、A1 | 决定 C1 是否 actionable |
| P4 D 连续时间诊断 | MUST-RUN | P0、A1 basis | 决定 D1 是否触发 |
| P5 B 完整训练 | CONDITIONAL | B0 | 验证 B 的算法贡献 |
| P6 C 完整训练 | CONDITIONAL | C0 | 验证 C 的算法贡献 |
| P7 D 完整训练 | CONDITIONAL | D0 | 验证 D 的算法贡献 |
| P8 B×C factorial | CONDITIONAL | B、C 独立晋级 | 检查互补与交互 |
| P9 最终复核报告 | MUST-RUN | 所有已触发阶段 | 完整 Validation 结论、Test pending |

每个阶段失败后都要明确区分：
- 机制不存在；
- 机制存在但算法实现未命中；
- 算法改变函数响应但没有排序收益；
- 算法改善 AUC 但未超过强发表基线；
- 训练/数据/代码技术问题导致不可判定。

不得把后面一种结果自动写成前面一种结论。

---

## 11. 预期训练规模与预算管理

正式训练臂数取决于机制触发，但方案不采用“只跑最小实验”的原则。

- B 主矩阵：5 个 κ 水平，两数据集、五 seed；κ=0 可复用完全一致的 EXP075 IID2，否则重跑。
- B 幅度匹配：每数据集最多一个 Train-only 预选 κ，增加一个 scalar matched control。
- C 主矩阵：原始 IID2、aligned、inverse-aligned、shuffled、scalar-only，共 5 臂；原始 IID2 可复用。
- D 主矩阵：仅 D0 触发后执行 6 臂（包括原始 IID2）。
- B×C：仅 B、C 均晋级后执行 4 臂 factorial，已存在的单组件臂复用。
- 每条正式轨迹 50 epochs，seeds 2022–2026。

不提供未经硬件审计的 GPU-hour 或墙钟估计。P0 必须根据当前仓库环境、参数量、batch、VJP 次数、诊断 draws 和并发规则计算实际成本。若总成本超过当前可用资源，按阶段优先级分批执行，不得删掉关键对照或改变统计规范；先报告资源计划并等待用户对预算/调度的明确指示。

---

## 12. 停止条件

### 科学停止
- A：全部预测敏感结构控制均不能解释函数响应差异时，结束结构归因，不无限增加协方差阶数。
- B：边际保持但没有真实共享交叉项，或排序收益完全被 matched scalar control 解释时，关闭 B 算法路线。
- C：预测敏感权重不能优于 scalar-only / shuffled control，或增益仅来自更新幅度时，关闭 C 算法路线。
- D：时间统计不超出 conditional independent-sign null 时，不训练 D。
- BC：组合没有独立交互价值时，不保留组合方法。

### 性能停止
- 新机制相对基础方法的 selected fixed-EMA Macro AUC 未达到 +0.002，或六格保护线未通过：不晋级为新方法。
- 直接父方法上的改进未达到 +0.001：不宣称改进机制有效。
- 相对最强匹配发表基线未达到 +0.003：不宣称取得强方法竞争优势。
- LogLoss 独立报告，不能替代 AUC。
- 不允许因单个 seed 或单格异常而删 seed；保留所有合法轨迹并解释异质性。

### 技术停止
数据/源码/状态身份错误、轨迹 fingerprint mismatch、训练 NaN、资源 OOM、验证数据意外读取等，必须暂停对应阶段并记录，不得把技术失败计为科学 NO-GO。

---

## 13. 最终报告必须回答

1. RV-GNSA 函数响应缺口能否由预测敏感子空间结构解释？
2. 联合方向与非高斯边际各自贡献多少？
3. 预测函数线性化在当前更新尺度下是否可靠？
4. 跨任务视图耦合是否改变共享参数梯度协方差？
5. B 的性能收益是否超出更新 RMS 匹配对照？
6. C 是否真正利用了 Adam state 与 prediction sensitivity 的联合信息？
7. C 是否优于 scalar-only 和 shuffled sensitivity？
8. D 是否存在超出独立符号零假设的预测敏感时间持续性？
9. D 是否超出 EXP074 普通残差动量和固定 EMA？
10. B、C 是否互补，组合是否值得保留？
11. 哪些结论是机制事实、哪些是算法因果、哪些是 Validation 性能现象？
12. 下一阶段应保留的唯一主方法、备选方法及停止方向是什么？

最终状态必须明确记录 `VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION`，不得自行访问 Test。
