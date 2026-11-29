# CODEX_EXECUTION_SPEC｜26-11-30 四方向完整实验工程交付规范

**执行目标：** 在不破坏历史实验的前提下，实现并执行 `EXPERIMENT_PLAN.md` 中所有 MUST-RUN 阶段及满足触发条件的 CONDITIONAL 阶段，完成完整 Validation 研究报告。  
**本次对话仅创建计划；Codex 后续执行时仍须遵守阶段复核与用户授权边界。**

---

## 1. 必读材料与来源优先级

### 1.1 本计划

1. `research_plans/26-11-30_v1/README.md`
2. `research_plans/26-11-30_v1/00_MASTER_PLAN.md`
3. `research_plans/26-11-30_v1/EXPERIMENT_PLAN.md`
4. `research_plans/26-11-30_v1/04_METRICS_AND_DECISION_RULES.md`
5. `research_plans/26-11-30_v1/05_OUTPUT_AND_ARTIFACT_SCHEMA.md`

### 1.2 仓库上下文

必须先读 main：

- `mdmt_research_context/01_AI_EXPERIMENT_INDEX.md`
- `mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md`

只有核对数值时补读：

- `mdmt_research_context/03_EXPERIMENT_RESULTS.md`

不得读取 `mdmt_research_context/04_HUMAN_RESEARCH_REVIEW.md`。

### 1.3 最新研究来源

先检查当前仓库是否存在更新分支/提交，再核对：

- `research_reports/gradient_noise_structure_20261129/REPLAY_FINAL_REPORT.md`
- `research_reports/gradient_noise_structure_20261129/REPLAY_RESEARCH_REVIEW.md`
- `research_reports/gradient_noise_structure_20261129/REPLAY_DECISION.json`
- `research_reports/gradient_noise_structure_20261129/REPLAY_ANCHORS.csv`
- `research_reports/gradient_noise_structure_20261129/REPLAY_DESIGN_SPECIFICATION.md`
- `experiments/gradient_noise_structure_20261129/diagnostics.py`
- `experiments/gradient_noise_structure_20261129/rv_stats.py`
- `experiments/gradient_noise_structure_20261129/higher.py`
- `research_plans/26-11-29_gradient_noise_structure/00_MASTER_PLAN.md`
- `research_plans/26-11-29_gradient_noise_structure/04_IDENTIFIABILITY_ANALYSIS.md`
- `research_plans/26-11-29_gradient_noise_structure/EXPERIMENT_PLAN.md`

### 1.4 历史相关实验

- `research_reports/task_axis_even_views_20261116/REPORT.md`（EXP075）
- `research_reports/task_view_gradient_residual_momentum_20261116/REPORT.md`（EXP074）
- `research_reports/2026-11-06_ema_mechanism/FINAL_REPORT.md`（EXP070/071）
- `research_reports/three_directions_20261128/FINAL_REPORT.md`（EXP083）

如报告引用原始源码/配置/表格，按其精确 commit 和 source hash 定位，不以当前 main 的同名文件替代历史版本。

---

## 2. 工程边界

### 2.1 新增目录

所有新实现放在：

`experiments/gradient_noise_structure_20261130/`

所有研究报告放在：

`research_reports/gradient_noise_structure_20261130/`

原始产物/大型数组按仓库现行规范存放于：

`artifacts/gradient_noise_structure_20261130/`

本计划目录保持只放规划和冻结决策文件。禁止覆盖 EXP075、EXP074、RV-GNSA、EXP083 的历史文件。

### 2.2 优先复用的源码位置

Codex 必须定位并记录以下源文件的实际路径、commit、blob/hash 和被调用函数，不得只复制后改名：

- EXP075：`experiments/task_axis_even_views_20261116/runner.py`、`core.py`、`protocol.py`
- EXP074：`experiments/task_view_gradient_residual_momentum_20261116/`
- RV-GNSA：`experiments/gradient_noise_structure_20261129/diagnostics.py`、`rv_stats.py`、`higher.py`
- Adam/EMA/数据身份辅助：`experiments/auxiliary_objective_attribution_20261115/`、`experiments/conditional_information_momentum_20261102_v3/` 中实际被历史计划引用的函数。
- M3oE fixed1 模型 factory、canonical dataset/cache、Validation evaluator：从冻结 run manifest/source receipts 定位。

必须复用 canonical forward、loss reduction、gradient backward、Adam constructor、EMA update、row ordering、split fingerprint 和 selected-checkpoint 语义。若复用源码与新代码出现差异，必须逐项列出。

### 2.3 新代码结构建议

Codex 可根据真实依赖调整文件拆分，但新实验逻辑至少分离：

- `protocol.py`：配置、身份、数据、随机键、源函数适配；
- `prediction_basis.py`：margin panel、VJP、Gram、低秩子空间；
- `residual_sampling.py`：IID2/EVEN 梯度残差与 Monte Carlo；
- `residual_models.py`：Gaussian low-rank、empirical marginal/joint、shuffle；
- `adam_response.py`：shadow Adam、局部导数、真实更新和函数响应；
- `coupled_views.py`：跨任务相关符号生成；
- `state_modulation.py`：(S_i,D_{t,i},A_t,lambda_t)；
- `temporal_diagnostics.py`：连续窗口 residual、null、shuffle；
- `runner.py`：训练入口、断点/收据、Validation selected；
- `analysis.py`：配对统计、决策、报告底表。

不得把全部机制塞入单个 runner。原始 EXP075 代码保持只读。

---

## 3. P0：源码审计与 canonical interface

### 3.1 必须查清

- 实际 model parameter names/order/shapes/dtypes；
- 参数总数、活跃参数数、None-gradient 参数及 lazy optimizer state；
- 共享参数与两个任务梯度的实际合并位置；
- 每任务视图张量的 shape、replica 维度和 sign 维度；
- 视图损失 reduction、0.75/0.25 权重、task weights、自然样本权重；
- 每个训练 step 中 forward/backward、Adam、EMA 的调用顺序；
- Adam 是 coupled weight decay 还是 decoupled，epsilon/AMSGrad/capturable/foreach/fused 等参数；
- EMA 对所有参数、buffer 和 None-gradient 的实际处理；
- source random key 的字段、counter、生成器和随机数形状；
- epoch loader permutation、自然尾批和 Train/Validation split identities；
- Validation 六格 Macro AUC 的计算、最早并列选点、online/EMA 独立选点；
- Test evaluator 的调用入口与访问计数。

### 3.2 输出

- `SOURCE_CALL_GRAPH.md`
- `CANONICAL_CONFIG.json`
- `PARAMETER_SCHEMA.json`
- `DATA_AND_SPLIT_MANIFEST.json`
- `SOURCE_HASH_MANIFEST.json`

任何源行为不明确时先停在 P0，不能自行猜测。

---

## 4. A 实现规范：预测敏感子空间

### 4.1 Train-only pair panel

每个数据集、seed、锚点、域任务单元：

- 以稳定 hash 从 Train row IDs 抽样；
- 正负样本分别抽取，形成 256 个 pair 用于 basis fitting；
- 另抽 1,024 个不重合 pair 用于函数 readout；
- 若有效正/负支持不足，按预注册规则降低 pair 数并在六格逐项报告，禁止从 Validation/Test 补样；
- pair 方向、row IDs、task、domain、label、panel hash 写入 manifest。

### 4.2 VJP 与 Gram 子空间

对每个 margin：

`M_n=z(x_n^+)-z(x_n^-)`

计算：

`j_n = autograd.grad(M_n, active_parameters)`

形成六格等权的加权 Jacobian `J`，建议每格 row weight 为 `1/sqrt(6*N_c)`。

使用：

`G = J J^T`

通过 FP64 对称 eigensolver / randomized eigensolver 获得前 r 个特征向量。参数空间 basis：

`U = J^T V_r Lambda_r^{-1/2}`

其中 `r ∈ {8,16,32,64}`。实现时按参数 tensor 分块累积 (U)，避免持有所有 per-pair full gradients。若需将 basis 落盘，使用分块 memmap/CPU storage，并记录字节数与 dtype。

必须测试：

- `U.T @ U ≈ I`；
- 由 Gram 得到的特征值与参数空间投影能量一致；
- 不同 chunk size 结果在数值容差内一致；
- basis panel 与 readout panel 不重合；
- random-subspace null 使用相同秩、相同正交化和相同计算预算。

### 4.3 残差投影与统计

对每个 IID2 draw 计算：

`epsilon = g_iid2 - g_even`
`a = U.T @ epsilon`
`epsilon_perp = epsilon - U @ a`

在 FP64 流式统计：
- mean、covariance、eigen spectrum；
- diagonal variance、off-diagonal covariance energy；
- skewness、excess kurtosis、quantiles；
- projected coefficient marginal distributions；
- group/parameter tensor sampled coordinate diagnostics；
- draw-to-draw MC uncertainty。

Fit/reference draws 使用独立 key namespace，不能重复。

### 4.4 A2 控制实现

- A2-GLR：对 fit projected coefficients 拟合协方差；按 PSD eigendecomposition 加 jitter（jitter 由数值精度决定并记录），从 multivariate Gaussian 采样；complement 使用独立 diagonal Gaussian。
- A2-ED：每个 projected coefficient 从 fit empirical marginal 独立采样；破坏系数间相关但保留各自边际。
- A2-EJ：从 fit draws 联合抽取 projected coefficient vector；保留子空间内联合经验分布；complement 按同一对照规则处理。
- A2-SHUFFLE：将各 projected coefficient 在 draw 维独立置换，保留边际、破坏 draw-level dependence。
- A2-RND：同 rank 随机正交 basis；不得使用预测 panel 的 Jacobian 作为方向。
- 所有控制必须匹配 fit 的 projected variance；记录输入分布匹配误差，未匹配的输出不能解释为纯结构效应。

---

## 5. Adam shadow update 与函数读出

### 5.1 Shadow update

在同一真实 ((\theta,m,v,step,param_groups)) 复制 shadow optimizer state。每个候选梯度使用独立 shadow model/optimizer，不共享可变 state。

比较：
- `Δtheta`；
- 新旧 `exp_avg`；
- 新旧 `exp_avg_sq`；
- step counters；
- per-tensor update RMS、global RMS、cosine；
- None-gradient mask。

不得通过清空 optimizer state、重新初始化 step 或更换 weight decay 来简化 shadow update。

### 5.2 Adam 局部导数

对每个活跃坐标按实际源 Adam 语义计算：

`m' = beta1*m + (1-beta1)*g`
`v' = beta2*v + (1-beta2)*g^2`
`mhat = m'/(1-beta1^step)`
`vhat = v'/(1-beta2^step)`
`u = -lr*mhat/(sqrt(vhat)+adam_eps)`

在不含外部参数衰减项的梯度导数中：

`dmhat/dg = (1-beta1)/(1-beta1^step)`
`dvhat/dg = 2*(1-beta2)*g/(1-beta2^step)`

`du/dg = -lr * [ (dmhat/dg)/(sqrt(vhat)+eps) - mhat*(dvhat/dg)/(2*sqrt(vhat)*(sqrt(vhat)+eps)^2) ]`

对 `vhat≈0`、epsilon、weight decay、bias correction、AMSGrad、missing gradients 等边界按源实现处理；上式只作标准 Adam 的推导模板，最终必须与 source optimizer 对齐。通过自动微分和 finite difference 在 hash-selected coordinates 验证，误差阈值根据 FP32/FP64 numerical floor 冻结并记录。

### 5.3 Function readout

- 固定 readout Train rows/pairs；
- 计算 shadow update 前后 logits/probabilities；
- 计算六格 margin changes、margin sign flips、pairwise ordering flips；
- 同时计算 `J @ Δtheta` 线性预测；
- 比较 linearized response 与 exact forward response，报告相对误差及按格分布。

不得把 logit RMS/probability RMS 作为 AUC 替代指标。

---

## 6. B 实现规范：跨任务耦合符号

### 6.1 联合符号生成

对于每个样本和每个 replica r：

`s0 ~ Rademacher(0.5)`
`w ~ Rademacher(P(w=+1)=(1+kappa)/2)`
`s1 = s0*w`

于是：
- (E[s_0]=E[s_1]=0)；
- (E[s_0s_1]=\kappa)；
- 每任务边际保持均匀 Rademacher；
- 不同 row 与 replica 使用独立随机流。

对于 `kappa=0`，必须尽可能直接复用 EXP075 原始 IID2 sign stream 和 source key，使其成为同分布且可逐位复现的父对照；如果无法逐位复现，记录差异并重新训练 B0，禁止声称精确复用。

对于 `kappa=±1`，验证 `s1=±s0` 的确定性关系。

### 6.2 统计与 loss 不变量

每个 κ 检查：
- 每个任务、每个 replica 的正负号比例；
- 跨任务 sign correlation；
- 跨 row/replica 独立性；
- 每个任务 view count 和样本支持；
- 原始 perturbation norm 分布；
- canonical loss 与梯度条件均值；
- task gradients 与 shared gradient 的求和一致性；
- `Cov(g0,g1)` 在 shared parameters 上的实际变化。

若任务 loss 在源码中并非独立可加，或 gate/feature probe 有共享依赖，必须据实建模，不能直接使用独立任务简化。

### 6.3 随机键

为新 κ 实验定义版本化 RNG namespace，至少包含 dataset、seed、epoch、step、row digest、task、replica、purpose、κ。原始 IID2 namespace 不得更改。每条轨迹记录 key version、hash 和抽样审计摘要。

---

## 7. C 实现规范：Adam-state-aware modulation

### 7.1 梯度残差构造

在同一参数状态和同一 Train batch 上得到：
- canonical EVEN gradient (g_E)；
- canonical IID2 gradient (g_I)；
- (epsilon=g_I-g_E)。

双梯度计算不得改变源训练路径的 RNG、loader、buffer、mode、model state 或 optimizer state。对照训练轨迹必须验证额外诊断 backward 不改变原 IID2 轨迹 fingerprint。

### 7.2 Prediction sensitivity

用 A1 的六格等权 margin Jacobian 计算：

`S_i = sqrt(mean_over_cells(mean_over_pairs(J[c,:,i]^2)))`

S 的计算使用独立 Train panel，按参数 tensor 分块累计，不持有完整 Jacobian。

### 7.3 Adam sensitivity

按当前 pre-step Adam state 计算 (D_{t,i}=|du_i/dg_i|)。在 epoch 1 之前，使用初始化参数和独立 Train panel 完成首次 sensitivity/calibration；之后每 5 epochs 更新一次，刷新时点固定为 epoch boundary 后、该 epoch 首个 optimizer step 前。

### 7.4 Weights 与 scalar calibration

`R_i=(S_i+eps_S)*(D_i+eps_D)`
`Aplus=clip((R/median(R))^0.5,0.5,2.0)`
`Aminus=clip((R/median(R))^-0.5,0.5,2.0)`

`lambda = sqrt(E||D*epsilon||^2 / E||D*A*epsilon||^2)`

- `lambda` 使用独立 calibration draws，不能依赖当前 step 的当前 epsilon。
- calibration draws 与训练 sign stream、validation 数据、readout 数据隔离。
- C-scalar 使用 A=I，按相同 calibration 过程求 λ。
- C-shuffle 在每个参数 tensor 内打乱 Aplus 权重，保持权重直方图与 tensor 形状，破坏其坐标与预测敏感度的对应。
- 记录 clip saturation rate、median、quantiles、effective active coordinate count、lambda 和线性化/实际更新能量误差。
- 训练前冻结 refresh interval、alpha、clip、epsilon floor、calibration draw count；不依据 Validation 反复调参。

### 7.5 实际训练

`g_eff = g_even + lambda * A * epsilon`

将 `g_eff` 交给 canonical Adam，使 optimizer moments 按新梯度正常更新。固定 EMA 仍在每次有效 Adam step 后更新。

若训练实现无法在不改变 RNG 和 source path 的前提下获得 (g_E,g_I)，暂停 C，不得用未经验证的 proxy residual 代替。

---

## 8. D 实现规范：连续时间 residual

- 在真实 IID2 trajectory 的更新前状态计算 `g_iid2` 与同状态/同 batch 的 `g_even`。
- 记录 residual 后，真实训练仍只使用 source IID2 gradient 执行更新。
- 诊断窗口在早/中/晚期各一个，窗口为连续 32 个实际 optimizer updates；按真实 epoch step count 跨 epoch，不重置序列。
- 建议窗口定位于 epoch 10、30、49 附近；若训练 step 数不足以按此精确定位，按实际连续步数调整并记录。
- 固定窗口起点的 U 用于窗口内投影，窗口末重新计算 U 仅用于 basis drift。
- 私有 generator 计算 EVEN reference；不得消费源训练 RNG。
- 保存每步 model/optimizer/batch/sign key hash、residual projection、norm、Adam moment innovation、margin response。
- conditional null 使用每步独立符号机制和固定状态 Monte Carlo 标定；对照 temporal shuffle、circular shift、magnitude-preserving random direction。
- D0 不满足预注册触发条件时，D1 不训练，报告关闭理由。
- D1 仅在 D0 通过后实现 projected residual history。P_t 在 epoch 1 前由 Train-only margin panel 初始化，之后每 5 epochs 刷新；刷新时将历史 h 投影到新 P_t。gamma 由 D0 的预测敏感投影自相关估计 integrated autocorrelation time，按 gamma=exp(-1/tau_int) 冻结，不进行事后 gamma 扫描。
- 使用 h_t = gamma * P_t * h_(t-1) + (1-gamma) * P_t * epsilon_t；所有 D 臂的 basis refresh 与历史初始化规则保持一致。

---

## 9. 训练 runner 与断点恢复

### 9.1 Runner 要求

- 使用当前仓库 canonical runner/protocol，复用数据加载、seed、初始化、batch order、loss、Adam、EMA、Validation。
- 每臂、每 seed 独立运行，使用确定性 job identity。
- 记录 epoch start/end、每 step update count、loader digest、source RNG digest、model/optimizer/EMA digest。
- 支持安全断点恢复；恢复必须验证配置、source hash、data hash、optimizer state、EMA state、RNG 和 loader。
- 不允许失败轨迹静默重启并覆盖原始失败记录。
- OOM/NaN/worker error 记录物理成本和失败位置；修复后使用新 attempt ID。

### 9.2 每臂配置

配置必须包含：
- experiment ID / arm ID；
- dataset / model / seed；
- split and preprocessing hash；
- objective and loss weights；
- batch / epochs / optimizer / EMA；
- view policy / κ / state modulation config / temporal config；
- RNG namespace version；
- code commit and source hash；
- calibration panel IDs；
- validation selection policy；
- test access flag（必须为 false）。

### 9.3 运行命令

不得猜测命令。Codex 先定位仓库 canonical 命令，报告：
- exact shell command；
- environment activation；
- python executable/version；
- dependency lock；
- device/backend flags；
- data/cache paths；
- output paths。

在独立 reviewer 对设计和实现签核前，不得启动正式训练。

---

## 10. 必需测试

### 10.1 Source invariance

- 新增诊断前后源 model/optimizer/EMA/RNG/loader hashes 不变；
- κ=0 可复现原 IID2；
- 原始 EVEN/CLEAN 路径不变；
- fixed EMA 更新次数和时钟一致。

### 10.2 Gradient/view tests

- 每任务 sign marginal unbiased；
- 跨任务 correlation 达到目标 κ；
- 跨 replica/row 独立；
- κ=0、+1、-1 边界性质；
- canonical loss 与 task loss decomposition 一致；
- 梯度均值与 EVEN 的 Monte Carlo compatibility；
- task gradient sum 与 shared gradient 一致。

### 10.3 Basis/statistics tests

- U 正交；
- row-Gram 与 parameter projection 的谱一致；
- fit/reference 无 draw leakage；
- empirical independent 与 joint sampler 的边际/联合性质正确；
- covariance PSD；
- 不构造完整 (P\times P) 矩阵；
- FP64 accumulator 与分块计算稳定。

### 10.4 Adam tests

- shadow step 与 canonical Adam 一步结果一致；
- local derivative 与 autograd/finite difference 一致；
- coupled weight decay、epsilon、bias correction、None gradient、lazy state 正确；
- λ 不依赖当前 residual；
- C 的 transformed residual 条件均值与零兼容；
- fixed EMA 仍按 canonical update 更新。

### 10.5 Temporal tests

- 32-step window 连续性；
- 诊断前后 source RNG/loader/state 轨迹 fingerprint 不变；
- conditional null 和 shuffle 使用独立随机键；
- 不把 epoch anchor 当作连续观测。

### 10.6 Validation/Test firewall

- 机制诊断只能访问 Train；
- Validation 只在正式训练阶段用于选点；
- Test reader 不被导入/调用；
- Test access counter 为 0；
- report 和 manifest 均声明 Test 未访问。

---

## 11. Smoke、Review 与正式执行门

1. **Design review：** reviewer 审查数学定义、控制变量、统计单位、数据身份、训练规模、失败判定。
2. **Implementation：** Codex 只按通过的 design spec 实现。
3. **Implementation review：** 独立 reviewer 检查代码与设计逐项一致，尤其是梯度语义、RNG、Adam state、EMA 时钟和 Test firewall。
4. **CPU unit tests：** 全部通过。
5. **Train-only GPU smoke：** 每个新增核心路径至少一个 dataset/seed/短步数 smoke；不访问 Validation/Test，不写正式结果。
6. **Trajectory invariance smoke：** κ=0 或诊断旁路下验证源路径 fingerprint。
7. **Formal run：** 只有 reviewer 给出 PASS 或 PASS WITH FIXES 且 blocking items 关闭后才开始。

任何阶段出现源身份错误、Train/Validation/Test 混用、Adam 状态不匹配、随机键污染或轨迹 fingerprint mismatch，立即暂停该阶段。

---

## 12. Codex 交付物

### 12.1 代码

`experiments/gradient_noise_structure_20261130/`

### 12.2 研究报告

`research_reports/gradient_noise_structure_20261130/`

必须包括：
- `SOURCE_AND_BRANCH_AUDIT.md`
- `DESIGN_SPECIFICATION.md`
- `IMPLEMENTATION_REPORT.md`
- `IMPLEMENTATION_REVIEW.md`
- `RUNNER_REPORT.md`
- `A_MECHANISM_REPORT.md`
- `B_REPORT.md`
- `C_REPORT.md`
- `D_REPORT.md`
- `FINAL_REPORT.md`
- `DECISION.json`
- `DATA_AVAILABILITY.md`

未触发的阶段仍需提供 `NOT_TRIGGERED` decision record 和触发条件的原始诊断依据。

### 12.3 Artifacts

按 `05_OUTPUT_AND_ARTIFACT_SCHEMA.md` 保存：
- source/data/config manifests；
- per-seed/per-anchor raw metrics；
- Monte Carlo fit/reference summaries；
- prediction basis metadata；
- Adam response summaries；
- temporal windows；
- per-epoch curves；
- selected endpoints；
- six-cell metrics；
- paired summaries；
- resource/cost ledgers；
- validation freeze receipt。

### 12.4 Git

- 所有新文件只提交至当前授权的研究分支，默认 `26-11-30_v1`；除非用户另行要求，不合并 main。
- 不提交模型权重、optimizer tensor 等大体积训练状态，遵守仓库现行 artifact policy。
- 提交前运行 git diff、检查新增/修改文件列表、确认无 Test 产物、确认无旧报告覆盖。
- 最终回复给出 commit SHA、文件清单、各阶段状态和 Test access=0。

---

## 13. 计划执行的停止边界

本计划不授权：
- 读取 Test 数据或运行 Test evaluator；
- 自动合并 main；
- 后台 Agent、无人值守循环、无限轮次研究调度；
- 修改 EXP075/EXP074/RV-GNSA/EXP083 原始历史；
- 更改数据划分、seed、模型架构、Sample objective、50 epoch 正式预算；
- 未经用户同意的超预算调度或额外数据下载。

当所有 MUST-RUN 和已触发 CONDITIONAL 阶段完成、报告与 Validation freeze 完成后停止，状态为 `VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION`。
