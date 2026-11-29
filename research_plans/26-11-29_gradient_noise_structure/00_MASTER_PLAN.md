# 00｜完整研究方案：随机输入视图诱导的梯度噪声结构及其对 Adam 的影响

**状态：PLANNED_NOT_EXECUTED。** 本文是 research-refine 的最终研究提案，并作为 experiment-plan 的方法冻结依据。当前只规划，不实现、不训练、不访问 Test。

## 1. 问题锚点与证据

### 1.1 当前问题

EXP075 的 AXIS-EVEN 与 AXIS-IID2 在同一随机视图构造下具有相同条件期望目标，但随机符号采样会改变单步实现的梯度。实验观察到两者的训练轨迹与 selected 表现并不完全相同：AXIS-EVEN 在两数据集没有稳定排序增量；AXIS-IID2 在 KuaiRand 出现弱正向 selected AUC 均值。该信号没有达到正式准入门槛。

当前真正缺少的是：**从随机视图产生的梯度残差，到 Adam 的一阶/二阶状态和实际更新，再到训练结果之间的分层证据。** 之前的 EXP070、074、075 已经研究参数方向、梯度残差历史、轴向/各向同性视图；EXP083 又研究了配对损失与历史排序关系。这些结果不应被重新包装成新方向。

### 1.2 问题锚点

- **底层现象：** 同条件期望目标下，随机视图与确定性均值视图可能产生不同的单步梯度实现及训练轨迹。
- **瓶颈：** 尚未识别随机梯度残差的哪些统计结构决定 Adam 的更新差异；现有结果不足以判断全局噪声幅度是否足够，还是需要参数坐标/参数组结构或时间依赖。
- **证据：** EXP075 的 AXIS-IID2 在 KuaiRand 相对 CLEAN selected EMA Macro AUC +0.001269552，2/5 seeds 正，95% 区间跨零；AXIS-EVEN 相对 CLEAN 在 MovieLens −0.000237520、KuaiRand −0.003540710。局部轴向响应并未稳定转化为 selected 排序收益。
- **成功的可观察结果：** 在同一模型状态、batch、Adam 状态下，建立可信的随机梯度残差估计；通过虚拟更新判断最低复杂度噪声模型能否复现 IID2 的 Adam 更新；只有当诊断指出一个有决策价值且可独立控制的统计结构时，才启动最小正式训练比较。
- **非目标：** 不重新证明固定 EMA 有效；不提出自适应 EMA；不再设计新的输入视图/配对监督；不把梯度冲突或域规模作为默认问题；不追求完整高维协方差的无目的估计。

### 1.3 约束

MovieLens-1M 与 KuaiRand-Pure，自然数据划分，M3oE fixed1，Sample objective。正式训练沿用 2022–2026 五个种子、50 epochs、FP32、batch 40960、原 Adam、原 EMA 更新协议。当前 main 的历史训练环境为 Python 3.13.5、PyTorch 2.9.0+cu126、`phase0-3-env`；GPU 可用性必须由执行时重新核验。数据路径与源文件 hash 见仓库 AGENTS.md 与历史 manifest，不在本计划中重设。

## 2. 研究主张与方法论

### 2.1 主张（待实验验证）

随机输入视图的作用可以分解为确定性均值梯度与零均值随机残差；在 Adam 的非线性矩估计下，残差的幅度、坐标异方差、边际分布及时间相关结构可能对实际更新产生不同影响。通过逐层匹配统计结构，可以确定复现 IID2 更新所需的最低复杂度噪声模型。

### 2.2 方法论

提出 **Random-View Gradient Noise Sufficiency Audit（RV-GNSA）**，它不是新的训练优化器，而是一套固定状态诊断和反事实更新协议：

1. 从 EXP075 的合法训练快照恢复模型参数和真实 Adam 状态。
2. 固定 Train batch，重复采样 IID2 的随机视图，估计梯度均值及残差分布。
3. 将梯度拆成确定性基准梯度与随机残差，分别记录总梯度、按参数组梯度、按任务梯度及实际 Adam 更新。
4. 在同一 θ、m、v、step、learning rate 下，对原 IID2 残差和独立合成噪声做虚拟 Adam 更新。
5. 由低到高比较：全局 RMS → 参数组/坐标方差 → 低秩或块结构 → 边际高阶统计 → 时间相关结构。前一层足以解释时停止。
6. 只有虚拟更新差异足够明确、且最小噪声模型可独立实现时，才进行 S3 训练。

### 2.3 不把“完整匹配”误写成新机制

若在相同初始模型和优化器状态下，两个方法在每一步、给定相同可观测历史时，具有完全相同的条件梯度转移分布（包括跨步联合依赖），则对相同确定性优化器，其参数和优化器状态的路径分布相同。此时不存在可继续归因的“输入空间独立更新效应”。

但只匹配均值、RMS、边际方差或单步协方差，不等于匹配条件联合分布。S3 的意义是比较这些低复杂度近似是否足以复现随机视图路径，而不是声称有限统计量匹配后仍必然存在输入空间残余。

## 3. 数学对象和计算路径

给定固定状态 θ、batch B、随机视图符号/视图变量 ξ：

`g_I(θ,B,ξ)=\nabla_θ L_{IID2}(θ,B,ξ)`

`g_E(θ,B)=\nabla_θ L_{EVEN}(θ,B)`

若实现满足 EXP075 的同支持、同 reduction、独立符号与无额外随机状态条件：

`\mathbb E_ξ[g_I\midθ,B]=g_E`

并定义：

`\epsilon=g_I-g_E, \quad \mathbb E[\epsilon\midθ,B]=0`

需通过代码和 Monte Carlo 数值检验，不能仅凭设计文字认定。

Adam 状态为 `(m_t,v_t,s_t)`：

`m_{t+1}=\beta_1m_t+(1-\beta_1)g_t`

`v_{t+1}=\beta_2v_t+(1-\beta_2)(g_t\odot g_t)`

`\Delta\theta_t=-\eta\,\hat m_{t+1}/(\sqrt{\hat v_{t+1}}+\varepsilon_{Adam})`

注意：Adam 的二阶状态使用逐坐标平方而非中心化方差。对于固定状态下的随机梯度，`E[g_i^2]=(E[g_i])^2+Var(g_i)`。单步 `v` 的条件期望直接依赖每个坐标的二阶矩；完整跨坐标协方差不会直接进入逐坐标平方，但会影响更新向量的联合分布、方向关系和函数响应。跨步相关性会通过 m/v 的递推影响未来状态。

## 4. 竞争假设

- **H1 幅度充分：** IID2 相对 EVEN 的主要差异可由全局 RMS 噪声幅度解释。若成立，全局 RMS 匹配噪声应在虚拟 Adam 更新上接近 IID2；无需更复杂统计。
- **H2 坐标/参数组异方差：** 不同参数坐标或参数组的噪声尺度不同，全局 RMS 会抹平结构。若成立，按参数组或逐坐标二阶矩匹配应显著缩小更新差异。只在前一层失败时检验。
- **H3 边际高阶分布：** 二阶统计相近时，残差的偏度、尾部或离散符号结构仍改变 Adam 更新。若成立，经验残差重采样比高斯控制更接近 IID2。不能预设噪声一定 heavy-tailed。
- **H4 时间相关性：** 单步边际统计相近但跨步相关结构不同，影响 Adam 的历史 m/v。若成立，保留残差时序的控制比逐步独立重采样更接近 IID2。只有历史快照/连续 batch 轨迹能支持时才进入。
- **H5 实现偏差：** 理论期望关系被 reduction、随机状态、detach、参数作用域或梯度累加破坏。作为 S1 前置审计；若成立先修正对象定义，不开展噪声机制训练。

**关于任务间协方差：** EXP075 的设计为每行、每任务、每 replica 独立 Rademacher 符号，且目标任务视图的 loss 单独回传。若代码确认独立符号与任务损失可加，跨任务随机残差的条件交叉协方差理论上应为零。不得把“任务间协方差”预设为 H2 的必要结构；仅当实现审计或 Monte Carlo 估计发现稳定非零交叉项时才保留该诊断。

## 5. 最小方法与伪代码

```text
for each legal snapshot (theta, Adam_state, EMA_state, metadata):
    restore model and optimizer state exactly
    freeze a Train batch B and all non-view random state
    compute g_E(theta, B)
    for k = 1..K:
        sample IID2 signs from a private RNG stream
        compute g_I[k] with the canonical source forward/loss path
        eps[k] = g_I[k] - g_E
    verify Monte Carlo mean(eps) is compatible with zero
    estimate global RMS, group/coordinate variances, selected sketches,
        marginal shape, and (only if justified) temporal dependence
    for each candidate noise model:
        sample independent synthetic eps_tilde
        g_tilde = g_E + eps_tilde
        apply one virtual Adam step from the same m, v, step, lr
        compare update and local function responses with IID2
    save raw samples, estimates, uncertainty, and hashes
```

所有虚拟更新均使用 shadow state，不改变 checkpoint、真实 Adam 状态或 EMA 状态。若合法历史快照不包含真实 Adam m/v/step，则不能伪造或重置为零后宣称“真实 Adam 反事实”；应将该快照降级为梯度诊断，另找有完整状态的合法快照。

## 6. 简单替代方案

1. **全局标量高斯噪声：** 成本最低，检验 H1；若已足够，不再做结构化协方差。
2. **逐参数组独立高斯噪声：** 匹配组内 RMS/方差，不建完整协方差；检验参数组异方差。
3. **逐坐标高斯噪声：** 匹配每个参数坐标的方差，检验边际二阶统计是否足够；这不是完整联合分布匹配。
4. **经验残差重采样：** 保留实测边际形状，必须避免泄漏 batch/样本/seed 身份。
5. **时间块重采样：** 只在 H4 获得明确证据后考虑。

不将全协方差矩阵作为默认方案。对数十万至千万参数的模型，直接存储完整协方差既不可行，也不是回答 Adam 问题的必要前提。

## 7. 贡献、边界与可主张内容

可能贡献是对随机输入视图诱导的梯度噪声建立一套从条件均值、统计结构到 Adam 更新的可识别分析，并确定低复杂度噪声控制的充分性边界。该研究当前不主张提出新 Adam、不主张噪声总能提升泛化、不主张 task covariance 必然有益，也不主张简单噪声一定能替代输入增强。

经验边界由 M3oE fixed1、MovieLens-1M、KuaiRand-Pure 和现有训练协议定义。跨模型/跨推荐任务泛化属于后续研究，不作为本轮最低完成条件。

## 8. 进入实验规划的冻结主张

- Primary claim：随机视图梯度残差的最低充分统计结构可以通过固定状态诊断与虚拟 Adam 更新识别。
- Supporting claim：如果低复杂度噪声控制复现了 IID2 的主要 Adam 更新特征，则输入视图的部分作用可由更低成本的优化噪声近似。
- Alternative explanation：结果来自额外 forward 计算、改变的随机状态、batch/任务支持、Adam 状态不匹配或 EMA 时钟差异。
- 最低可信证据：同一 θ/B/Adam state 下，Monte Carlo 梯度均值检查通过；噪声统计匹配误差量化；shadow Adam 更新差异可复现；S3（若触发）五 seed 结果按统一选点规则报告。

