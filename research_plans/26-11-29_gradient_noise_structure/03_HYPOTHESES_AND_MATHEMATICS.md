# 03｜竞争假设与数学推导

## 1. 随机视图梯度分解

在固定 θ、固定 Train batch B 和固定非视图随机状态下，令 ξ 表示 EXP075 中每行、每任务、每 replica 的独立 Rademacher 符号。定义 IID2 梯度：

`g_I(θ,B,ξ)=\nabla_θ L_I(θ,B,ξ)`

定义确定性均值视图梯度：

`g_E(θ,B)=\nabla_θ L_E(θ,B)`

在每个视图损失、任务支持、reduction、权重和参数作用域完全一致，且除 ξ 外没有不同随机状态时，有限随机视图的条件期望满足：

`\mathbb E_ξ[L_I\midθ,B]=L_E,quad
\mathbb E_ξ[g_I\midθ,B]=g_E`

梯度等式由有限求和与求导可交换得到；需用原始代码确认模型前向没有额外状态更新、随机 dropout、随机路由等破坏条件。定义 `epsilon=g_I-g_E`，则 `E[epsilon|theta,B]=0`。零均值不意味着 Adam 更新无变化。

## 2. Adam 的响应

`m_{t+1}=\beta_1m_t+(1-\beta_1)(g_E+\epsilon_t)`

`v_{t+1}=\beta_2v_t+(1-\beta_2)(g_E+\epsilon_t)\odot(g_E+\epsilon_t)`

给定当前状态：

`\mathbb E[v_{t+1}|\theta,B,m_t,v_t]
=\beta_2v_t+(1-\beta_2)(g_E\odot g_E+diag(\Sigma_\epsilon))`

其中 `Sigma_epsilon=Cov(epsilon|theta,B)`。因此即使 `E[epsilon]=0`，只要坐标方差非零，二阶矩期望就改变。实际 Adam 更新是 `m/√ v` 的非线性比值，一般有：

`E[m/(sqrt(v)+eps)] != E[m]/(sqrt(E[v])+eps)`

因此不能只用期望矩代替更新分布。若梯度残差与已有 Adam 状态/历史相关，条件分布也必须包含这些历史条件。

## 3. 四个竞争假设

### H1：全局幅度充分

`epsilon_tilde ~ N(0, sigma_global^2 I)`，`sigma_global` 由 IID2 梯度残差全局 RMS 估计。

预测：全局 RMS 匹配后，shadow Adam 更新 RMS、余弦、参数组更新距离和局部函数变化接近 IID2。若成立，停止复杂匹配。

### H2：参数坐标或参数组异方差

构造按参数组 `G_j` 估计的 `sigma_j^2`，先做组级独立高斯，再视必要性做逐坐标方差匹配。预测：H1 无法复现，但组级或逐坐标二阶矩匹配显著缩小差异。

注意 Adam 的 v_t 逐坐标更新，组级统计可能仍太粗；反之，完整跨坐标协方差不直接进入 v_t 的逐坐标平方。不要把 covariance matrix 的估计与 Adam 的直接二阶矩响应混为一谈。

### H3：边际分布/高阶统计

若二阶矩匹配后更新差异仍然存在，比较独立高斯与经验残差重采样，并记录偏度、峰度、分位数、尾部概率和 sign agreement。预测：经验残差比高斯更接近 IID2。统计检验单位为独立随机视图重复，而非参数维度。

### H4：跨步时间依赖

令 `epsilon_t` 为连续 batch/step 的条件梯度残差。估计 lag-1/lag-k 自相关、残差投影相关和 Adam moment response。只有当存在稳定时间相关且历史轨迹足以支持时，才比较独立重采样与时间块重采样。不能将不同训练阶段的 checkpoint 当作同一平稳序列。

### H5：数学期望关系或实现不一致

检查目标期望、梯度期望、参数作用域、符号独立性、loss reduction、detach、模型状态和梯度累加。如果均值偏差超过 Monte Carlo 误差，先定位实现原因；不得直接把该差异命名为噪声结构。

## 4. 任务交叉协方差的可识别性

EXP075 的定义是每 row/task/replica 独立符号，视图 loss 只回传其目标 task 的 BCE，整体梯度是任务贡献之和。若独立性与可加性在实现中成立，两个任务的中心化残差由独立符号驱动，其条件交叉协方差应为零。因此本轮不预注册“正向任务协方差”作为机制假设。只在代码或 MC 诊断显示非零且可重复时，调查是否存在共享随机数、共同随机模块或错误聚合。

## 5. 完整分布匹配定理式判断

假设两个训练过程从相同 `(theta_0, Adam_state_0, EMA_state_0)` 开始；每一步在给定相同状态和历史时，其梯度条件转移分布完全相同；使用相同确定性 Adam/EMA 更新规则与数据/验证协议。则由逐步条件分布相同可归纳得到完整训练状态路径分布相同。若只匹配每步边际分布而不匹配时间联合依赖，该结论不成立。

所以“完整梯度条件联合分布已匹配后仍存在独立输入空间更新效应”不是可接受假设。真正可研究的是低阶、低成本统计匹配是否足以近似这一条件联合分布。

## 6. 最小计算伪代码

```python
g_even = grad(loss_even(theta, batch))
grads = []
for k in range(K):
    xi = iid2_signs(private_rng, batch_ids, task_ids, replica_ids)
    grads.append(grad(loss_iid2(theta, batch, xi)))
eps = stack(grads) - g_even
assert_mc_mean_compatible_with_zero(eps)

for noise_model in ordered_low_to_high_complexity:
    eps_tilde = noise_model.sample(private_rng)
    g_tilde = g_even + eps_tilde
    update = shadow_adam_step(theta, m, v, step, g_tilde, lr)
    compare(update, iid2_shadow_updates)
```

实际实现必须通过独立审查；不得直接把 `g_I-g_E` 原样注入对照噪声臂，否则只是代数重建 IID2，不是独立噪声控制。
