# 03｜research-refine：DTH-PU 方法精炼

## 1. 设计原则与可用对象

先由 Codex 对 canonical objective 做 cell-wise gradient closure。令六格集合 `C={(d,t): d=0,1,2; t=0,1}`。对当前 batch 中有效 cell c，计算该 cell 的 mean loss `L_c` 及梯度 `h_c=∇_{θ_shared} L_c`。从真实 canonical Sample objective 推导权重 `π_c`，使：
`g_global = Σ_c π_c h_c = ∇_{θ_shared} L_canonical`。
`π_c` 不得由域规模猜测或手工平均；必须由现有 loss reduction、batch composition 和目标定义精确导出。

对于缺失 cell，保留其未激活状态；不能用零张量伪造一次 Adam step。共享参数集合 `S*` 是运行时满足至少两个 cell 对其有非 None 梯度的参数；参数组由真实梯度支持决定，不能只靠名称。其余参数沿用原生 canonical Adam。

## 2. 状态组织

对每个 `p∈S*`，维护四类状态：
- Global：由 `g_global` 更新；
- Domain：三个域梯度 `h_d=Σ_{t}π_{dt|d}h_{dt}` 更新；
- Task：两个任务梯度 `h_t=Σ_{d}π_{dt|t}h_{dt}` 更新；
- Cell：六个 `h_{dt}` 分别更新。

每个状态均维护 Adam 的一阶矩、二阶矩和独立有效更新时钟。Adam 参数初值与 canonical 基线一致：β1=.9、β2=.999、eps=1e−8、lr=.01、coupled WD 按数据集原设置；但所有状态的时钟必须按各自来源实际支持推进。

对任一层级状态 x，定义 bias-corrected Adam update：
`U_x = mhat_x / (sqrt(vhat_x)+eps)`。
对每个 cell c=(d,t)，构造两因素分层更新：
`U*_dt = U_0 + λD(U_d-U_0) + λT(U_t-U_0) + λDT(U_dt-U_d-U_t+U_0)`。
最终共享参数更新：
`Δθ_p = -η Σ_{dt} π_dt U*_{dt,p}`。
其中 λD、λT、λDT∈[0,1]，训练前固定候选网格。三个系数分别控制域主效应、任务主效应和域任务交互更新的注入。若某来源在当前 step 缺失，使用其上一次有效状态，不推进该来源时钟；如果其状态从未初始化，则该层级在当前 cell 的组合中回退到可用父层级并记录 fallback。

这一定义有明确退化点：
- (0,0,0)：所有 cell 使用 U0，严格等于全局 Adam；
- (0,0,1)：全 cell 更新 U_dt，等价于六格独立 Adam 更新的原始目标权重聚合（CAA）；
- (λD,0,0)：只启用域级更新；
- (0,λT,0)：只启用任务级更新；
- (λD,λT,0)：域和任务主效应，不启用 cell 交互。
各退化点必须用单元测试和虚拟更新证明。

## 3. 为什么不是普通 EMA

对所有来源用同一 β 做线性 EMA 再按 π 聚合，会严格还原 aggregate-gradient EMA。本方法不是这个操作：每个来源独立维护 `v_x=β₂v_x+(1−β₂)h_x²`，并先经各自 `sqrt(vhat_x)+eps` 预条件；再对不同层级的预条件更新做组合。由于平方、平方根与跨来源求和不交换，通常不退化为普通 Adam/EMA。若实测梯度支持或权重导致数值退化，必须承认并采用简单方案。

## 4. Coupled weight decay

为保持 Adam 语义，必须定义 weight decay 如何进入层级状态。对每个 shared 参数，canonical 全局分支严格复现源 optimizer 的 coupled WD。来源分支不得把完整参数 WD 重复加六次。主设计采用：
- 每个来源梯度状态仅接收数据梯度 `h_c`；
- WD 只进入全局锚点 `U0`；
- 层级差分项 `U_d-U0`、`U_t-U0`、`U_dt-U_d-U_t+U0` 使用纯数据梯度状态；
- 若此设计导致 WD 与来源状态尺度不匹配，必须在方法比较中加入“所有层级共享同一 WD 注入”对照，不得静默重复 WD。
这是主方法的冻结定义；不允许每个来源都加入一次相同 WD。

## 5. 伪代码

```python
for batch in loader:
    cell_losses = canonical_cell_losses(model, batch)
    pi = derive_exact_canonical_weights(cell_losses, canonical_objective)
    grads = grad_each_active_cell(cell_losses, shared_candidates)

    assert_close(sum(pi[c] * grads[c]), canonical_shared_gradient)

    update_global_adam_state(g_global, wd_once=True)
    update_active_domain_states(weighted_domain_gradients(grads, pi))
    update_active_task_states(weighted_task_gradients(grads, pi))
    update_active_cell_states(grads)

    for p in shared_scope:
        for c in active_cells:
            U_star[c,p] = U0[p]                 + lamD * (Ud[c.domain,p] - U0[p])                 + lamT * (Ut[c.task,p] - U0[p])                 + lamDT * (Ucell[c,p] - Ud[c.domain,p]
                           - Ut[c.task,p] + U0[p])
        delta[p] = -lr * sum(pi[c] * U_star[c,p] for c in active_cells)
        p.add_(delta[p])

    native_adam_step_for_non_shared_parameters()
    update_fixed_parameter_ema_once()
```

Codex 必须根据原训练事务的真实顺序实现，不能把伪代码字面复制成两次 optimizer.step；所有参数只更新一次，global Adam state 是 shadow/anchor，不得再对共享参数提交第二次原生更新。

## 6. 简单替代与备用算法

CAA：`Δθ=-ηΣ_cπ_c U_c`，即 λD=λT=0、λDT=1 的明确端点。它是最强简单替代；若 DTH-PU 无法超过 CAA，则删除域/任务层级分解。

另一个强对照是普通 global Adam（λ全零）。DTH-PU 的核心增量必须相对 global Adam + fixed EMA 与 CAA + fixed EMA 同时成立。

## 7. 推理和复杂度

优化器只改变训练过程，推理仍使用原 M3oE 参数，不增加推理时计算。状态量：S* 中每个参数维护 global 2 tensors + 3 domain×2 + 2 task×2 + 6 cell×2，共 24 个 FP32 moment tensors；但 domain/task/cell states 可在 sparse active 参数上按支持注册。实际显存必须由参数清单逐项计算，不可用模型总参数数直接估算。EMA 参数副本按原协议单独计。
