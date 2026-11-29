# 06｜Codex 实现规范

**当前只交付设计，不执行。** Codex 只有在用户明确授权后，才可进入实现阶段；不得自行启动训练或后台 agent。

## 1. 必须检查的仓库文件

已核对的 main 路径及 blob：
- `m3oe/MDMTRec/models/multi_domain/model.py` — `e2b46e71001b2e0f53681fd5c30872806af4a3db`
- `m3oe/MDMTRec/basic/layers.py` — `4ab4486e5844e60a257401d489df1c9f8863bcd4`
- `m3oe/MDMTRec/trainers/ctr_trainer.py` — `2d205fb50da6f506cc46ad9c23652c8c3d9e0457`
- EXP075 计划：`research_plans/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/CODEX_EXECUTION_PLAN.md`
- EXP075 补充：`research_plans/26-11-16_augmentation_gradient_momentum/astra_cycles/cycle_01/DESIGN_COMPLETENESS_ADDENDUM.md`
- EXP075 报告：`research_reports/task_axis_even_views_20261116/REPORT.md`
- EXP083 执行入口/模型 factory：从 `artifacts/three_directions_20261128/RUN_MANIFEST.json`、A1/B1 runner report 和 source receipt 定位并记录，不得凭文件名猜测。

## 2. 已观察到的模型实现事实

当前 model.py 的 M3oE 路径含 embedding lookup、shared/STAR 表示、shared/domain/task experts、task-domain gates 和 task towers。Gate 输入使用 `emb.detach()`。Tower 使用 LayerNorm；文件中 BatchNorm 是注释状态。layers.py 的 EmbeddingLayer 负责 sparse/sequence embedding lookup 与 dense/sparse 拼接。必须再对 canonical v3 factory 和 EXP075 训练 source 做完整调用链检查，不能把当前 model.py 的某个类自动等同于历史 EXP075 实际实例。

CTRTrainer 是旧的通用 trainer，使用 BCE、`loss.backward()`、optimizer.step；其逻辑包含额外 loss-weight optimizer。不得未经核验就把它当作 EXP075 canonical trainer。实际 Adam 更新入口应从 EXP075 source receipt 和 EXP083 canonical run manifest 定位。

## 3. 模块边界（建议新建独立诊断模块）

建议在 EXP075 对应 research/artifact 子目录新增只读诊断脚本，不修改模型训练路径。最终文件名由 Codex 在 S0 审计后决定，并写入实现报告。模块至少包括：

- `SnapshotLoader`: 校验 checkpoint、Adam state、EMA state、step、config、data/batch identity。
- `FixedBatchGradientSampler`: 固定 row IDs 与模型状态，执行 canonical EVEN 和 IID2 梯度。
- `NoiseStatistics`: 流式估计均值、全局 RMS、组级/逐坐标方差、分位数、偏度/峰度、可选低秩 sketch。
- `ShadowAdam`: 在复制的 m/v/step 上进行一步或多步虚拟更新；不写回真实状态。
- `NoiseControls`: 独立采样 global Gaussian、group Gaussian、coordinate Gaussian；高阶/时间结构仅条件触发。
- `AuditReport`: 保存 manifest、统计量、误差、区间、计算成本与决策。

## 4. 梯度分组

先从真实模型 named_parameters 和历史 EMA 参数组归因中自动导出组映射。至少分别记录：
- embedding parameters；
- shared/STAR/skip parameters；
- shared experts；
- domain/task experts；
- gates；
- task towers；
- other/uncategorized。

不能用参数名硬编码到模型不存在的模块；每个参数必须唯一归组，汇总参数数、元素数、梯度稀疏率和缺失梯度比例。

## 5. 梯度估计与噪声生成

- 对每次 view draw 使用独立的 private RNG stream；不消耗 dataloader RNG 或 global RNG。
- 固定 batch 和所有非 view stochastic state。若模型中有 dropout/随机层，先冻结或精确配对其随机状态；若无法做到，单独分离并报告。
- `g_even` 由 canonical even loss 计算；`g_iid2[k]` 通过源定义的 forward/loss 计算。
- `eps[k] = g_iid2[k] - g_even` 仅用于估计和诊断。
- 对照噪声必须从独立 RNG/独立估计统计量生成；禁止直接设置 `g_control = g_even + eps[k]` 并声称是独立噪声控制。
- 估计使用流式 Welford/分块累积，避免保存 K×P 全量梯度。需要保留经验残差时，限制为经审计的 Train-only 小样本缓存，并清除 batch/row identity。

## 6. Shadow Adam 计算合同

输入：`theta, exp_avg, exp_avg_sq, step, lr, betas, eps, weight_decay, maximize/amsgrad flags (if used)`。这些必须从 checkpoint 和 optimizer param_groups 读取，不写死默认 Adam 参数。

输出：
- `m_next, v_next`；
- bias-corrected moments；
- `delta_theta`；
- 更新 RMS、方向 cosine、relative L2；
- 每参数组统计；
- 局部函数变化。

若实际 optimizer 使用 coupled weight decay 或其它参数组差异，按源实现复现；不要默认用 AdamW 替换 Adam。对同一个 checkpoint，每个控制噪声从相同 state clone 起步。保存更新前后 state hash，确认 shadow 计算没有污染原状态。

## 7. Checkpoint 与 RNG 身份

每份诊断记录：
- repository HEAD、source commit/blob SHA、source file SHA256；
- model/config/data split hash；
- seed、epoch、global step、batch row-ID digest；
- model state hash、Adam state hash、EMA state hash；
- private RNG key/algorithm/version；
- PyTorch/CUDA/Python 环境；
- 参数组 mapping hash；
- MC K、统计量误差和采样停止原因。

历史快照缺 Adam 状态时，禁止用零状态替代并称为“真实 Adam 更新”。可输出梯度诊断，但 S2 标记不可执行。

## 8. 单元测试与验收

必须先通过：
1. even/iid2 零扰动或全零 delta 时与 clean source exact identity；
2. Monte Carlo 梯度均值在数值容差内与 EVEN 一致；
3. 梯度差分/有限差分或 autograd 数值检查；
4. 同一 RNG key 可复现，不影响 loader RNG；
5. 独立 RNG stream 之间不串扰；
6. ShadowAdam 与 PyTorch 原优化器一步结果在实际超参下对齐；
7. shadow 更新不改变原模型/optimizer/EMA 状态 hash；
8. global/group/coordinate 噪声统计匹配误差单元测试；
9. checkpoint restore 与真实 step 计数一致；
10. smoke test 只使用少量 Train batch，不运行正式 epoch。

实现后必须输出 implementation report 与独立 reviewer verdict。Codex 不得把测试通过描述成研究假设成立。
