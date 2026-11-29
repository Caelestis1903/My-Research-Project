# 07｜执行 Runbook

## 0. 当前阶段

`PLANNED_NOT_EXECUTED`。本轮已完成研究设计，不允许自动启动训练。用户授权前不得改模型代码、启动训练、打开 Test 或创建后台运行器。

## 1. 执行前核验

1. 重新读取 main 的 `AGENTS.md`、01/02/03 AI 上下文；遵守不读取 `04_HUMAN_RESEARCH_REVIEW.md` 的约束。
2. 确认 main HEAD 是否仍为计划基线；若变化，比较变更文件并重新审查 source identities。
3. 核验 EXP075 报告、原始 run manifest、源文件 receipt、训练 checkpoint 与 optimizer state 的存在性和 hash。
4. 查验 EXP083 结束状态和 Test 访问计数；Test 仍保持封存。
5. 核验项目环境与 GPU 可见性；不能因为 AGENTS.md 记载了历史 GPU 状态而假定当前可用。

## 2. S0 实现审计

Codex 先定位 EXP075 的 canonical 训练脚本、数据加载、模型 factory、Adam 构造、EMA update 与 checkpoint 保存代码。输出逐项代码路径、行号、函数调用链和 blob/hash。确认随机符号只改变目标 view，任务 loss、样本权重、reduction、detach 与参数作用域不变。

若历史 source/checkpoint/Adam state 无法恢复，停止相应阶段并报告缺失；不得重训 EXP075 作为默认补救。

## 3. S1 梯度诊断

- 只用 Train batch；固定 row IDs 和模型模式。
- 先 K=64，按精度条件逐步增至 128/256。
- 每个 seed、checkpoint 独立估计，不把 K 次 view draw 当训练 seed。
- 统计均值差、global RMS、group/coordinate variance、分布形态与计算成本。
- 结果以 seed 为统计单位，跨 seed 报告均值、SD、95% paired/MC 区间。

## 4. S2 shadow update

- 真实 Adam state clone；每个噪声对照从同一 m/v/step 开始。
- 对照顺序 global → group → coordinate → low-rank/high-order → temporal。
- 前一层满足误差标准就停止后续层。
- 每个候选对照都独立生成噪声，禁止残差原样回放造成恒等操作。
- 记录每个 parameter group 的更新 RMS/cosine/distance、m/v 响应、局部预测变化。

## 5. S3 条件训练

只有 S2 有稳定结构差异且可转成独立噪声控制时才触发。执行前另行冻结：
- arm 定义及唯一变量；
- 是否复用 EXP075 已有轨迹；
- 独立噪声估计来源与 Train-only 防泄漏策略；
- 代码 hash/config hash；
- 资源和执行命令（必须复用仓库 canonical 命令；未知时先发现并报告，不臆造命令）；
- reviewer PASS/PASS WITH FIXES 及修复完成收据。

执行遵循当前 AGENTS.md 的前台监督约束；不得使用独立后台 Codex/driver/tmux/nohup 等历史上被禁止的方式。运行阶段用户授权后才开始。

## 6. 中断恢复与交付

每个原子诊断任务写 manifest 后再运行；按已完成快照恢复，不重复计算已验收输出。失败时保留 traceback、source/config/state hash、已完成 batch 与 RNG state。报告必须区分已完成诊断、未触发阶段、因文件缺失而不可执行阶段。最后更新报告和 01 索引，标记真实状态；当前计划索引始终是 `PLANNED_NOT_EXECUTED`，直到用户授权并实际完成。
