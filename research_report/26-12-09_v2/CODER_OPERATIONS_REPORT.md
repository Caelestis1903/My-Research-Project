# CODER IMPLEMENTATION REPORT · 阶段 1.1 运行与汇总

## 实现

- `provenance.py` 复用 EXP085 的只读输入验证，补验 Train 域任务正例数。逐条比对 EXP085/086 原始提交中的 manifest、成功收据、Validation CSV 和 50 个轮次 JSON 的 SHA-256。按冻结 Train 行 ID 复算 250 个自然行序摘要，并逐轮与两组参照核对。校验记录身份、六格覆盖、训练预算、双读出选择及全精度选点的模型摘要。调度器持久化历史验收收据，单条 worker 启动时复验对应 seed 的两条历史轨迹。
- `dispatch.py` 前台监督固定四臂 × 五种子队列。启动前检查版本环境、CUDA、冻结输入及历史记录。每张 GPU 按当前显存和功耗均低于 85%、主机 RAM 低于 90% 的条件独立放行。对每卡会话内 worker 按完整 PID 显存和训练及验证的 CUDA 分配器高水位核算 8,192 MiB。每次启动后重新采样。首条同臂同卡训练及 Validation 校准结束后，用实测峰值判断能否并发。CUDA OOM 时保留原批大小，按测得的需求与可用容量重试独立 attempt。保留资源、放行、暂停、重试及退出事件。
- `build_tables.py` 验收每臂每 seed 的唯一完整轨迹，生成逐轮、E10／独立峰值／E50 端点、逐 seed 配对、五种子统计、运行成本和域属性表。配对表含两个读出、六格及域／任务指标、选峰轮差、样本 SD、名义 95% CI、严格胜数及去一均值。配对阈值使用原始序列化指标的十进制差值。显式传入 `--gates` 时输出 STOP、剂量、组合、STAR、三个 KuaiRand 门和 MovieLens 候选状态。条件分支等待其前置结果时标为 `DATA_INSUFFICIENT`。

## 检查

- 读取冻结输入并完成两组各五种子的历史预验。530 个文件与原始 Git blob 匹配，250 个自然行序摘要与两组历史记录逐轮匹配。临时目录中的汇总覆盖 1,000 个授权读出轮次、60 个参照端点和 72 条域任务属性及参照记录。
- `check_operations.py` 通过构造标量验证 STOP、K005、组合、STAR、KuaiRand 晋级以及 EMA 额外增量的边界。资源检查覆盖实际利用率阈值、各卡独立决策、会话内进程峰值、启动校准、OOM 容量判断及固定批大小。
- 训练 coder 使用两个 50 轮模拟输出核对真实 worker 与验收器的接口，覆盖 G-D0 和路由臂的身份、逐轮 JSON、CSV、诊断字段、资源字段及选点。
- Stage 1.1 正式运行命令为 `python -B -m experiments.scheme1_decoupled_anchor_20261209.dispatch 1.1`。完整原始轨迹交接后，从同一 checkout 用 `python -B -m experiments.scheme1_decoupled_anchor_20261209.build_tables --gates` 生成门控记录。两条命令使用设计指定的版本环境。

## 待审查与运行验证

正式 20 条轨迹及 GPU 实际并发由独立审查后的 runner 验证。历史文件、表格和模拟资源检查使用 EXP087 环境完成，Scheme 1 专用环境由协调端安装。
