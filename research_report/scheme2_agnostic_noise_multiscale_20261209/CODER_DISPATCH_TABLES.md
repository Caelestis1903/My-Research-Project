# 阶段 2.1 调度与配对统计实施报告

阶段 2.1 的入口为 `dispatch.py stage21`。当前会话 runner 使用方案二专用解释器启动前台调度。三个冻结臂分别运行 2022–2026 五个种子，M3 五条轨迹在原进程执行 E5/E15/E30 诊断。完成矩阵后，runner 通过 `build_tables.py` 重算表格和路由。方案二正式任务计数在实现阶段为 0，Test 访问为 0。

## 资源与恢复

调度从 EXP086 的前台监督器复用进程锁、父进程死亡信号、按 GPU UUID / PID 采样和 attempt 收据。每张卡分别检查当前整卡显存占比 <85%、当前功耗占比 <85%、当前主机 RAM 占比 <90%。候选新进程启动后立即重新采样，同卡的 CUDA 驻留可见后继续准入。外部作业计入整卡占用、功耗和物理余量。本会话所属 PID 单独计入每卡 8,192 MiB 上限。

每卡物理 fit 使用驱动 free 与 CUDA 实测可用总量减当前占用中的较小者。M3 的启动预算取 EXP085/086 全进程实测包络 976 MiB，加两份模型、当前验证批双路六塔 logits、64 份 FP64 模型大小的诊断工作区与一份历史验证 allocator 峰值 692,060,160 字节。M3 与 HG 的实际模型加 buffers 分别为 6,457,016 和 5,067,592 字节。HG 从历史完整进程 502 MiB 加两份模型及 logits 计算。两臂初始完整进程上界为 2,439 和 512 MiB。采样得到的更高值即时更新该臂预算。当前显存、功耗、PID 驻留、阶段、准入原因与重试写入 `runs/dispatch.events.jsonl`。

调度检查控制工作树、方案二工作树的停止文件及当前前台信号。停止后等待存活 worker 完成其单步或 draw，保留数值收据。重新运行同一阶段时验证已有完成收据，未完成任务从同种子新 attempt 重放。CUDA OOM 记录错误、GPU 与请求量，在物理与会话容量可满足实测新需求时，以原 batch 再试。重复 OOM 交由前台 runner 排查。

## 表格、历史数据与晋级

当前输入要求每臂五个种子、每 readout 50 个不同轮次、完成回执中的 CSV SHA-256、逐轮原始 JSON 和完整训练身份。每条轨迹核对 1,960 次更新与 E50 终点的 98,000 次更新；峰值轮次以完整精度选首个最大值。实现发布独立选点、E10/E50 的六格、域、任务、总体、Traffic 和 Pooled 结果、支持与同轮训练损失，另给出全 50 轮逐种子同轮差。配对表保留构成每个差值的读出及轮次、均差、样本 SD、df=4 的双侧名义 95% CI、方向胜数和五个留一均差。HG 两个 WD 臂输出同比、四项 WD×读出交互及对照基线。

EXP085 与 EXP086 分别使用归档提交 `ece7133ad3f262d99ea72a8ed3604496dbcdacbb` 和 `872037a92ed70f0751736646745cdcf3f79316f0` 的逐种子专用 Validation 收据。EXP068/069 使用设计锁定的两个专用 Validation 曲线文件。EXP068 的部分历史行由总数减正例重建负例数，历史 HG 曲线未登记的训练损失保留为空。重放审计逐轮保留 Online/Fast 模型摘要是否匹配及最大逐指标差值。

S2 从 15 个锚点接收五个动作的实测 Validation 结果，核对 E1 批次身份、锚点参数状态保护、K 及实际动作次数。每个种子内先等权平均 E5/E15/E30，再计算 G、P、P−0.70G 与 d1 两任务均差 J，五个 seed 构成置信区间。逐锚点保留 S1 结果、精度、资源与原始文件。完成记录不齐时路由为技术待定。完整结果输出 A/S2 晋级、明确 STOP 或 NO_PROMOTION；晋级记录列明条件 2.2 控制臂、主读出、优化器和预期条数，条件训练仍需另行冻结与审查。

## 检查

使用项目锁定 Python 3.13.5 运行 `check_dispatch_tables.py`。CPU 人工标量覆盖 15 个注册任务、当前门槛边界、8,192 MiB 精确等于上限、缺失分配回执、物理可用容量、独立峰值与同分顺序、逐轮配对、四项交互、负 G、70% 等号、d1 CI、A 的两个入口、明确 STOP、NO_PROMOTION 与技术待定。检查通过。历史读取器的完整覆盖检查返回 55 组 readout×seed 曲线、10 份历史 manifest 和 10 份完成回执。专用环境在本报告首次生成时仍由 Conda 克隆，正式训练和 GPU 实测归 RUN 阶段。

| 文件 | SHA-256 |
| --- | --- |
| `dispatch.py` | `56655328ae00f33a0aa59487acbcbde8f91a865a188978d6a43dfd0aac2235de` |
| `build_tables.py` | `adda10a001cd479e89523b4aea5a857a06d9b4cd7531ec42792a8dec49df5b4f` |
| `check_dispatch_tables.py` | `712f447246c31c3ac03fa45ee50bbaab88fc052b672d8132eaa3c05ce4649a7e` |

[设计规范](DESIGN_SPEC.md) · [调度](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py) · [制表](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py) · [CPU 夹具](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_dispatch_tables.py)
