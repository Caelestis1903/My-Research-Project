# 方案二阶段 2.1 独立实现复核

## 1. 结论

**PASS。冻结的阶段 2.1 可以进入 RUN。** 上轮复核的 1 个 CRITICAL 和 3 个 MAJOR 均已关闭。独立核验的 `RUN_CLOSURE.json` SHA-256 为 `c911b90de25da3dcfe5ac259504d2bb8b7f04be80d27312638cb438c39d760fb`。复核逐文件重算 45 项摘要，并通过实际运行 verifier 的文件集合、导入位置和历史源码锁校验。冻结设计 SHA-256 为 `38ddb502192a078653d2bcf7ad2ce2aa4d421caddc31a819a5b69bde4e3abce9`。 [冻结设计](DESIGN_SPEC.md) · [上轮复核](REVIEW.md) · [运行闭包](RUN_CLOSURE.json)

## 2. 逐项核验

| 要求 | 独立核验 |
| --- | --- |
| 2.1A 训练与读出 | 正常入口接收 3 臂 × 5 种子，锁定 50 轮、自然批 1,024、尾批 116、每轮 1,960 步及原生验证批 M3 40,960、HG 512。M3 调原生 WD 路径，HG 保留原生双任务和辅助项，两个 HG 臂共享训练路径。Fast .999 与 Slow .999875 在真实 Adam 步后更新并复制 buffers。MS-Param 取全参数等权平均和同期 online buffers。M3 logits 按 task × 3 + domain 取值，HG 直接取 logits。两尺度输出同批复用，.7 仅用于注册敏感性。沿用上轮实际模型和 CPU 无反馈校验。 [配置](../../experiments/scheme2_agnostic_noise_multiscale_20261209/config.py) · [读出](../../experiments/scheme2_agnostic_noise_multiscale_20261209/readouts.py) |
| 2.1B 活状态、形状与梯度 | E5/E15/E30 在真实 Adam 和影子更新后使用固定 E1 的两个完整 Train 批。原版 G-D0 的视图残差只由 d0 贡献，按全批 `2B` 归一化，RMS 幅标 detach，梯度传至原嵌入。S1 以 FP64 记录均值、原始二阶矩及无偏中心方差。S2 复用真实 Adam 的参数组、逐参数时钟及原生更新语义，V-EXACT 只以 `sqrt(vhat + D) + eps` 改共享坐标分母，保留 canonical 矩。ISO 和 DIAG 仅作用于共享组。上轮的活模型隔离证据仍适用，本次重跑诊断公式与 CPU 流程检查。 [锚点](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L147) · [诊断](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py) · [分母](../../experiments/scheme2_agnostic_noise_multiscale_20261209/preconditioner.py) |
| 统计及对照 | 独立读出按全精度取最早最大 AUC，导出选点、E10/E50、逐轮配对、六格和汇总指标。S2 先在每种子内等权平均三个锚点，再以五种子计算样本 SD、df=4 名义区间、胜数及留一均差。保留 A 的两个进入判据、MS-Param 严格正差、B 的 70% 和 d1 下界判据。 [制表](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L213) · [阶段路由](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L411) |
| 数据、来源与发布 | 正式入口先核验本次闭包、历史代码与 RecStudio 源锁，再读白名单 Train/Validation。历史对照限签定的 KR Validation 收据及专用 Validation 曲线。完成、恢复及制表核验同一运行闭包。数值产物保留模型摘要及指标，权重和 optimizer 状态留在进程内。此次复核 Test 及混合分割数据访问均为 0。 [来源](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py#L122) · [完成与导出](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L464) |

## 3. 上轮阻塞项与关闭证据

| 原等级及问题 | 关闭证据 |
| --- | --- |
| MAJOR · 首个 M3 诊断与同卡进程重叠 | 调度隔离首个未标定 M3，另一卡按当前资源独立运行。调度从 E5 完整收据匹配种子、9,800 步、未变状态、PID、GPU 和闭包，取四段进程驻留与外部 PID 采样的最大值。测量后先复采样，再应用每卡当前显存、功耗 <85%、主机 RAM <90%、会话 8,192 MiB 和物理 fit。CPU 夹具通过未标定、已标定、另一卡、缺 S2 阶段及超容量分支。 [准入](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L108) · [实测接入](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L242) |
| CRITICAL · S1 精度不足能裁定 B、B 待定压住 A | 有完整响应但未达精度时为 `PRECISION_PENDING`，响应缺失为 `MISSING_RESPONSE`，可计算的动作和统计照常导出。零方差保留已测响应与原语义。A 独立通过时提出 15 条普通 Adam 的 ML 资格，待定 B 的预调节候选数为 0，联合 STOP 亦不成立。CPU 夹具覆盖 B 通过、负 G、精度待定、缺失和零方差，以及 A 独立通过。 [证据汇总](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L316) · [门值](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L411) |
| MAJOR · Worker 与制表的数值回放口径不同 | 在线与 Fast 的逐轮制表调用训练共用的 `worker.replay_epoch`，比较设备 UUID、型号、CUDA 和 Torch。保留行序、更新数、训练目标、指标容差、初始化与独立选峰校验。同型号仅 UUID 异动且数值容差满足时，两入口均接受数值回放。相同身份下的摘要异动和越界指标均被拒。 [训练判据](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L119) · [制表调用](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L223) |
| MAJOR · 执行与导出缺少独立冻结身份 | 调度预检和每次启动核验闭包，把已批准摘要传入实际 `examples/train.py` 子进程。Worker 在数据加载前核验该摘要，并绑定在清单、逐轮 JSON/CSV、轨迹身份和完成回执。恢复与制表使用同一完成验证器，拒绝旧版或缺闭包的完成项。终表清单记录闭包身份。独立微型夹具用真实 verifier 核验正常 M3 启动参数和环境传递，并确认错误摘要在任何训练数组加载前被拒。 [启动](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L159) · [Worker 预检](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L188) · [导出](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L74) |

## 4. 修正及执行验证

本次复核写入本报告。运行专用解释器的 `check_admission_revision.py` 和 `check_dispatch_tables.py` 均通过，`test_source_identity.py` 与 `test_diagnostics.py` 合计 5 项通过。正常训练入口的参数解析通过，两个工作区的调度停机标记均未触发。PyTorch 2.9.0+cu126 识别两张 RTX 3090。 [准入夹具](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_admission_revision.py) · [制表夹具](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_dispatch_tables.py)

## 5. 剩余运行风险

首次正式 E5 仍需实测 S1/S2 完整驻留和吞吐。每个锚点运行 `3K+2` 次完整 Validation，实际 K 决定总评估量。跨设备历史轨迹由 RUN 的逐轮数值容差及选峰闸确认。 [诊断循环](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py#L698) · [回放判据](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L119)

## 6. 启动资格

**允许当前会话 runner 使用上述独立批准的 SHA-256 作为 `SCHEME2_RUN_CLOSURE_SHA256` 从专用环境启动 `dispatch.py stage21`。** 2.2 的运行权限依赖分支冻结和独立复核。Test 维持封存。
