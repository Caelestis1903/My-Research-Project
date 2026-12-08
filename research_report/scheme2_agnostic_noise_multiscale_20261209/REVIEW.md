# 方案二阶段 2.1 实现复核

## 1. 结论

**FAIL。阶段 2.1 暂缓正式 GPU 启动。** 注册训练路径、读出实现和诊断计算通过静态复核与 CPU 检查。S1 精度状态会改变 B 门结论，M3 首个诊断的显存标定和数值回放的双入口判据也需要修正。

复核依据为设计稿 SHA-256 `38ddb502192a078653d2bcf7ad2ce2aa4d421caddc31a819a5b69bde4e3abce9`、宏观设计、GB18030 启动规范及三个实施报告。结论来自实际源码和复现检查。 [冻结设计](DESIGN_SPEC.md) · [宏观设计](/home/xzf/Code/phase0-3/research_plans/26-12-09_scheme2_agnostic_noise_multiscale/MACRO_DESIGN.md) · [启动规范](/home/xzf/Code/phase0-3/g_start.md)

## 2. 逐项核验

| 要求 | 核验结果 |
| --- | --- |
| 2.1A 正常入口及 15 × 50 | `dispatch.py stage21` 枚举 3 臂 × 5 种子，从版本 `examples/train.py` 进入 worker。配置锁定 50 轮、1,024 自然批、116 尾批、每轮 1,960 步及每条 100,306,600 行。两 HG 臂评估批 512，M3 为 40,960。源码及本地 CPU 检查支持上述约束。 [调度](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py) · [配置](../../experiments/scheme2_agnostic_noise_multiscale_20261209/config.py) · [训练入口](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L62) |
| 原生基线、RNG、标签及 buffers | M3 进入 EXP086 clean WD 更新，HG 进入 EXP085 原生双任务 BCE-with-logits 和两项辅助损失。HG 保留原配对标签、全有效 mask 和域 token 偏移，两个 WD 臂共用同一训练入口。FP32 与禁用 TF32 沿用源设置。CPU 核对两主干的全部五种子初始化及 E1 行序，并核对加入读出前后的参数、Adam、影子与 RNG。运行中每轮检查历史行序。归档回放与汇总的数值接收判据有差异，见第 3 项。 [训练路径](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L62) · [源接口检查](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_training.py) |
| 读出与对照 | Fast=.999、Slow=.999875，逐真实步调用源 EMA 操作并复制在线 buffers。旧 `ema_equiv` 从历史回执另行核验。MS-Param 均值覆盖所有具名参数，以同轮 online buffers 推理。M3 从六塔最后一个 Linear 按 `task * 3 + domain` 取 logit 并检查原概率一致。HG 直接返回 logits。等权 logit 和注册的 .7 敏感性读出使用同一批行，两次影子前向得到的 logit 被复用。 [读出](../../experiments/scheme2_agnostic_noise_multiscale_20261209/readouts.py) · [历史慢尺度校验](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py#L219) |
| 2.1B 活锚点与原版 G-D0 | 五条 M3 轨迹仅在 E5/E15/E30 末次真实 Adam 和 EMA 更新后调用 `audit_anchor`，对应 9,800/29,400/58,800 步。复用同种子 E1 首两个批的行序摘要。活跃 G-D0 调用 EXP069 单域原始实现委派的 `source_losses`，按 d0 mask 替换半数损失权重，按全批 `2B` 归一化。原生前向在 d0 向每个非路由稀疏字段加 Gaussian，梯度贯穿嵌入，RMS 幅度 detach。相同自然 RNG 固定 clean 和视图 dropout，私有 keyed RNG 区分 fit、g_ref、ISO、DIAG 和 bootstrap。κ=0、λ=0 和非目标域残差检查通过。 [锚点调用](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L150) · [G-D0 探针](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py#L287) |
| S1 与真实 Adam 虚拟步 | S1 维护 FP64 条件均值、未中心二阶矩、无偏中心方差、字段及两任务分组、SHA 坐标与独立控制。16 块 delete-block 检查使用 K=64/128/256。每虚拟动作恢复同一真实参数、buffers、native Adam 参数组和 per-parameter clock。V-EXACT 用 clean native 更新后从步前值重算正方差坐标，分母为 `sqrt(vhat + D) + eps`，canonical m/v 保持 clean。保留 `None`、显式零和惰性初始化的区别。ISO 使用 TRUE 独立抽样的共享中心残差范数，DIAG 用匹配方差；两者只加至共享作用组。真实梯度与状态校验、各动作全 Validation 与第二 Train 批读出贯通。精度状态到最终门的传播有缺陷，见第 2 项。 [诊断](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py) · [分母更新](../../experiments/scheme2_agnostic_noise_multiscale_20261209/preconditioner.py) |
| 统计与 2.2 路由 | 表格按未舍入 AUC 逐读出选首次最大，保留六格、域、任务、Traffic/Pooled、E10/E50 以及同轮配对。S2 的 G、P、J 先在种子内等权平均 3 锚点，再计算 5 种子均差、样本 SD、df=4 名义 95% CI、胜数和留一均差。A 的双入口、MS-Param 严格正差，以及有效 B 的 70% 与 d1 下界公式正确。正式 2.2 启动仍需独立冻结复核。 [制表及路由](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L206) |
| 数据、封存及回放来源 | 实际数据路径限定为冻结根；数组读取只涉及专用 Train/Validation 清单，KR 六个数组做文件和规范哈希双验，ML 六个数组做文件、规范哈希和行指纹核验。历史读取仅使用签定的 KR Validation receipts 和两个专用 Validation 曲线。EXP085/086 本地运行副本与历史闭包相符，RecStudio 和历史快照按冻结摘要校验。当前 worker、诊断和制表没有 Test 或 checkpoint 写读入口。执行闭包需绑定本次通过复核的调度与制表版本，见第 4 项。 [来源校验](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py) · [制表历史输入](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L135) |
| 调度、双根停止及成本 | 前台启动按当前各卡显存和功率 <85%、主机 RAM <90% 独立判断，并按会话 PID 执行 8,192 MiB 容量约束。物理 fit 使用驱动 free 和 CUDA 可用总量。调度检查工作树和控制根的停止文件，前台信号传给子进程，由 worker 发布数值进度，新尝试从同种子重放。代码记录训练、读出、S1/S2 与资源遥测。M3 首个诊断的同卡实测准入缺失，见第 1 项。 [调度](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L31) · [诊断收据](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py#L824) |

## 3. 缺陷与阻塞修正

1. **MAJOR · 首个 M3 诊断未隔离实测。** 宏观 §5 的离线诊断成本为预算参考，冻结设计 §7 另要求首次 M3 staged allocation 用单 worker 实测完整进程驻留，再准入同卡可能重叠的进程。调度随 PID 驻留可见即允许共驻，所谓 `diagnostic_allocation` 在锚点目录刚创建时触发，早于诊断分配。复现以当前驻留 976 MiB、E5 尚未测量的 M3 进程调用准入函数，同卡 HG 获得 `admit`。此时 2,439 MiB 是估计，不能证明 E5 的全进程驻留与同卡 8,192 MiB 限制。修正应在首个可能重叠的正式分配前，从单进程的代表性分配实测 S1/S2 峰值并写明样本、阶段和完整 residency。可以使用独立机械分配标定，同时按当前门继续调度其他卡。以可复现夹具验证同卡未标定、已标定、另一卡独立及超过会话容量四种情况。 [准入](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L81) · [阶段检测](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L210)

2. **CRITICAL · S1 精度不足可产生确定 B 门，B 待定也会压住有效 A。** 宏观 §3 的显式适配依赖有效的固定状态证据，冻结设计 §5.3 与 §11 要求在精度不足时保留数据并标记待定。当前表格把 `PASS`、`S1_UNRESOLVED` 和 `DEGENERATE` 都作为普通完成锚点送入判定。CPU 复现中，15 份 K=256 且 S1 全部未达精度的收据仍产生 `S2=True`。单独调用路由传入 A 已通过、B 待定，得到 `TECHNICAL_PENDING` 和空 ML 矩阵。修正应保留 15 个已测 S2 动作和统计，把 S1 未达精度与确实缺失的响应区分，并在证据不足以裁定 B 时返回 B 待定及明确原因。零方差锚点保留其预定零方差语义及支持记录。独立发布有效 A 和其普通 Adam 分支资格，冻结审查保留执行授权。不得把 B 待定当成 B 失败以触发联合 STOP，也不得据此启动显式预调节。回归夹具须覆盖全精度、精度不足但观测值有利、缺失、零方差和 A 独立通过。 [诊断入表](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L320) · [输出门](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L371)

3. **MAJOR · Worker 和制表接受不同的数值回放。** 冻结设计 §7 要求对齐后的五种子曲线参与 A 门。worker 把 `device_uuid`、型号、CUDA 和 Torch 都纳入身份差，最终制表只比较后三项。复用冻结归档数据的 CPU 夹具仅改变一个设备 UUID 和一个模型摘要，保留所有精确指标，worker 接受 `NUMERIC_REPLAY`，制表随后抛错。两个相同型号的 3090 都出现在历史收据中，当前逐卡运行允许跨卡安排同种子。统一真实训练入口和终表的字段、接受条件与回执，并保留构型、初始化、曲线容差及选峰闸。 [Worker 回放](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py#L119) · [制表回放](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L216)

4. **MAJOR · 当前版本的完整执行身份未绑定到审查。** 宏观 §2 要求启动前核验源码，冻结设计 §4.2、§7 和 §9 要求实际导入路径与源码闭包可追溯。现有历史闭包有硬编码摘要，本次 worker 则在每次进程中重新计算当前文件摘要；`dispatch.py`、`build_tables.py` 及其 EXP085 制表依赖不在本次执行闭包中。调度恢复只检查已有完成收据内部一致性，终表才拒绝混合 worker 闭包。部分完成后若修订代码，调度会跳过旧完成尝试并耗时执行剩余尝试，随后终表拒绝合并。开跑前由 runner 对照独立复核后的冻结摘要记录并验证实际启动、训练、诊断和制表闭包，绑定该身份到子进程和恢复检查；允许用显式的已复核运行清单完成。 [实际源码清单](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py#L73) · [恢复入口](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py#L128) · [混合版本检查](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py#L422)

## 4. 修正及执行验证

本次只写复核报告。使用项目锁定解释器运行 `check_training`、`check_dispatch_tables.py` 和 `pytest test_diagnostics.py`，均通过。独立调用实际 `worker.audit` 与原 M3 WD 模型，以人工小样本触发原生 Validation 回调，所有 33 个共享表可映射，K=16 的公式夹具完成 50 次回调，live 模型、Adam、EMA、模式、梯度和 RNG 摘要完全一致。第 3 节前三项另由最小 CPU 夹具复现。复核过程 Test 访问为 0。

## 5. 剩余运行风险

- 正式 S2 每锚点执行 `3K+2` 次完整 Validation，15 锚点合计 2,910–11,550 次，约 7.30–28.96 亿行。EXP086 seed 2022 的 Online + Fast 两次回调中位耗时约 1.99 秒。粗按单次 1 秒推算，仅此部分相当于约 48–192 设备分钟，另计梯度拟合、Adam 回放、指标 CPU 工作和资源争用。首个 M3 诊断须报告实测完整驻留、抽样透传和每动作吞吐，完整保留预注册 K、数据行与 15 个锚点。 [S2 评估循环](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py#L698)
- 复核的 CPU 检查使用项目 `phase0-3-env`。检查时方案二专用克隆目录尚无 `bin/python`。RUN 前核验克隆完成、依赖和 CUDA 可见性，再记录具体运行镜像、设备与来源摘要。

## 6. 启动资格

**暂缓。** 关闭第 3 节阻塞项，由独立复核确认并完成专用环境的启动检查后进入 RUN。阶段 2.2 和 Test 权限继续由冻结设计中的独立门控制。
