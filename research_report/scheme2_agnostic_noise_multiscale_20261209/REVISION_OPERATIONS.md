# 阶段 2.1 调度修订实施报告

依据 [设计 §7](DESIGN_SPEC.md#7-实现统计与运行规则) 和 [复核第 1、4 项](REVIEW.md#3-缺陷与阻塞修正)，调度绑定首个 M3 真实诊断的实测驻留和通过独立复核的运行源码闭包。

## M3 诊断准入

未取得诊断测量时，M3 从同会话无共驻 worker 的 GPU 进入正式训练，并独占本卡的方案二准入直至首份完整 E5 收据。另一张卡按实时门槛继续调度，优先执行就绪 HG。若该卡空闲且无可准入 HG，可独立启动一个同样受隔离条件约束的 M3。

E5 收据需匹配种子、9,800 个真实更新、前后锚点状态、attempt 的 PID、GPU UUID 和运行闭包。`s1_allocated`、`after_s1`、`s2_first_validation`、`after_s2` 四个采样点均须具有正的进程级 MiB 数值。调度取这四个点与隔离阶段外部 PID 采样峰值的最大值，发布 `measured_diagnostic_peak`，记录阶段、每阶段驻留、完整收据路径和 GPU 快照。未取得完整阶段测量的锚点目录、E1 数据及启动预算均无法解除隔离。完整收据缺少必需的进程采样时暂停并报告缺失阶段。 [测量及准入](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py)

解除隔离前重新采样。之后每次按各卡当前显存与功耗 <85%、主机 RAM <90% 判断，再用既有启动预算与实测峰值的较大值核对本会话 8,192 MiB 及物理可用容量。启动新进程后立即复测，待实际 PID 驻留可见后继续同卡准入。恢复读取相同运行闭包的实测峰值和 OOM 重试收据。

## 启动和恢复身份

调度在启动检查核验独立冻结的 `RUN_CLOSURE.json`。runner 可用 `SCHEME2_RUN_CLOSURE_SHA256` 绑定独立复核记录中的清单摘要。调度在各次 worker 启动前复核当前清单及其文件，把摘要传给子进程并写入执行日志。恢复和完成检查均把同一摘要交给制表共用的 `load_attempt` 核验 `_SUCCESS.json`。摘要缺失或不同的已完成尝试会在调度 worker 前报错。 [调度](../../experiments/scheme2_agnostic_noise_multiscale_20261209/dispatch.py) · [共用完成检查](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py)

## 检查与待核验项

使用项目锁定解释器进行语法检查并运行 `check_admission_revision.py`，均通过。CPU 夹具覆盖 E1 或锚点目录不足以准入、S2 采样缺失、实测峰值合并、同卡解锁、另一张卡独立启动 HG 或 M3、当前门槛与 8,192 MiB 容量、恢复源不匹配及子进程环境传参。真实 S1/S2 驻留与吞吐由获准的 RUN 首条正式诊断测量。本次修订的 GPU 训练和 Test 访问计数均为 0。正式运行清单摘要由独立复核和冻结步骤发布。 [CPU 夹具](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_admission_revision.py)

| 文件 | SHA-256 |
| --- | --- |
| `dispatch.py` | `ad34d8a8b9ab1061aab3b5e903a996df8c1d3eba9318df240055032e1a076ed8` |
| `check_admission_revision.py` | `aa40b344e6cd28ec0dfd06615d77bec941d6d0e2b7501f2be92d8a97352152c8` |
