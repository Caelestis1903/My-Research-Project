# CODER IMPLEMENTATION REPORT

Phase 1 移除了 8 GiB 调度规则。准入按卡检查当前整卡显存和功率低于 85%，并检查候选进程与活跃进程的剩余增长能否放入当前可用显存。当前及预估主机 RAM 须低于 90%，运行中主机 RAM 达到 90% 时释放最新 worker。实测 PID 驻留用于遥测与选卡排序。 [调度实现](../../experiments/direction_a_phase1_20261208/dispatch.py)

发生 CUDA OOM 后，调度器按设备 UUID 对照 CUDA 驱动报告的可用总容量。需要量超过所有卡容量时记录失败。可放入的重试继续使用原配置，等待目标卡具备实际空余并满足同卡隔离条件。Stage 1A 表格验证接受当前源码和 `5ba645fcf`、`6ceb49857` 两版的完整源码映射及固定摘要。历史映射仅适用于 2022–2024。 [回执验证](../../experiments/direction_a_phase1_20261208/build_tables.py)

`check_dispatch.py` 与 `check_tables.py` 通过。覆盖 8 GiB 以上准入及驻留、85% 边界、物理空间与主机 RAM、OOM 跨卡重试及超容量失败、两版历史回执和混合源码的拒绝。两个 CLI 的 `--help` 与 `git diff --check` 通过。CUDA 容量与进程管理通过 CPU 测试替身验证，真实设备路径由独立审查后投入调度。
