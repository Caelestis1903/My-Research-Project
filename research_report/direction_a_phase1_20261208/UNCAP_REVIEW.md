# Direction A Phase 1 · 取消 8 GiB 上限复审

## 1. 裁定

**PASS。** Phase 1 已取消 8 GiB 显存上限。当前双卡环境可使用更新后的调度器，历史 Stage 1A 回执可继续用于阶段验收。 [执行规格](DESIGN_SPECIFICATION.md) · [上次预算复审](BUDGET_REVIEW.md) · [编码报告](CODER_UNCAP_REPORT.md)

## 2. 逐项核验

| 要求 | 核验结果 |
| --- | --- |
| 取消固定上限 | Phase 1 的准入、运行期释放、失败重试和不可调度判定均移除了 8,192 MiB 条件。检查用例覆盖超过 8 GiB 的本会话准入和持续驻留。 [调度](../../experiments/direction_a_phase1_20261208/dispatch.py#L171) · [检查](../../experiments/direction_a_phase1_20261208/check_dispatch.py#L12) |
| 资源门槛 | 每张卡独立检查整卡当前显存和功率均低于 85%，同卡活跃进程预计增长与候选需求合计可放入实测空余。主机当前及预计 RAM 均须低于 90%，运行中达到 90% 时释放最新 worker 并重采样。首轮训练与 Validation 探测继续生效。 [准入](../../experiments/direction_a_phase1_20261208/dispatch.py#L171) · [RAM 释放](../../experiments/direction_a_phase1_20261208/dispatch.py#L313) |
| CUDA OOM 恢复 | 以进程驻留和失败申请估计需求。超出所有设备的 CUDA 可用总容量时记为失败，能放入时保留原训练配置、优先重试，并要求目标卡满足当前门槛、可用容量及同卡隔离。测试覆盖跨卡重试和超过全部卡容量的失败。 [容量查询](../../experiments/direction_a_phase1_20261208/dispatch.py#L149) · [恢复](../../experiments/direction_a_phase1_20261208/dispatch.py#L230) |
| 原运行回执 | 从 `5ba645fcf`、`6ceb49857` 的 Git blob 重算变更文件摘要，并验证 M3oE 与 HyperGate 的完整闭包。Stage 1A 接受两份完整历史闭包或完整当前闭包，混合文件和被篡改的闭包均被拒绝。快照中 12 份已完成回执通过完整校验，另有 20 份未完成清单通过来源和轨迹身份校验。17 份未完成清单来自 `5ba645fcf`，其余 3 份及已完成回执来自 `6ceb49857`。 [来源验证](../../experiments/direction_a_phase1_20261208/build_tables.py#L31) |
| 阶段入口 | `--stage 1a` 和 `--stage 1b` 均拒绝缺少完成回执的真实快照，在完整合成输入上均通过。1B 重验全部 15 个 1A 键，只对 Fast 门控命中的臂追加 2025、2026，并要求补种使用完整当前闭包。 [阶段入口](../../experiments/direction_a_phase1_20261208/build_tables.py#L441) |
| 研究协议 | 相对 `6ceb49857` 的程序差异限于调度、闭包验收及对应检查。五臂算法、张量和梯度路径、训练配置、冻结参照及门控直接沿用已审版本。验证读取范围为 Validation 回执与合成数据，所验运行清单的 `test_access_count` 均为 0。 [训练命令](../../experiments/direction_a_phase1_20261208/dispatch.py#L65) · [发布复审](REVIEW_R1.md) |

在该阶段的专用 Python 环境中，`check_dispatch.py`、`check_tables`、两个 CLI 的 `--help` 和 `git diff --check 6ceb49857` 均通过。将 `dispatch.py 1a` 入口指向临时目录后，真实 CUDA 驱动查询与 NVML 遥测按 UUID 对齐。两张卡的 CUDA 可用总容量均为 24,135 MiB，NVML 总显存均为 24,576 MiB。入口在完成首次准入判定时退出。

## 3. 偏差与缺陷

- **MINOR。** 若父进程将 `CUDA_VISIBLE_DEVICES` 限为单卡，CUDA 只返回该卡，NVML 仍返回两张卡，调度会按遥测缺失处理。复审实测的运行环境采用默认 CUDA 可见性，两卡均成功解析。 [遥测](../../experiments/direction_a_phase1_20261208/dispatch.py#L267)

## 4. 修正

本次复审新增本报告。代码修正数为零。

## 5. 剩余风险

外部进程可在两次采样之间改变资源占用，调度按实测状态和 OOM 恢复规则处理。已有调度进程继续执行启动时加载的版本，取消上限在更新后的入口生效。复审仅走到首次准入，跨卡 OOM 与主机 RAM 回收通过受控用例验证。

## 6. 运行准入

当前双卡环境可使用新版入口调度 Stage 1A 未完成任务。Stage 1B 由完整 Stage 1A 回执和既有 Fast 门控决定。
