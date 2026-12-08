# Direction A Phase 1 · 调度口径修正编码报告

用户在 Stage 1A 启动后明确“8GiB只计算本次会话的任务占用”。该口径更新执行规格第 7 节和发布复审第 6 节采用的整卡 8 GiB 判定。准入按卡计算本会话活跃 PID 的实测驻留、这些 PID 到峰值的剩余增量和候选进程需求，合计上限为 8,192 MiB。优先检查本会话驻留较低的卡。外部显存计入当前整卡 85% 门控和物理空余判定。当前整卡功率低于 85%，整机当前及预估 RAM 低于 90%。运行期单卡本会话 PID 合计超过 8,192 MiB 时释放该卡最新 worker 并重采样。整机 RAM 达 90% 时执行原有回收。 [调度实现](../../experiments/direction_a_phase1_20261208/dispatch.py)

已启动的 15 个 Stage 1A 进程继续使用 `5ba645fcf` 的发布源码。汇总逐项比对 `run_manifest.json` 的源码映射。Stage 1A 允许发布版的两处文件摘要，且整组 SHA-256 必须等于发布复审记录中对应模型的摘要。现版运行使用现版完整源码映射，Stage 1B 补种回执须匹配现版。清单、完成回执和 CSV 继续以原始 `source_hash` 和 `trajectory_id` 验收。 [汇总实现](../../experiments/direction_a_phase1_20261208/build_tables.py) · [发布复审](REVIEW_R1.md)

## CPU 验收

- `check_dispatch.py` 通过。外部 GPU 占用为 9,000 MiB 时仍可在物理容量内投放。物理空余 1,300 MiB 恰好准入，1,299 MiB 暂缓。本会话预测 8,192 MiB 恰好准入，8,193 MiB 暂缓。模拟调度时实测本会话 8,192 MiB 不触发 GPU 释放，8,193 MiB 回收本卡最新 PID，RAM 达 90% 同样回收最新 PID。显存及功率 85%、首轮探测、OOM 重试及重复回执用例通过。
- `check_tables` 通过。两个模型均接受现版及 Stage 1A 完整发布版源码映射，拒绝混合版本、篡改引用摘要和用于补种 seed 的发布版映射。临时目录中的现版和发布版 50 轮合成回执均通过完整清单、CSV 与逐轮 JSON 验收。检查使用冻结 Validation 标量与合成数据，`test_access_count = 0`。
- 四个修改的 Python 文件通过 AST 解析，`git diff --check` 通过。运行期 GPU 行为由 runner 及独立 reviewer 验收。
