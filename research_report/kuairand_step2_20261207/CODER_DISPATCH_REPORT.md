# Step 2 前台 GPU 调度实现

实现文件为 `experiments/kuairand_step2_20261207/dispatch.py`，SHA-256 为 `b5ff5104f905f837c109edcae6394d3643fd41194c3718ce7b107a540bd30eff`。调度沿用 EXP085 的按 GPU UUID 查询整卡资源、按 PID 统计显存、按 attempt 保留标量的方式。每次调用处理一个阶段。各子进程从本版 `examples/` 运行，调用 `train.py` 时显式传入冻结数据根、模型、种子、50 epoch 及该臂超参数。

## Runner 入口

独立审查通过后，Runner 核对 Torch CUDA、nvidia-smi 和两处工作区的停止标记。在本 worktree 根目录分别执行各阶段。下列命令每次占用前台直到本阶段完成或停止。

```bash
cd /home_new/xzf/kuairand_diagnosis_20261205
s2_python=/home_new/xzf/envs/kuairand_step2_20261207/phase0-3-env/bin/python
"$s2_python" -B experiments/kuairand_step2_20261207/dispatch.py core
```

| 阶段参数 | 执行时点和队列 |
| --- | --- |
| `core` | 四个基础 M3 臂，各 5 个种子，共 20 条。 |
| `optional` | 表格程序生成 `preoptional/routing.json` 后调用，按 `run_dombal_perturb` 执行 0 或 5 条。 |
| `hg` | 主 agent 向用户发布 2.1 表和赢家后调用，读取 `stage21/routing.json` 的正则、平衡门槛和臂清单，执行 5 或 10 条。 |

## 资源和中断记录

- 两卡各自判断整卡当前显存、当前功耗和主机当前 RAM 的 85%、85%、90% 门槛。调度对同一 GPU UUID 上本会话训练 PID 的驱动显存求和，加入活动进程至已测峰值的剩余增量与候选的完整 PID 驻留。该合计上限为 8,192 MiB。物理 fit 使用驱动报告的 free MiB。外部作业计入整卡功耗、整卡显存和物理余量。
- 新臂初值分别取 EXP085 A1 的 976 MiB 和 A2 的 436 MiB。在真实正式进程完成首个训练、验证 epoch 后使用该臂全进程采样峰值，后续按观察到的更高值更新。每次启动仅一个进程，随后重新读取双卡和 PID。启动或首次测量待定时保护相应卡，另一张卡继续独立准入。实际硬件峰值由 RUN 记录。
- `runs/dispatch.events.jsonl` 记录 GPU UUID、逐 PID 全进程驻留、整卡资源、RAM、按卡准入判断和启动/退出状态。每个目标目录旁的 `attemptN.execution.log` 记录完整命令、训练标准输出和错误。
- USER_STOPPED、PAUSE_TRAINING、STOP_AFTER_CURRENT_REPORT 在控制库与运行库的根目录和本任务 artifacts/research_report/research_reports 目录生效。SIGINT、SIGTERM 和 SIGHUP 触发停止投放。调度将 TERM 发送给自己的子进程并等待其结束。训练入口负责已开始 epoch 的标量落盘。子进程与调度共享排他锁，调度异常死亡时由 Linux 传递 TERM。整机其他作业不接收这些信号。
- 重新调用会核对完成收据的臂、种子、epoch 数、行数、Test 计数和 CSV SHA-256，跳过完整轨迹。未完成轨迹使用新的 attempt 从 epoch 1 开始。CUDA OOM 记录失败时的驻留和申请量，在仅有该会话重试进程的卡上按原配置重试。其首轮完成后依据已测显存继续准入。重复失败保留日志并技术暂停。

## 基本核对

专用环境通过语法和 CLI 检查。临时静态夹具通过 20/0/5/10 条队列、正则参数、停止准入边界、8,192 MiB 可等于上限、可用物理显存、活动进程增量和 OOM 重试隔离检查。双卡模拟启动 20 个不同任务，每次启动均使用新采样。同一输出再次执行产生 0 条新增任务，损坏的完成表校验失败。以 `/usr/bin/true` 替换训练命令核对前台拉起、传递运行锁和新 attempt 编号。该阶段正式训练轨迹数为 0，Test 文件访问数为 0。
