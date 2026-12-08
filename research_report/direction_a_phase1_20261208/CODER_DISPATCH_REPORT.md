# Direction A Phase 1 调度编码报告

前台调度入口为 `experiments/direction_a_phase1_20261208/dispatch.py`。参数 `1a` 验证冻结历史引用后，生成 D1–D5 × 2022–2024 的 15 条轨迹。参数 `1b` 重新验收 15 条完整轨迹及同 seed 配对，读取 `tables/stage1a/ruling.json` 中的命中臂，对每臂增加 2025、2026。空名单直接结束。

## 启动与恢复

正式运行须通过独立审查，由当前会话的 runner 执行对应阶段命令。两阶段均从注册的 `examples/train.py` 启动。数据、引用清单及 attempt 目录采用绝对路径；GPU 使用 UUID 隔离，进程内设备为 `cuda:0`。

```bash
/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python -B experiments/direction_a_phase1_20261208/dispatch.py 1a
/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python -B experiments/direction_a_phase1_20261208/dispatch.py 1b
```

两阶段共用 `runs/` 目录锁。子进程继承锁及父进程死亡时的 TERM 信号。再次运行同一命令时，调度器检查完成回执、身份、轮数、行数、零 Test 计数及 CSV 摘要，跳过有效完成项，并将中断任务从第 1 轮写入新的 `attemptN`。重复有效完成项会报错。阶段汇总另行核验指标、readout、配对及全部训练预算。

## 资源计量

- 每张卡独立检查当前整卡显存使用率和功率，二者均需低于 85%。整卡当前已用显存含外部任务及驱动。加入同卡在跑 worker 到实测峰值的剩余增量和候选完整 PID 需求后，总量须不超过 8,192 MiB，新增需求须能装入驱动报告的物理空余显存。
- M3 和 HG 的初始 GPU 需求分别为 976 和 436 MiB。首个新臂 worker 在完成第 1 轮两次 Validation 且获得非零驱动 PID 驻留采样前，所在卡暂缓追加。分配期观察到的更高值即时进入需求估计。每次启动一个进程后重新采样全机。
- 主机用 `MemAvailable` 计算整机已用 RAM。投放前加入两张卡上所有本会话 worker 到各自 RSS 峰值的剩余增量及新进程的预计 RSS，投放前后估计均需低于 90%。初始值取对应五份已发布回执的最大进程峰值向上取整，M3 为 1,683 MiB，HG 为 1,673 MiB。运行期读取各 PID 的 `VmRSS`、`VmHWM`，按臂更新最高值。
- 驱动和外部作业可在两次采样之间改变资源占用。采样发现整卡超过 8,192 MiB 时，调度器释放该卡最新的本会话 worker 后重新采样。主机已达 90% 时，同样优先释放最近启动的本会话 worker。中断的 seed 保留原配置并重新排队。每次采样、准入判断、PID、峰值、失败及重试原因写入 `runs/dispatch.events.jsonl`；各 attempt 的完整命令与标准输出写入同级执行日志。
- CUDA OOM 时从驱动实测驻留、错误中的进程占用及待分配字节更新需求，减少首轮重试的同卡重叠。单 worker 明确装不下或隔离复试再次产生同一 OOM 时记录技术失败。其余 seed 继续运行，阶段结束后以非零状态报告待处理项。信号与两个工作区的停止标记会关闭新增投放并回收本会话子进程。

## CPU 检查记录

2026-12-08 使用本版本 Python 执行下列命令，退出码为 0。

```bash
/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python -B experiments/direction_a_phase1_20261208/check_dispatch.py
```

检查覆盖 Stage 1A 的 15 个键、Stage 1B 空名单与非法名单、8,192 MiB 等号及超出 1 MiB、物理余量、85% 显存和功率边界、两卡合计主机增长量、90% RAM 等号、未测臂首轮阻塞、OOM 驻留更新及重复回执。另用临时目录模拟单卡外部占用升至 9,000 MiB，观察到一次本会话释放、一次同 seed 重试、一次完成，设置停止标记后无新增任务。

独立只读遥测取得 GPU 0／1 整卡占用 14,087／16,436 MiB，主机 RAM 51.12%。该次采样两卡均无准入空间。此编码阶段的运行范围为 CPU 检查与驱动查询，正式训练和峰值校准由 runner 执行。
