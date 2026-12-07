# KuaiRand Step 2 运行记录

30 条新轨迹全部完成。阶段 2.1 完成 25 条，阶段 2.2 完成 5 条。每条执行 50 轮、98,000 次优化器更新，分别写出 Online 和 Fast 的 50 轮 Validation 标量。新训练合计 1,500 轮、3,000 条 Validation 记录。

阶段 2.2 按公布的路由执行 S2_HG_BEST_REG，使用 Perturb，种子为 2022–2026。最终汇总核对公布时的路由，阶段 2.1 九个文件的 SHA-256 均与调度前一致。路由 SHA-256 为 `be090518ec0120ae61cb595f2acc0461f066fda2e8cd78316d900f2a398e0104`。[阶段 2.1 路由](stage21/routing.json) · [阶段 2.1 主表](stage21/selected_summary.csv)

运行使用审查提交 279a4f30fcf8267684fcc278f988eff4294b45e2，专用环境为 Python 3.13.5、Torch 2.9.0+cu126。阶段 2.2 启动前，Torch 确认两张 RTX 3090 可用，两处工作区均无本任务的活动停止标记。[实现审查](REVIEW.md)

## 调度与资源

时间为中国标准时间（UTC+08:00）。显存为采样时同一卡上本会话 PID 的驻留总量。

| 阶段 | 轨迹数 | 开始 | 完成 | 调度墙钟 | GPU 0 MiB | GPU 1 MiB |
| --- | ---: | --- | --- | --- | ---: | ---: |
| core | 20 | 2026-12-07 17:10:11 | 2026-12-07 20:13:58 | 3:03:47 | 7,808 | 7,840 |
| optional | 5 | 2026-12-07 20:14:19 | 2026-12-07 21:49:25 | 1:35:06 | 2,970 | 1,980 |
| hg | 5 | 2026-12-07 21:52:38 | 2026-12-08 03:41:54 | 5:49:16 | 0 | 2,510 |

基础阶段有 216 次待投放采样达到主机 RAM 90% 门槛，首次为 17:40:24，末次为 18:40:41，最高 95.65%。调度暂停新增并继续监护已启动的进程。

阶段 2.2 五条轨迹均在 GPU 1 运行，单进程最高采样驻留为 502 MiB。三阶段均首次执行成功，调度错误、CUDA OOM 重试和中断均为 0。[调度日志](runs/dispatch.events.jsonl)

## 轨迹实测成本

按臂合计其五条训练轨迹，单位为小时。Online 和 Fast 的共享训练耗时按轨迹只计一次。

| 臂 | 训练 | Validation | 轨迹墙钟 |
| --- | ---: | ---: | ---: |
| S2_M3_WD | 6.826 | 0.153 | 7.063 |
| S2_M3_TRUST | 6.694 | 0.127 | 6.902 |
| S2_M3_PERTURB | 9.773 | 0.152 | 10.012 |
| S2_M3_DOMBAL_TRUST | 6.686 | 0.130 | 6.895 |
| S2_M3_DOMBAL_PERTURB | 6.954 | 0.135 | 7.223 |
| S2_HG_BEST_REG | 23.474 | 5.051 | 28.600 |

阶段 2.2 逐种子时间以分钟计。

| 种子 | 训练 | Validation | 轨迹墙钟 | 完成收据 |
| --- | ---: | ---: | ---: | --- |
| 2022 | 276.06 | 60.40 | 338.46 | [收据](runs/S2_HG_BEST_REG/s2022/attempt1/_SUCCESS.json) |
| 2023 | 281.24 | 62.10 | 343.88 | [收据](runs/S2_HG_BEST_REG/s2023/attempt1/_SUCCESS.json) |
| 2024 | 284.16 | 59.77 | 344.62 | [收据](runs/S2_HG_BEST_REG/s2024/attempt1/_SUCCESS.json) |
| 2025 | 282.37 | 61.40 | 344.66 | [收据](runs/S2_HG_BEST_REG/s2025/attempt1/_SUCCESS.json) |
| 2026 | 284.58 | 59.37 | 344.39 | [收据](runs/S2_HG_BEST_REG/s2026/attempt1/_SUCCESS.json) |

## 交付与校验

30 份完成收据与调度 PID、1,500 份逐轮 JSON、Validation CSV SHA-256 和成本表逐项对应。最终长表含 3,750 条 Validation 记录。成本表含 40 条独立轨迹，其中 30 条 Step 2 新轨迹和 10 条 EXP085 历史轨迹。30 条新轨迹的 Test 访问计数均为 0，训练输出目录未写入权重或 checkpoint。

[Validation 长表](validation_epochs.csv) · [峰值主表](selected_summary.csv) · [逐种子选点](selected_seed.csv) · [阶段汇总](stage_summary.csv) · [逐种子阶段表](stage_seed.csv) · [配对汇总](paired_summary.csv) · [逐种子配对](paired_seed.csv) · [轨迹成本](trajectory_costs.csv) · [最终路由](routing.json)

