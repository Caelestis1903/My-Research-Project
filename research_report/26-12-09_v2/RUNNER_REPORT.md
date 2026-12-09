# EXPERIMENT EXECUTION REPORT · 方案一阶段 1.1

## 1. 实验 ID

`scheme1_decoupled_anchor_20261209`，KuaiRand-Pure 阶段 1.1。四个实验臂共验收 20/20 条 50 轮 Validation 轨迹。独立审查结论为 **PASS**。[设计规范](DESIGN_SPECIFICATION.md) · [独立审查](REVIEW.md)

## 2. Git 与运行环境

| 项目 | 实际记录 |
| --- | --- |
| 工作树 | `/home_new/xzf/scheme1_decoupled_anchor_20261209` |
| 分支 | `26-12-09` |
| Reviewed commit | `7dd88d9881c0c6ef7b4c327aaeeb6351fb27bd19` |
| 运行代码摘要 | `26d680aaa490e8349b5afb1fb6de988415dfc685581d7545cc9636aa40d360f5` |
| Python 环境 | `/home_new/xzf/envs/scheme1_decoupled_anchor_20261209/phase0-3-env/bin/python` |
| 软件与硬件 | Python 3.13.5、PyTorch 2.9.0+cu126、CUDA 12.6、两张 RTX 3090 |
| GPU 0 | `GPU-4ac4b341-3045-1093-fec3-492516863e5a` |
| GPU 1 | `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` |

## 3. 运行配置

- 冻结数据根为 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124`，Train 2,006,132 行，Validation 250,767 行。数据摘要为 `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`。历史参照为 EXP085 `A2_HG_SHADOW_EMA` 和 EXP086 `S2_M3_WD`，各五个种子。参照摘要为 `bee2aed49b4f16bc46ce4fe45b85228d9ffb7a6cb5298ef975489a6d986b2046`。[参照清单](reference_manifest.json)
- 底座为 `m3oe-fixed1-a1`。训练采用 FP32，AMP 与 TF32 关闭。每条轨迹 50 轮，Train batch 1,024，Validation batch 40,960，轮末短批 116 行。Coupled Adam 的学习率为 0.001，WD 为 0.00001，`betas=(0.9,0.999)`，`eps=1e-8`。专家和塔的 dropout 为 0.30，Fast EMA 的 `rho=0.999`。
- 每轮按 `PCG64(SeedSequence([seed, 1, 1, 1, epoch]))` 排列冻结训练行。每条轨迹有 98,000 次 Adam 更新和 98,000 次 EMA 更新，累计 100,306,600 行自然训练曝光。两种 Validation 读出为 `online` 和 `ema_fast`，各自按未舍入 Macro AUC 选峰，同值取最早轮，另记录 E10 和 E50。[训练实现](CODER_TRAINING_REPORT.md) · [调度与汇总实现](CODER_OPERATIONS_REPORT.md)

| 实验臂 | G-D0 `(κ, λp)` | 训练锚源 | 辅助权重 `(λd, λt)` | 参数数 |
| --- | --- | --- | --- | ---: |
| `S1_M3_GD0` | (0.10, 0.50) | 无 | (0, 0) | 1,614,254 |
| `S1_M3_ANCHOR_ON` | (0, 0) | 在线嵌入 | (0.10, 0.10) | 2,180,266 |
| `S1_M3_ANCHOR_EMA` | (0, 0) | 前一步 Fast EMA 嵌入 | (0.10, 0.10) | 2,180,266 |
| `S1_M3_ROUTER_CTRL` | (0, 0) | 在线嵌入 | (0, 0) | 2,180,266 |

## 4. 种子

2022、2023、2024、2025、2026，每个种子覆盖四个实验臂。

## 5. 运行状态及资源

首次调度启动 20 条轨迹，完成 19 条，`S1_M3_GD0/s2026/attempt1` 在第 47 轮记录落盘后退出。第二次调度复验已有 19 条轨迹，仅启动 `S1_M3_GD0/s2026/attempt2`。重试进程退出码为 0，最终调度事件为 `phase_end`、`reason=complete`、`failures=[]`。调度器 shell 本身的退出码未观测到。[首次调度](runs/dispatch.stage1.1.attempt1.execution.log) · [第二次调度](runs/dispatch.stage1.1.attempt2.execution.log)

下表各格为验收 attempt 号和物理 GPU 编号，所有轨迹均完整记录 50 轮。

| 实验臂 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- |
| `S1_M3_GD0` | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt2`／GPU 0 |
| `S1_M3_ANCHOR_ON` | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 |
| `S1_M3_ANCHOR_EMA` | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 | `attempt1`／GPU 0 |
| `S1_M3_ROUTER_CTRL` | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt1`／GPU 1 | `attempt1`／GPU 1 |

从首次硬件预检 `2026-12-09T00:26:00+08:00` 到末次调度结束 `2026-12-09T05:19:29+08:00`，墙钟为 **04:53:29**。两次调度从各自硬件预检到结束的墙钟分别为 03:29:09 和 01:24:12。下表累计各成功 worker 的计时，包含并发重叠。失败尝试单独登记。

| 实验臂 | 训练进程时长 | Validation 进程时长 | Worker 墙钟之和 | Adam 更新 | 自然曝光行 | 增强前向行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1_M3_GD0 | 09:50:15 | 00:07:30 | 09:59:18 | 490,000 | 501,533,000 | 43,195,500 |
| S1_M3_ANCHOR_ON | 05:32:38 | 00:08:06 | 05:42:09 | 490,000 | 501,533,000 | 0 |
| S1_M3_ANCHOR_EMA | 06:57:38 | 00:09:47 | 07:08:46 | 490,000 | 501,533,000 | 0 |
| S1_M3_ROUTER_CTRL | 06:16:27 | 00:08:30 | 06:26:28 | 490,000 | 501,533,000 | 0 |
| 合计 | 28:36:58 | 00:33:53 | 29:16:41 | 1,960,000 | 2,006,132,000 | 43,195,500 |

两卡单卡并发峰值均为 5 个 worker，本次实验的单卡 PID 显存合计峰值均为 5,350 MiB，会话配额为 8,192 MiB／卡。放行时记录的最高整卡显存占比为 77.16%，最高功耗占比为 84.83%，两项放行阈值均为 85%。主机 RAM 采样峰值为 53.69%，阈值为 90%。[调度及资源采样](runs/dispatch.events.jsonl) · [逐轨迹成本](tables/trajectory_costs.csv)

## 6. 原始指标与验收

以版本环境从物理工作树执行 `python -B -m experiments.scheme1_decoupled_anchor_20261209.build_tables`，退出码为 0。验收记录为 20 条计划轨迹、20 条成功轨迹、`missing=[]`、`test_access_count=0`。汇总器复验历史参照、源代码和运行配置摘要、配对初始化、冻结训练行序、逐轮计数、两种读出以及成功收据与选峰。[汇总执行日志](runs/build_tables.stage1.1.execution.log) · [验收记录](tables/availability.json)

下表按种子列出新轨迹的 Validation 选峰轮次和对应指标，展示值保留六位小数。E10、E50、全精度选峰值和域任务明细见端点表。[原始端点](tables/endpoints.csv)

| 实验臂 | Seed | Online 轮次 | Online Macro AUC | Online Macro LogLoss | Fast EMA 轮次 | Fast EMA Macro AUC | Fast EMA Macro LogLoss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_M3_GD0` | 2022 | 35 | 0.694895 | 0.427073 | 32 | 0.699609 | 0.423524 |
| `S1_M3_GD0` | 2023 | 40 | 0.701573 | 0.423759 | 36 | 0.707112 | 0.422735 |
| `S1_M3_GD0` | 2024 | 50 | 0.693987 | 0.426929 | 26 | 0.692811 | 0.426447 |
| `S1_M3_GD0` | 2025 | 29 | 0.689384 | 0.429429 | 28 | 0.691620 | 0.425842 |
| `S1_M3_GD0` | 2026 | 27 | 0.688056 | 0.427521 | 13 | 0.692528 | 0.426798 |
| `S1_M3_ANCHOR_ON` | 2022 | 23 | 0.698997 | 0.425658 | 23 | 0.702404 | 0.422840 |
| `S1_M3_ANCHOR_ON` | 2023 | 13 | 0.692869 | 0.428940 | 14 | 0.696979 | 0.425861 |
| `S1_M3_ANCHOR_ON` | 2024 | 32 | 0.696874 | 0.427234 | 27 | 0.699107 | 0.425171 |
| `S1_M3_ANCHOR_ON` | 2025 | 21 | 0.692573 | 0.427612 | 27 | 0.696632 | 0.426132 |
| `S1_M3_ANCHOR_ON` | 2026 | 20 | 0.692876 | 0.427259 | 22 | 0.695888 | 0.425558 |
| `S1_M3_ANCHOR_EMA` | 2022 | 41 | 0.689544 | 0.426070 | 9 | 0.694793 | 0.425069 |
| `S1_M3_ANCHOR_EMA` | 2023 | 42 | 0.690789 | 0.426802 | 46 | 0.693757 | 0.428736 |
| `S1_M3_ANCHOR_EMA` | 2024 | 26 | 0.693741 | 0.429802 | 14 | 0.695971 | 0.424536 |
| `S1_M3_ANCHOR_EMA` | 2025 | 15 | 0.685738 | 0.427874 | 9 | 0.686375 | 0.428557 |
| `S1_M3_ANCHOR_EMA` | 2026 | 22 | 0.692633 | 0.426378 | 17 | 0.695130 | 0.425733 |
| `S1_M3_ROUTER_CTRL` | 2022 | 31 | 0.693701 | 0.428697 | 30 | 0.698407 | 0.425998 |
| `S1_M3_ROUTER_CTRL` | 2023 | 27 | 0.686074 | 0.431660 | 25 | 0.689397 | 0.428315 |
| `S1_M3_ROUTER_CTRL` | 2024 | 31 | 0.687513 | 0.428285 | 24 | 0.690886 | 0.426213 |
| `S1_M3_ROUTER_CTRL` | 2025 | 30 | 0.694681 | 0.426885 | 21 | 0.697532 | 0.425865 |
| `S1_M3_ROUTER_CTRL` | 2026 | 20 | 0.695171 | 0.428140 | 22 | 0.696581 | 0.426248 |

| 表 | 行数 | 内容 |
| --- | ---: | --- |
| [validation_epochs.csv](tables/validation_epochs.csv) | 3,000 | 新轨迹 2,000 行与参照 1,000 行。逐轮两种读出及六格、各域、各任务的 AUC 和 LogLoss，另含 Macro、Traffic、Pooled 指标、训练损失和机制诊断 |
| [endpoints.csv](tables/endpoints.csv) | 180 | 新轨迹 120 行与参照 60 行。每条轨迹每种读出的 E10、选峰、E50 及域任务属性 |
| [domain_attributes.csv](tables/domain_attributes.csv) | 72 | 各域任务的行数、正例数、基率、流量权重及两组参照 AUC |
| [paired_seed.csv](tables/paired_seed.csv) | 435 | 各设定比较的逐种子指标及配对差 |
| [paired_summary.csv](tables/paired_summary.csv) | 2,958 | 五种子均差、样本 SD、名义 95% CI、严格胜数及去一均值 |
| [trajectory_costs.csv](tables/trajectory_costs.csv) | 30 | 新轨迹 20 条与参照 10 条的成功记录、更新计数、耗时和资源 |

## 7. 日志位置

每个尝试的完整标准输出和标准错误保存在 `runs/<arm>/s<seed>/attempt<N>.execution.log`，首行含完整启动命令及物理 GPU UUID。对应的 `attempt<N>/` 内保存 `STARTED.json`、`run_manifest.json`、逐轮 JSON 和 `validation_epochs.csv`，20 个成功尝试均含 `_SUCCESS.json`。汇总与调度日志使用同一报告目录。[运行目录](runs/) · [完整调度事件](runs/dispatch.events.jsonl)

## 8. 运行错误与重试

| 尝试 | 物理 GPU | 调度器记录的启动与退出 | 已记录轮数 | 结果 |
| --- | ---: | --- | ---: | --- |
| `S1_M3_GD0/s2026/attempt1` | 1 | `2026-12-09T00:27:11+08:00` → `2026-12-09T02:29:45+08:00` (02:02:34) | 47 | PID 1983541 收到 SIGSEGV，退出码 −11 |
| `S1_M3_GD0/s2026/attempt2` | 0 | `2026-12-09T03:55:33+08:00` → `2026-12-09T05:19:29+08:00` (01:23:56) | 50 | PID 2164880 退出码 0，已验收 |

首次尝试完成并落盘 92,120 次 Adam 更新、94,288,204 行自然训练曝光和 8,120,754 行增强前向。内核日志记录 Python 3.13 进程发生段错误，具体触发原因未确定。重试从第 1 轮开始，两次尝试的代码、配置、数据、参照和初始参数摘要一致。已保留首次尝试的逐轮结果和完整日志。CUDA OOM、调度资源超限终止与遥测中断记录均为 0。[首次 worker 日志](runs/S1_M3_GD0/s2026/attempt1.execution.log) · [内核日志](runs/S1_M3_GD0/s2026/attempt1.kernel.log) · [重试 worker 日志](runs/S1_M3_GD0/s2026/attempt2.execution.log)

## 9. 缺失运行

阶段 1.1 缺失轨迹为 **0**。本阶段 20 条验收轨迹及两组历史参照的 Test 访问计数均为 **0**。[验收记录](tables/availability.json)
