# KuaiRand Step 2.1 运行记录

2026-12-07（UTC+08:00），在 `279a4f30fcf8267684fcc278f988eff4294b45e2` 运行经独立审查的调度与汇总程序。专用环境 `/home_new/xzf/envs/kuairand_step2_20261207/phase0-3-env/bin/python` 使用 Torch 2.9.0+cu126，可见两张 RTX 3090。两次启动前检查了控制库、运行库和 examples 的当前停止标记。

| 阶段 | 起止时间 | 完成轨迹 | GPU 0 / GPU 1 完成数 |
| --- | --- | ---: | --- |
| Core | 17:10:11–20:13:58 | 20/20 | 11 / 9 |
| DOMBAL_PERTURB 补跑 | 20:14:19–21:49:25 | 5/5 | 3 / 2 |

25 条轨迹均在 attempt1 完成，覆盖种子 2022–2026。每条有 50 个 epoch、98,000 次更新与 100 行 Validation 标量。阶段表收录 2,500 行新增 Validation 标量与 750 行历史标量。Test 访问累计 0，模型权重文件数 0，CUDA OOM 与重试次数均为 0。

| 阶段 | GPU 0 / GPU 1 并发进程峰值 | GPU 0 / GPU 1 会话驻留峰值（MiB） | GPU 0 / GPU 1 整卡显存峰值（MiB） | GPU 0 / GPU 1 功率峰值（W） | 主机 RAM 峰值 |
| --- | --- | --- | --- | --- | --- |
| Core | 8 / 8 | 7,808 / 7,840 | 22,456 / 23,611 | 330.04 / 316.50 | 95.65% |
| 补跑 | 3 / 2 | 2,970 / 1,980 | 24,092 / 19,386 | 328.69 / 330.31 | 87.85% |

WD、Trust 与 DOMBAL Trust 的训练 PID 实测驻留峰值均为 974 MiB，Perturb 与 DOMBAL Perturb 均为 990 MiB。Core 后四条轨迹等待资源，之前已启动的轨迹继续运行。25 次准入采样均满足当前整卡显存低于 85%、整卡功率低于 85%、主机 RAM 低于 90%，且同卡会话预计驻留不超过 8,192 MiB。逐 PID 与逐卡采样见 [调度日志](runs/dispatch.events.jsonl)。

| Fast 配对 | Macro AUC 均差 | 配对 95% CI | 正差 |
| --- | ---: | --- | ---: |
| Trust − WD | −0.1760405521 | [−0.1850060159, −0.1670750884] | 0/5 |
| Perturb − WD | −0.0052826063 | [−0.0133563219, +0.0027911093] | 2/5 |
| Perturb − Trust | +0.1707579458 | [+0.1634412614, +0.1780746303] | 5/5 |
| DOMBAL Perturb − Perturb | −0.0045972467 | [−0.0113158793, +0.0021213860] | 1/5 |
| WD − A2 Online | +0.0021403392 | [−0.0047979126, +0.0090785910] | 3/5 |

预选记录 `run_dombal_perturb=true`。阶段 2.1 记录 `regularizer=perturb`、`both_under_wd=true`、`run_hg_dombal=false`、`stage22_arms=["S2_HG_BEST_REG"]`。路线 B 的最高 Fast Macro AUC 为 WD 的 0.6977406614，`mean_meets_target=true`、`ci95_meets_target=false`。阶段 2.2 启动数为 0。 [预选路由](preoptional/routing.json) [阶段 2.1 路由](stage21/routing.json)

[主表](stage21/selected_summary.csv) · [逐种子选点](stage21/selected_seed.csv) · [配对汇总](stage21/paired_summary.csv) · [逐种子配对](stage21/paired_seed.csv) · [训练阶段汇总](stage21/stage_summary.csv) · [逐种子阶段指标](stage21/stage_seed.csv) · [每轮 Validation](stage21/validation_epochs.csv) · [轨迹耗时](stage21/trajectory_costs.csv)
