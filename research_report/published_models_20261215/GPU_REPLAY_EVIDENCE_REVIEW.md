# EXP088 CUDA 重训独立核证

**判定为 PASS WITH FIXES。** `2281756db` 的 70 个正式 CUDA 端点和对应数表可发布。唯一发现的执行偏差是功耗规则切换期间的一次旧版启动。报告和复现说明已补明时间、实测值与处置，正式端点照原授权交付。 [重训设计](GPU_REPLAY_DESIGN.md) · [正式报告](FINAL_REPORT.md) · [复现说明](REPRODUCTION.md)

## 正式端点与选点

- 对照固定历史 `ab874036811669f5aac74d7270394a726f735d23`，34 个 CPU 键全部换成独立的 CUDA FP32 正式结果。逐字节核对另外 36 个 CUDA 端点及其官方凭证，其中 35 个直接沿用，MGOE KuaiRand 2026 单独绑定原冻结。该组新旧 2026 矩阵条目逐字段一致，两个冻结均由 Validation 选出 `0.005`。2026 保留 `run_y6f0mg_g`、原端点 ID 及唯一 Test 授权，2022–2025 绑定新冻结。 [发布凭证](raw/resources/gpu_replay_publication.json) · [2026 判定和两份摘要](raw/resources/gpu_replay_mgoe_kuairand_2026_decision.json)
- 七组均以原批量及原候选顺序完成 CUDA 双学习率搜索，合计 34 条保留 fit 和 7 条落选 fit。重建程序逐条核验最早 Validation 六格宏平均 AUC 最大值、各路由选中状态与唯一授权。五份最终 CSV 和十份审计 CSV 在临时目录从标量凭证逐字节重现。最终表共 180 个选中 Test 端点、252 行性能汇总、2,940 条主要逐 seed 配对、588 行主要配对汇总和 1,120 条变体配对。EXP068 的 110 个读出逐项对上固定 blob `a3d7aa3e2035f0b7ff55406e260fc59c880ba254`，对应 70 条轨迹。重建使用发布包内的冻结数据身份和固定历史标量。 [重放 fit](raw/resources/gpu_replay/execution_fit_metrics.csv) · [最终表](final/) · [审计表](tables/)

## 科学结论和成本

- 七组学习率胜者均与历史一致，34 个替换键中有 9 个改变选中 epoch，Test Macro AUC 上升 15 个、下降 19 个。MovieLens 的七模型在五个配对 seed 上均落后于 M3oE。KuaiRand 的 MGOE 对 HyperGate 的 Macro AUC 差值由 `+0.003053` 降到 `+0.002575`（4/5 胜），跨过单项 `+0.003` 门槛，最差格由 `−0.031923` 降到 `−0.033377`，两版联合门槛均为 `0/14`。点击和长观看的 AUC 差值方向相反，Macro LogLoss 增加 `0.024709`。HiNet 的 Macro LogLoss 继续领先 HyperGate（`−0.013180`，5/5 胜）。独立复算了配对差值与五 seed 区间。重训与取点共同进入历史差值。 [当前配对](final/test_paired_summary.csv) · [任务边际与四 seed 敏感性](tables/paired_summary.csv) · [历史配对表](https://github.com/Caelestis1903/My-Research-Project/blob/ab874036811669f5aac74d7270394a726f735d23/research_report/published_models_20261215/final/test_paired_summary.csv)
- 从原端点与 fit 账目复算，70 条保留 fit 为 14.526 进程小时，14 条落选 fit 为 2.837 进程小时，总计 17.363 进程小时，含本次 41 条新 fit 的 1.871 进程小时。重训 34 个进程均退出码 0，台账从首次启动到最后退出相隔 22 分 29.098 秒。 [逐 seed 成本](tables/seed_cost.csv) · [启动及退出台账](raw/resources/gpu_replay/launches.jsonl)

## 资源偏差与验收边界

- **MINOR，文档已修正。** 用户于 05:32:47 UTC 取消功耗门槛，MGOE MovieLens 2022 于 05:33:51.843 UTC 仍由旧版启动。实测 249.41/350 W，显存和物理容量也满足新版准入条件。05:34:10.472 UTC 起记录无功耗门槛样本，后续 30 次启动使用新版。每卡按资源独立准入，实测峰值各 5 个进程。 [准入台账](raw/resources/gpu_replay/launches.jsonl) · [资源样本](raw/resources/gpu_replay/samples.jsonl)
- 138 个离散样本记录两卡会话显存峰值 3,310 / 2,554 MiB、会话预留峰值各 8,192 MiB、主机 RAM 峰值 48.625%，资源告警为零。资源覆盖有 103.091 秒和 580.973 秒两段间隔，后一段与运行重叠 128.693 秒。MMFI MovieLens 2026 的 NVML 完整进程占用缺测，该次预留 1,280 MiB，PyTorch Fit 与 Test 峰值预留均为 102 MiB。资源合规结论限于已记录的准入和离散观测。 [执行摘要](raw/resources/gpu_replay/execution_summary.json) · [MMFI 缺测凭证](raw/resources/gpu_replay/nvml_observation_gap.json)

复核交付为标量、来源和批准规则的验收。训练和 Test 均已完成，可发布现有结果。
